from collections.abc import AsyncIterator
import json
from pathlib import Path

from src.models import ClassifierOutput, GraphState, QueryRequest, UserProfile
from src.nodes.classifier import classify
from src.nodes.multiquery import split as split_multiquery
from src.nodes.safety import check as safety_check
from src.prompts import build_classifier_prompt, get_multiquery_prompt, get_safety_prompt
from src.router import route


ROOT = Path(__file__).resolve().parent.parent
USERS_DIR = ROOT / "fixtures" / "users"
DEFAULT_USER_ID = "usr_001"


def load_user_profile(user_id: str = DEFAULT_USER_ID) -> UserProfile:
    for path in USERS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["user_id"] == user_id:
            return UserProfile(**data)
    raise ValueError(f"Unknown user_id: {user_id}")


def _turns_to_history(turns: list[str] | None) -> list[dict]:
    return [{"role": "user", "content": turn} for turn in (turns or [])]


def _history_memory(history: list[dict]) -> dict:
    tickers = []
    for turn in history:
        content = str(turn.get("content") or turn.get("query") or "")
        classified = classify(content)
        for ticker in classified.entities.get("tickers", []):
            if ticker not in tickers:
                tickers.append(ticker)
    return {"tickers": tickers, "intent": None, "entities": {}}


class ValuraGraph:
    """Notebook-shaped async graph.

    Topology:
    START -> safety_check -> Context_Resolver ->
    Classifier_And_Entity_Extractor -> task_analyzer ->
    decomposer? -> agent_router -> executor -> response_generator ->
    loop agent_router or final_response -> END
    """

    async def ainvoke(self, request: QueryRequest | dict) -> dict:
        state = self._initial_state(request)
        async for _event in self.astream_events(state):
            pass
        return state.final_response or {}

    async def astream_events(self, request: QueryRequest | GraphState | dict) -> AsyncIterator[dict]:
        state = request if isinstance(request, GraphState) else self._initial_state(request)

        async for event in self._run_node("safety_check", state, self.safety_check):
            yield event
        if not state.is_safe:
            async for event in self._run_node("final_response", state, self.final_response):
                yield event
            yield {"event": "final", "node": "final_response", "state": state.final_response or {}}
            return

        async for event in self._run_node("Context_Resolver", state, self.Context_Resolver):
            yield event
        async for event in self._run_node("Classifier_And_Entity_Extractor", state, self.Classifier_And_Entity_Extractor):
            yield event
        async for event in self._run_node("task_analyzer", state, self.multiintent):
            yield event

        if state.is_multi_intent:
            async for event in self._run_node("decomposer", state, self.decomposer):
                yield event

        while state.current_index < len(state.sub_queries):
            async for event in self._run_node("agent_router", state, self.agent_router):
                yield event
            async for event in self._run_node("executor", state, self.executor):
                yield event
            async for event in self._run_node("response_generator", state, self.response_generator):
                yield event

        async for event in self._run_node("final_response", state, self.final_response):
            yield event
        yield {"event": "final", "node": "final_response", "state": state.final_response or {}}

    async def _run_node(self, name: str, state: GraphState, fn) -> AsyncIterator[dict]:
        yield {"event": "node_start", "node": name, "state": self._node_state(name, state)}
        fn(state)
        yield {"event": "node_end", "node": name, "state": self._node_state(name, state)}

    def safety_check(self, state: GraphState) -> GraphState:
        state.memory = _history_memory(state.history)
        state.current_entities["safety_prompt"] = get_safety_prompt(state.raw_query)
        verdict = safety_check(state.raw_query)
        state.is_safe = not verdict.blocked
        state.safety_category = verdict.category
        state.safety_message = verdict.message
        return state

    def Context_Resolver(self, state: GraphState) -> GraphState:
        if state.history:
            last_turns = [t.get("content") for t in state.history if isinstance(t, dict)]
            if last_turns:
                context = " | ".join(last_turns[-2:])
                state.resolved_query = f"[Prior Context: {context}] -> {state.raw_query}"
            else:
                state.resolved_query = state.raw_query
        else:
            state.resolved_query = state.raw_query
        return state

    def Classifier_And_Entity_Extractor(self, state: GraphState) -> GraphState:
        query = state.resolved_query or state.raw_query
        state.current_entities["classifier_prompt"] = build_classifier_prompt(state.user_profile, query)
        classified = classify(query, state.user_profile, state.history)
        state.classification = classified
        state.current_intent = classified.intent
        state.current_entities.update(classified.entities)
        state.routed_agent = classified.agent
        state.sub_queries = [query]
        return state

    def multiintent(self, state: GraphState) -> GraphState:
        query = state.resolved_query or state.raw_query
        state.current_entities["multiquery_prompt"] = get_multiquery_prompt(query)
        result = split_multiquery(query)
        state.is_multi_intent = result.is_multi
        state.sub_queries = result.sub_queries
        state.current_index = 0
        return state

    def decomposer(self, state: GraphState) -> GraphState:
        state.sub_queries = state.sub_queries[:3] or [state.resolved_query or state.raw_query]
        state.current_index = 0
        return state

    def agent_router(self, state: GraphState) -> GraphState:
        query = state.sub_queries[state.current_index]
        classified = classify(query, state.user_profile, state.history)
        state.classification = classified
        state.current_intent = classified.intent
        state.current_entities = classified.entities
        state.routed_agent = classified.agent
        state.routed_agents.append(classified.agent)
        return state

    def executor(self, state: GraphState) -> GraphState:
        query = state.sub_queries[state.current_index]
        classified = state.classification or ClassifierOutput(intent="general_query", agent="general_query", entities={})
        state.result = route(classified, state.user_profile, query)
        state.results.append(
            {
                "query": query,
                "classification": classified.model_dump(),
                "result": state.result,
            }
        )
        return state

    def response_generator(self, state: GraphState) -> GraphState:
        state.current_index += 1
        return state

    def final_response(self, state: GraphState) -> GraphState:
        if not state.is_safe:
            state.final_response = {
                "blocked": True,
                "category": state.safety_category,
                "message": state.safety_message,
                "thread_id": state.thread_id,
            }
            return state

        first = state.results[0] if state.results else {}
        state.final_response = {
            "blocked": False,
            "thread_id": state.thread_id,
            "classification": first.get("classification", state.classification.model_dump() if state.classification else {}),
            "result": first.get("result", state.result),
            "is_multi_intent": state.is_multi_intent,
            "sub_queries": state.sub_queries,
            "results": state.results,
            "routed_agents": state.routed_agents,
        }
        return state

    def _node_state(self, name: str, state: GraphState) -> dict:
        common = {
            "raw_query": state.raw_query,
            "resolved_query": state.resolved_query,
            "current_index": state.current_index,
        }
        if name == "safety_check":
            return {**common, "is_safe": state.is_safe, "category": state.safety_category, "message": state.safety_message}
        if name == "Context_Resolver":
            return {**common, "memory": state.memory}
        if name == "Classifier_And_Entity_Extractor":
            return {**common, "intent": state.current_intent, "agent": state.routed_agent, "entities": state.current_entities}
        if name in {"task_analyzer", "decomposer"}:
            return {**common, "is_multi": state.is_multi_intent, "sub_queries": state.sub_queries}
        if name == "agent_router":
            return {**common, "agent": state.routed_agent, "sub_query": self._current_subquery(state)}
        if name == "executor":
            return {**common, "agent": state.routed_agent, "result": state.result}
        if name == "response_generator":
            return {**common, "results_count": len(state.results), "next_index": state.current_index}
        if name == "final_response":
            return state.final_response or {}
        return common

    def _current_subquery(self, state: GraphState) -> str | None:
        if 0 <= state.current_index < len(state.sub_queries):
            return state.sub_queries[state.current_index]
        return None

    def _initial_state(self, request: QueryRequest | dict) -> GraphState:
        payload = self._normalize_payload(request)
        req = payload if isinstance(payload, QueryRequest) else QueryRequest(**payload)
        if req.user_profile is None:
            req.user_profile = load_user_profile(req.user_id or DEFAULT_USER_ID)
        return GraphState(
            user_id=req.user_profile.user_id,
            raw_query=req.query,
            user_profile=req.user_profile,
            thread_id=req.thread_id,
            history=req.history,
        )

    def _normalize_payload(self, request: QueryRequest | dict) -> QueryRequest | dict:
        if isinstance(request, QueryRequest):
            return request
        payload = dict(request)
        if "current_user_turn" in payload and "query" not in payload:
            payload["query"] = payload["current_user_turn"]
        if "prior_user_turns" in payload and "history" not in payload:
            payload["history"] = _turns_to_history(payload["prior_user_turns"])
        if "test_case" in payload:
            case = dict(payload["test_case"])
            case.setdefault("user_id", payload.get("user_id"))
            case.setdefault("thread_id", payload.get("session_id", payload.get("thread_id", "test-case")))
            return self._normalize_payload(case)
        payload.setdefault("user_id", DEFAULT_USER_ID)
        payload.setdefault("thread_id", payload.get("case_id", "default"))
        return payload


graph = ValuraGraph()
