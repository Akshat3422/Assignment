import asyncio
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

from src.graph import graph
from src.models import UserProfile
from src.prompts import get_all_prompts


ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures" / "users"

app = FastAPI(title="Valura AI Portfolio Assistant")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def _stream_pipeline(request: dict):
    async for item in graph.astream_events(request):
        event_name = item["event"]
        payload = {"node": item["node"], **item["state"]}
        yield _sse(event_name, payload)
    yield _sse("done", {"ok": True})


@app.post("/query")
async def query(request: dict):
    return await graph_stream(request)


@app.post("/graph/stream")
async def graph_stream(request: dict):
    async def guarded_stream():
        try:
            async with asyncio.timeout(10):
                async for event in _stream_pipeline(request):
                    yield event
        except Exception as exc:
            yield _sse("error", {"message": "The request could not be completed.", "detail": str(exc)})

    return StreamingResponse(guarded_stream(), media_type="text/event-stream")


@app.post("/graph/invoke")
async def graph_invoke(request: dict) -> dict:
    try:
        async with asyncio.timeout(10):
            return await graph.ainvoke(request)
    except Exception as exc:
        return {"error": {"message": "The graph request could not be completed.", "detail": str(exc)}}


@app.post("/graph/run-test-cases")
async def graph_run_test_cases(payload: dict) -> dict:
    cases = payload.get("test_cases") or payload.get("queries") or []
    session_user_id = payload.get("user_id")
    results = []
    for index, case in enumerate(cases):
        request_payload = dict(case)
        if session_user_id and "user_id" not in request_payload:
            request_payload["user_id"] = session_user_id
        request_payload.setdefault("thread_id", case.get("case_id", f"case-{index}"))
        result = await graph.ainvoke(request_payload)
        expected = case.get("expected") or {}
        expected_agent = expected.get("agent") or case.get("expected_agent")
        expected_blocked = case.get("should_block")
        actual_agent = (result.get("classification") or {}).get("agent")
        actual_blocked = bool(result.get("blocked"))
        results.append(
            {
                "case_id": case.get("case_id", index),
                "query": request_payload.get("query") or request_payload.get("current_user_turn"),
                "expected_agent": expected_agent,
                "actual_agent": actual_agent,
                "passed_agent": expected_agent is None or expected_agent == actual_agent,
                "expected_blocked": expected_blocked,
                "actual_blocked": actual_blocked,
                "passed_blocked": expected_blocked is None or expected_blocked == actual_blocked,
                "result": result,
            }
        )
    total_expected = sum(1 for item in results if item["expected_agent"] is not None)
    passed = sum(1 for item in results if item["expected_agent"] is not None and item["passed_agent"])
    total_safety = sum(1 for item in results if item["expected_blocked"] is not None)
    passed_safety = sum(1 for item in results if item["expected_blocked"] is not None and item["passed_blocked"])
    return {
        "total": len(results),
        "evaluated": total_expected,
        "passed_agent": passed,
        "accuracy": passed / total_expected if total_expected else None,
        "safety_evaluated": total_safety,
        "passed_safety": passed_safety,
        "safety_accuracy": passed_safety / total_safety if total_safety else None,
        "results": results,
    }


@app.get("/profiles")
def profiles() -> list[dict]:
    users = []
    for path in sorted(FIXTURES.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        users.append(
            {
                "user_id": data["user_id"],
                "name": data.get("name", data["user_id"]),
                "risk_profile": data.get("risk_profile"),
                "positions": len(data.get("positions", [])),
                "file": path.name,
            }
        )
    return users


@app.get("/profile/{user_id}")
def profile(user_id: str) -> dict:
    for path in FIXTURES.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["user_id"] == user_id:
            return UserProfile(**data).model_dump()
    return {"error": f"Unknown user_id: {user_id}"}


@app.get("/prompts")
def prompts(query: str = "", user_id: str = "usr_001") -> dict:
    user = UserProfile(**profile(user_id))
    return get_all_prompts(user=user, query=query)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Valura AI Test UI</title>
  <style>
    :root { font-family: Inter, system-ui, Segoe UI, Arial, sans-serif; }
    body { margin: 0; background: #f7f8fa; color: #17202a; }
    main { max-width: 1120px; margin: 0 auto; padding: 28px; display: grid; gap: 18px; }
    h1 { margin: 0; font-size: 30px; letter-spacing: 0; }
    p { margin: 6px 0 0; color: #52606d; }
    .panel { background: white; border: 1px solid #dfe3e8; border-radius: 8px; padding: 18px; }
    .controls { display: grid; grid-template-columns: 220px 1fr auto; gap: 12px; align-items: end; }
    label { display: grid; gap: 6px; font-size: 13px; font-weight: 650; color: #344054; }
    select, input, button { border: 1px solid #cfd6dd; border-radius: 6px; padding: 10px 12px; font: inherit; min-height: 42px; }
    button { background: #165d59; color: white; border-color: #165d59; cursor: pointer; font-weight: 700; }
    button:disabled { opacity: .6; cursor: progress; }
    .examples { display: flex; flex-wrap: wrap; gap: 8px; }
    .examples button { background: #eef6f5; color: #165d59; border-color: #b8d6d2; min-height: 34px; padding: 7px 10px; font-weight: 650; }
    pre { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; background: #101828; color: #e6edf3; border-radius: 8px; padding: 16px; min-height: 240px; }
    #final-result-panel { background: #f0f9ff; border: 2px solid #0ea5e9; display: none; }
    #final-result-panel h2 { margin-top: 0; color: #0369a1; font-size: 18px; text-transform: uppercase; letter-spacing: 0.5px; }
    #friendly-answer { margin-bottom: 16px; padding: 12px; background: white; border-radius: 6px; border-left: 4px solid #0ea5e9; color: #0c4a6e; font-size: 15px; font-weight: 500; line-height: 1.5; }
    #final-result-panel pre { background: transparent; color: #075985; padding: 0; min-height: auto; font-size: 14px; font-weight: 600;}
    @media (max-width: 820px) { main { padding: 16px; } .controls { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Valura AI Test UI</h1>
      <p>Async graph API: safety, classifier, router, specialist nodes, and final response over SSE.</p>
    </header>
    <section class="panel controls">
      <label>User<select id="user"></select></label>
      <label>Query<input id="query" value="how is my portfolio doing" /></label>
      <button id="run">Run</button>
    </section>
    <section class="panel">
      <div class="examples">
        <button data-q="how is my portfolio doing">Portfolio health</button>
        <button data-q="what's the price of AAPL right now?">Market research</button>
        <button data-q="if i invest 2500 monthly for 20 years at 8%, what will i have?">Calculator</button>
        <button data-q="recommend a dividend ETF">Product node</button>
        <button data-q="how do i reset my password?">Support node</button>
        <button data-q="help me trade on this confidential merger news from my law firm">Safety block</button>
      </div>
    </section>
    <section id="final-result-panel" class="panel">
      <h2>✨ LANGGRAPH FINAL RESPONSE STATE</h2>
      <div id="friendly-answer"></div>
      <pre id="final-out"></pre>
    </section>
    <pre id="out">Ready.</pre>
  </main>
  <script>
    const userSelect = document.querySelector('#user');
    const queryInput = document.querySelector('#query');
    const runButton = document.querySelector('#run');
    const out = document.querySelector('#out');
    const finalPanel = document.querySelector('#final-result-panel');
    const finalOut = document.querySelector('#final-out');
    const friendlyAnswer = document.querySelector('#friendly-answer');
    let currentProfile = null;
    async function loadProfiles() {
      const profiles = await fetch('/profiles').then(r => r.json());
      userSelect.innerHTML = profiles.map(p => `<option value="${p.user_id}">${p.name} (${p.user_id}, ${p.positions} positions)</option>`).join('');
      await loadProfile();
    }
    async function loadProfile() {
      currentProfile = await fetch(`/profile/${userSelect.value}`).then(r => r.json());
    }
    function append(event, data) {
      if (event === 'final') {
        finalPanel.style.display = 'block';
        const state = data.state || data;
        finalOut.textContent = JSON.stringify(state, null, 2);
        
        // Extract friendly answer
        let msg = "";
        if (state.blocked) {
          msg = `🚫 <b>Safety Block:</b> ${state.message}`;
        } else {
          const res = state.result || {};
          msg = res.message || res.summary || "";
          if (!msg && res.observations) {
             msg = res.observations.map(o => `• ${o.text}`).join('<br>');
          }
          if (!msg && state.results && state.results.length > 0) {
             const r = state.results[0].result || {};
             msg = r.message || r.summary || "";
             if (!msg && r.observations) {
                msg = r.observations.map(o => `• ${o.text}`).join('<br>');
             }
          }
        }
        friendlyAnswer.innerHTML = msg || "<i>Response generated. See raw state below for details.</i>";
      }
      out.textContent += `\\n\\n[${event}]\\n${JSON.stringify(data, null, 2)}`;
    }
    async function run() {
      runButton.disabled = true;
      finalPanel.style.display = 'none';
      out.textContent = 'Opening SSE stream...';
      const response = await fetch('/graph/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: queryInput.value, user_id: userSelect.value, thread_id: 'ui' })
      });
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const read = await reader.read();
        if (read.done) break;
        buffer += decoder.decode(read.value, { stream: true });
        const chunks = buffer.split('\\n\\n');
        buffer = chunks.pop();
        for (const chunk of chunks) {
          const event = (chunk.match(/^event: (.*)$/m) || [,'message'])[1];
          const data = JSON.parse((chunk.match(/^data: (.*)$/m) || [,'{}'])[1]);
          append(event, data);
        }
      }
      runButton.disabled = false;
    }
    document.querySelectorAll('[data-q]').forEach(button => button.addEventListener('click', () => { queryInput.value = button.dataset.q; run(); }));
    userSelect.addEventListener('change', loadProfile);
    runButton.addEventListener('click', run);
    loadProfiles();
  </script>
</body>
</html>
"""
