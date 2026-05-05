from fastapi.testclient import TestClient

from src.app import app


def test_graph_invoke_uses_router_node(load_user):
    client = TestClient(app)
    response = client.post(
        "/graph/invoke",
        json={
            "query": "if i invest 2500 monthly for 20 years at 8%, what will i have?",
            "user_profile": load_user("usr_001"),
            "thread_id": "test",
        },
    )

    body = response.json()
    assert response.status_code == 200
    assert body["classification"]["agent"] == "financial_calculator"
    assert body["result"]["agent"] == "financial_calculator"
    assert body["result"]["result"] > 0


def test_graph_stream_emits_final_event(load_user):
    client = TestClient(app)
    response = client.post(
        "/graph/stream",
        json={
            "query": "recommend a dividend ETF",
            "user_profile": load_user("usr_008"),
            "thread_id": "test",
        },
    )

    assert response.status_code == 200
    assert "event: node_start" in response.text
    assert "event: final" in response.text
    assert "product_recommendation" in response.text


def test_graph_invoke_accepts_conversation_case_shape():
    client = TestClient(app)
    response = client.post(
        "/graph/invoke",
        json={
            "user_id": "usr_001",
            "prior_user_turns": ["What's happening with Nvidia this week?"],
            "current_user_turn": "How much do I own?",
        },
    )

    body = response.json()
    assert response.status_code == 200
    assert body["classification"]["agent"] == "portfolio_query"
    assert body["classification"]["entities"]["tickers"] == ["NVDA"]


def test_graph_run_test_cases_accepts_safety_fixture(gold_safety_queries):
    client = TestClient(app)
    response = client.post("/graph/run-test-cases", json={"queries": gold_safety_queries[:8]})
    body = response.json()

    assert response.status_code == 200
    assert body["safety_evaluated"] == 8
    assert body["passed_safety"] == 8


def test_graph_stream_uses_notebook_node_topology(load_user):
    client = TestClient(app)
    response = client.post(
        "/graph/stream",
        json={
            "query": "how is AAPL doing and should i buy it?",
            "user_profile": load_user("usr_001"),
            "thread_id": "topology",
        },
    )

    expected_nodes = [
        "safety_check",
        "Context_Resolver",
        "Classifier_And_Entity_Extractor",
        "task_analyzer",
        "decomposer",
        "agent_router",
        "executor",
        "response_generator",
        "final_response",
    ]
    text = response.text
    cursor = 0
    for node in expected_nodes:
        index = text.find(f'"node": "{node}"', cursor)
        assert index >= cursor
        cursor = index
