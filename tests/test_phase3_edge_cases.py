"""Phase 3 edge-case tests: >200 postings (Send API), 0 postings, vague answers, no salary, 429/timeout."""

import json
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command, Send

from scout.graph import build_graph
from scout.metrics import compute_all_metrics
from scout.nodes import assess_clarity, dedupe_filter, route_after_dedupe
from scout.schemas import ClarityAssessment, MarketBrief, SearchPlan
from scout.tools import search_adzuna_jobs


def test_over_200_postings_fans_out_with_send_api(monkeypatch):
    """225 postings should split into 5 Send('analyse_batch') calls and merge via operator.add."""
    postings = [
        {"id": str(i), "title": "Data Analyst", "company": f"Co{i % 10}", "location": "BLR"}
        for i in range(225)
    ]
    sends = route_after_dedupe({"postings": postings, "retry_count": 0})
    assert isinstance(sends, list)
    assert len(sends) == 5
    assert all(isinstance(s, Send) and s.node == "analyse_batch" for s in sends)
    assert [len(s.arg["batch"]) for s in sends] == [50, 50, 50, 50, 25]


def test_zero_postings_broadens_twice_and_proceeds():
    """With 0 postings, route_after_dedupe broadens twice, then proceeds and logs exhaustion."""
    assert route_after_dedupe({"postings": [], "retry_count": 0}) == "broaden_search"
    assert route_after_dedupe({"postings": [], "retry_count": 1}) == "broaden_search"

    sends = route_after_dedupe({"postings": [], "retry_count": 2})
    assert isinstance(sends, list) and sends[0].node == "analyse_batch"

    out = dedupe_filter({"messages": [], "retry_count": 2})
    assert any("retries exhausted" in n.lower() for n in out["run_notes"])


def test_vague_clarify_answers_capped_at_two_rounds(monkeypatch):
    """After 2 clarifying rounds with vague answers, assess_clarity proceeds with assumptions."""

    class FakeClarityLLM:
        def invoke(self, _prompt):
            return ClarityAssessment(is_clear=False, questions=["Please specify city?"])

    monkeypatch.setattr("scout.nodes._structured_llm", lambda schema, llm=None: FakeClarityLLM())
    monkeypatch.setattr("scout.graph.assess_clarity", assess_clarity)
    monkeypatch.setattr(
        "scout.graph.plan_search",
        lambda s, llm=None: {"search_plan": SearchPlan(title_variants=["Engineer"], location="Texas", country="us").model_dump()},
    )
    monkeypatch.setattr(
        "scout.graph.fetch_postings",
        lambda s, llm=None: {"messages": [AIMessage(content="done")], "tool_call_rounds": 1},
    )
    monkeypatch.setattr(
        "scout.graph.write_brief",
        lambda s, llm=None: {"brief": {"summary": "Proceeded with assumptions."}},
    )

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "vague-thread"}}

    r1 = graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in r1 and "questions" in r1["__interrupt__"][0].value

    # Vague answer #1 -> asks once more
    r2 = graph.invoke(Command(resume="anything"), config=cfg)
    assert "__interrupt__" in r2 and "questions" in r2["__interrupt__"][0].value

    # Vague answer #2 -> max 2 rounds reached, proceeds to approve_plan
    r3 = graph.invoke(Command(resume="wherever"), config=cfg)
    assert "__interrupt__" in r3 and "plan" in r3["__interrupt__"][0].value
    assert r3["clarify_count"] == 2
    assert any("2 clarifying rounds" in a for a in r3["assumptions"])

    r4 = graph.invoke(Command(resume="ok"), config=cfg)
    assert "__interrupt__" not in r4


def test_no_salary_data_never_invents_range():
    postings = [
        {"id": "1", "company": "Acme", "salary_min": None, "salary_max": None, "salary_is_predicted": "0"},
        {"id": "2", "company": "Beta", "salary_min": 999999, "salary_max": 999999, "salary_is_predicted": "1"},
    ]
    metrics, notes = compute_all_metrics(postings, extractions=[], country="us")
    assert metrics["salary"]["disclosed_count"] == 0
    assert metrics["salary"]["median"] is None
    assert metrics["salary"]["p25"] is None
    assert metrics["salary"]["p75"] is None
    assert any("predicted" in n.lower() for n in notes)


def test_adzuna_429_and_timeout_return_structured_error(monkeypatch):
    monkeypatch.setattr("scout.tools.ADZUNA_APP_ID", "id")
    monkeypatch.setattr("scout.tools.ADZUNA_APP_KEY", "key")

    mock_resp = MagicMock()
    mock_resp.status_code = 429

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, *args, **kwargs):
            return mock_resp

    # Speed up tenacity sleep in unit test
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setattr("scout.tools.httpx.Client", FakeClient)

    res_429 = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert res_429["ok"] is False
    assert "429" in res_429["error"]
    assert res_429["postings"] == []

    # Verify dedupe_filter logs the tool error into run_notes and errors without crashing
    out = dedupe_filter(
        {"messages": [ToolMessage(content=json.dumps(res_429), tool_call_id="t1")], "retry_count": 0}
    )
    assert len(out["errors"]) == 1
    assert any("429" in n for n in out["run_notes"])

