"""Phase 1 graph & routing unit tests using a fake LLM (no API key required)."""

from langgraph.types import Command

from scout.graph import build_graph
from scout.nodes import dedupe_filter, intake, route_after_clarity, route_tool_calls


def test_route_after_clarity():
    assert route_after_clarity({"is_clear": True, "clarify_count": 0}) == "plan_search"
    assert route_after_clarity({"is_clear": False, "clarify_count": 0}) == "clarify"
    # Max 2 clarify rounds forces plan_search even if is_clear is still False
    assert route_after_clarity({"is_clear": False, "clarify_count": 2}) == "plan_search"


def test_route_tool_calls_respects_round_cap():
    from langchain_core.messages import AIMessage

    msg_with_tools = AIMessage(
        content="",
        tool_calls=[{"name": "search_adzuna_jobs", "args": {"what": "DA", "where": "BLR"}, "id": "1"}],
    )
    assert route_tool_calls({"messages": [msg_with_tools], "tool_call_rounds": 1}) == "tools"
    assert route_tool_calls({"messages": [msg_with_tools], "tool_call_rounds": 4}) == "dedupe_filter"


def test_dedupe_filter_removes_duplicate_ids_and_signatures():
    from langchain_core.messages import ToolMessage
    import json

    payload = {
        "ok": True,
        "postings": [
            {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
            {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
            {"id": "2", "title": "data analyst", "company": "acme ", "location": "bangalore"},
            {"id": "3", "title": "BI Analyst", "company": "Beta", "location": "Bangalore"},
        ],
    }
    state = {"messages": [ToolMessage(content=json.dumps(payload), tool_call_id="c1")]}
    out = dedupe_filter(state)
    assert len(out["raw_postings"]) == 4
    assert len(out["postings"]) == 2
    assert [p["id"] for p in out["postings"]] == ["1", "3"]


def test_clarify_interrupt_and_resume(monkeypatch):
    """Verify interrupt() pauses on ambiguous input and resumes with Command(resume=...)."""
    from scout.schemas import ClarityAssessment, SearchPlan
    from langchain_core.messages import AIMessage

    def fake_assess(state, llm=None):
        if state.get("user_answers"):
            return {"is_clear": True, "assumptions": []}
        return {
            "is_clear": False,
            "clarifying_questions": ["What type of Engineer (e.g., Software, Civil)?"],
            "assumptions": [],
        }

    def fake_plan(state, llm=None):
        return {
            "search_plan": SearchPlan(
                title_variants=["Software Engineer"],
                location="Austin, Texas",
                country="us",
            ).model_dump(),
            "messages": [],
        }

    def fake_fetch(state, llm=None):
        return {"messages": [AIMessage(content="Done")], "tool_call_rounds": 1}

    def fake_write_brief(state, llm=None):
        return {"brief": {"summary": "Fake brief"}}

    monkeypatch.setattr("scout.graph.assess_clarity", fake_assess)
    monkeypatch.setattr("scout.graph.plan_search", fake_plan)
    monkeypatch.setattr("scout.graph.fetch_postings", fake_fetch)
    monkeypatch.setattr("scout.graph.write_brief", fake_write_brief)

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "test-thread-1"}}
    res1 = graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in res1
    assert "What type of Engineer" in res1["__interrupt__"][0].value["questions"][0]

    res2 = graph.invoke(Command(resume="Software Engineer in Austin"), config=cfg)
    assert "__interrupt__" in res2
    assert "plan" in res2["__interrupt__"][0].value

    res3 = graph.invoke(Command(resume="ok"), config=cfg)
    assert "__interrupt__" not in res3
    assert res3["user_answers"] == ["Software Engineer in Austin"]
    assert res3["clarify_count"] == 1

