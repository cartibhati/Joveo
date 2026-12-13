"""Tests for FastAPI web_app.py SSE streaming and HITL interrupt/resume."""

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import web_app
from scout.graph import build_graph
from scout.schemas import SearchPlan


def test_web_app_serves_index():
    client = TestClient(web_app.app)
    res = client.get("/")
    assert res.status_code == 200
    assert "Talent Market Scout" in res.text


def test_web_app_run_and_resume_sse(monkeypatch):
    def fake_assess(state, llm=None):
        if state.get("user_answers"):
            return {"is_clear": True, "assumptions": []}
        return {"is_clear": False, "clarifying_questions": ["Which engineering field?"], "assumptions": []}

    def fake_plan(state, llm=None):
        return {
            "search_plan": SearchPlan(
                title_variants=["Software Engineer"], location="Austin, Texas", country="us"
            ).model_dump()
        }

    def fake_fetch(state, llm=None):
        return {"messages": [AIMessage(content="Done")], "tool_call_rounds": 1}

    def fake_write_brief(state, llm=None):
        return {
            "brief": {
                "summary": "Test brief",
                "insights": [],
                "recommendations": {"suggested_title": "Software Engineer", "salary_band": "Insufficient pay data (n=0)", "top_skills": []},
                "hiring_outlook": {"label": "Hard to fill", "reason": "Test"},
                "run_notes": {"questions_asked": [], "answers_given": [], "postings_analysed": 0, "assumptions": []},
            }
        }

    monkeypatch.setattr("scout.graph.assess_clarity", fake_assess)
    monkeypatch.setattr("scout.graph.plan_search", fake_plan)
    monkeypatch.setattr("scout.graph.fetch_postings", fake_fetch)
    monkeypatch.setattr("scout.graph.write_brief", fake_write_brief)
    monkeypatch.setattr(web_app, "GRAPH", build_graph())

    client = TestClient(web_app.app)
    r1 = client.post("/api/run", json={"role": "Engineer", "location": "Texas"})
    assert r1.status_code == 200
    assert "event: interrupt" in r1.text
    assert "Which engineering field?" in r1.text

    # Extract thread_id from SSE interrupt data
    import json
    for block in r1.text.split("\n\n"):
        if block.startswith("event: interrupt"):
            data_line = block.split("data: ", 1)[1]
            thread_id = json.loads(data_line)["thread_id"]
            break

    r2 = client.post("/api/resume", json={"thread_id": thread_id, "resume_value": "Software Engineer, Austin"})
    assert "event: interrupt" in r2.text
    assert "Austin, Texas" in r2.text

    r3 = client.post("/api/resume", json={"thread_id": thread_id, "resume_value": {"location": "Austin, Texas", "country": "us", "max_days_old": 30, "title_variants": ["Software Engineer"]}})
    assert "event: complete" in r3.text
    assert "Software Engineer" in r3.text
