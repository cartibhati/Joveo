"""Phase 1 unit tests: Pydantic schemas and Adzuna tool error handling."""

from unittest.mock import patch
import httpx

from scout.schemas import (
    ClarityAssessment,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from scout.tools import search_adzuna_jobs


def test_market_brief_schema_roundtrip():
    brief = MarketBrief(
        summary="Strong demand for Data Analysts in Bangalore with 45 recent postings.",
        insights=[
            Insight(text="SQL appears in 80% of postings.", confidence="High", n_postings=45)
        ],
        recommendations=Recommendations(
            suggested_title="Data Analyst",
            salary_band="INR 800,000 - 1,400,000",
            top_skills=["SQL", "Python", "Tableau"],
        ),
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason="Multiple employers competing for SQL + BI talent.",
        ),
        run_notes=RunNotes(
            questions_asked=[],
            answers_given=[],
            postings_analysed=45,
            assumptions=["Reported in local currency INR."],
        ),
    )
    data = brief.model_dump()
    assert data["hiring_outlook"]["label"] == "Competitive"
    assert data["insights"][0]["confidence"] == "High"


def test_clarity_assessment_defaults():
    res = ClarityAssessment(is_clear=True)
    assert res.questions == []
    assert res.assumptions_if_skipped == []


def test_adzuna_tool_missing_credentials(monkeypatch):
    monkeypatch.setattr("scout.tools.ADZUNA_APP_ID", "")
    monkeypatch.setattr("scout.tools.ADZUNA_APP_KEY", "")
    result = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert result["ok"] is False
    assert "Missing ADZUNA_APP_ID" in result["error"]
    assert result["postings"] == []


def test_adzuna_tool_handles_timeout_gracefully(monkeypatch):
    monkeypatch.setattr("scout.tools.ADZUNA_APP_ID", "test_id")
    monkeypatch.setattr("scout.tools.ADZUNA_APP_KEY", "test_key")
    with patch("scout.tools._fetch_adzuna_page", side_effect=httpx.TimeoutException("timed out")):
        result = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert result["ok"] is False
    assert "timed out" in result["error"]
    assert result["postings"] == []


def test_adzuna_tool_normalises_results(monkeypatch):
    monkeypatch.setattr("scout.tools.ADZUNA_APP_ID", "test_id")
    monkeypatch.setattr("scout.tools.ADZUNA_APP_KEY", "test_key")
    fake_payload = {
        "count": 1,
        "results": [
            {
                "id": 12345,
                "title": "Data Analyst",
                "company": {"display_name": "Acme Corp"},
                "location": {"display_name": "Bangalore"},
                "salary_min": 800000,
                "salary_max": 1200000,
                "salary_is_predicted": "1",
                "description": "Looking for SQL and Python...",
                "created": "2026-12-10T10:00:00Z",
                "redirect_url": "https://example.com/job/12345",
            }
        ],
    }
    with patch("scout.tools._fetch_adzuna_page", return_value=fake_payload):
        result = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert result["ok"] is True
    assert result["returned"] == 1
    posting = result["postings"][0]
    assert posting["id"] == "12345"
    assert posting["company"] == "Acme Corp"
    assert posting["salary_is_predicted"] == "1"

