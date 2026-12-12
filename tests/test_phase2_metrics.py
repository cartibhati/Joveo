"""Phase 2 unit tests: deterministic metrics, routing, and fake-LLM brief generation."""

from datetime import datetime, timezone

from scout.metrics import (
    compute_all_metrics,
    compute_confidence,
    compute_employer_metrics,
    compute_recency_metrics,
    compute_salary_metrics,
    compute_skill_metrics,
    normalise_skill,
)
from scout.nodes import broaden_search, route_after_dedupe, write_brief
from scout.schemas import MarketBrief


def test_skill_alias_merge_and_once_per_posting():
    assert normalise_skill("postgres") == "PostgreSQL"
    assert normalise_skill("JS") == "JavaScript"
    assert normalise_skill("PowerBI") == "Power BI"

    extractions = [
        {"posting_id": "1", "skills": ["Postgres", "PostgreSQL", "Python", "py"]},
        {"posting_id": "2", "skills": ["JS", "JavaScript", "SQL"]},
    ]
    top = compute_skill_metrics(extractions, total_postings=2, min_postings=1)
    counts = {item["skill"]: item["count"] for item in top}
    assert counts["PostgreSQL"] == 1
    assert counts["Python"] == 1
    assert counts["JavaScript"] == 1
    assert counts["SQL"] == 1


def test_confidence_thresholds():
    assert compute_confidence(30, consistent=True) == "High"
    assert compute_confidence(35, consistent=False) == "Medium"
    assert compute_confidence(15, consistent=True) == "Medium"
    assert compute_confidence(9, consistent=True) == "Low"


def test_salary_metrics_predicted_excluded_hourly_monthly_and_outliers():
    postings = [
        # Predicted salary -> must be ignored
        {"id": "1", "salary_min": 500000, "salary_max": 600000, "salary_is_predicted": "1"},
        # Hourly USD -> 50 * 2080 = 104,000
        {"id": "2", "salary_min": 50, "salary_max": 50, "salary_is_predicted": "0"},
        # Monthly USD -> 8000 * 12 = 96,000
        {"id": "3", "salary_min": 8000, "salary_max": 8000, "salary_is_predicted": "0"},
        # Annual USD -> 110,000
        {"id": "4", "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "0"},
        # Annual USD -> 100,000
        {"id": "5", "salary_min": 100000, "salary_max": 100000, "salary_is_predicted": "0"},
        # Annual USD -> 102,000 (brings valid disclosed sample to 5)
        {"id": "5b", "salary_min": 102000, "salary_max": 102000, "salary_is_predicted": "0"},
        # Extreme outlier -> 5,000,000 (dropped by 1.5*IQR)
        {"id": "6", "salary_min": 5000000, "salary_max": 5000000, "salary_is_predicted": "0"},
    ]
    stats, notes = compute_salary_metrics(postings, country="us")
    assert stats["currency"] == "USD"
    assert stats["converted"] is False
    assert stats["disclosed_count"] == 5  # 1 predicted excluded, 1 outlier dropped
    assert stats["median"] == 102000
    assert "directional" in stats["band_text"]
    assert any("predicted" in n.lower() for n in notes)
    assert any("outlier" in n.lower() for n in notes)


def test_salary_metrics_explicit_fx_conversion():
    postings = [
        {"id": str(i), "salary_min": 1000000, "salary_max": 1000000, "salary_is_predicted": "0"}
        for i in range(5)
    ]
    stats, notes = compute_salary_metrics(postings, country="in", target_currency="USD")
    assert stats["currency"] == "USD"
    assert stats["converted"] is True
    assert stats["median"] == 11800
    assert "11,800" in stats["band_text"]
    assert any("approximate" in n.lower() and "as of" in n.lower() for n in notes)


def test_salary_metrics_no_disclosed_pay():
    postings = [
        {"id": "1", "salary_min": None, "salary_max": None, "salary_is_predicted": "0"},
    ]
    stats, _ = compute_salary_metrics(postings, country="in")
    assert stats["disclosed_count"] == 0
    assert stats["median"] is None
    assert stats["p25"] is None
    assert stats["p75"] is None


def test_recency_and_employers():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        {"id": "1", "company": "Acme", "created": "2026-12-10T00:00:00Z"},
        {"id": "2", "company": "Acme", "created": "2026-12-01T00:00:00Z"},
        {"id": "3", "company": "Unknown", "created": "2026-11-01T00:00:00Z"},
    ]
    rec = compute_recency_metrics(postings, now=now)
    assert rec["posted_last_7_days"] == 1
    assert rec["posted_last_30_days"] == 2
    emp = compute_employer_metrics(postings)
    assert emp["unique_employers"] == 1
    assert emp["top_employers"][0] == {"company": "Acme", "count": 2}


def test_route_after_dedupe_and_broaden_search():
    from langgraph.types import Send

    assert route_after_dedupe({"postings": [{"id": "1"}], "retry_count": 0}) == "broaden_search"
    res_exhausted = route_after_dedupe({"postings": [{"id": "1"}], "retry_count": 2})
    assert isinstance(res_exhausted, list) and res_exhausted[0] == Send("analyse_batch", {"batch": [{"id": "1"}]})
    res_enough = route_after_dedupe({"postings": [{"id": str(i)} for i in range(15)], "retry_count": 0})
    assert isinstance(res_enough, list) and res_enough[0].node == "analyse_batch"

    out1 = broaden_search({"postings": [], "retry_count": 0, "search_plan": {"location": "Austin", "country": "us", "max_days_old": 30}})
    assert out1["retry_count"] == 1
    assert out1["search_plan"]["max_days_old"] == 60

    out2 = broaden_search({"postings": [], "retry_count": 1, "search_plan": out1["search_plan"]})
    assert out2["retry_count"] == 2
    assert out2["search_plan"]["location"] == ""
    assert out2["search_plan"]["max_days_old"] == 90


def test_write_brief_with_fake_llm(monkeypatch):
    fake_brief = MarketBrief(
        summary="Test summary for 2 postings.",
        insights=[],
        recommendations={
            "suggested_title": "Data Analyst",
            "salary_band": "Not disclosed",
            "top_skills": ["SQL"],
        },
        hiring_outlook={"label": "Hard to fill", "reason": "Only 2 postings found."},
        run_notes={"questions_asked": [], "answers_given": [], "postings_analysed": 0, "assumptions": []},
    )

    class FakeStruct:
        def invoke(self, _prompt):
            return fake_brief

    monkeypatch.setattr("scout.nodes._structured_llm", lambda schema, llm=None: FakeStruct())
    metrics, _ = compute_all_metrics(
        postings=[{"id": "1", "company": "Acme", "created": "2026-12-10T00:00:00Z"}],
        extractions=[{"posting_id": "1", "normalised_title": "Data Analyst", "seniority": "mid", "skills": ["SQL"]}],
        country="in",
    )
    out = write_brief(
        {
            "request": {"role": "Data Analyst", "location": "Bangalore"},
            "postings": [{"id": "1"}],
            "metrics": metrics,
            "clarifying_questions": ["Q1"],
            "user_answers": ["A1"],
            "assumptions": ["Local currency INR."],
            "run_notes": [],
        }
    )
    assert out["brief"]["run_notes"]["postings_analysed"] == 1
    assert out["brief"]["run_notes"]["questions_asked"] == ["Q1"]
    assert out["brief"]["run_notes"]["answers_given"] == ["A1"]

