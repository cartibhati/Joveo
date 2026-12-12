"""Unit tests for the 5 output-quality fixes."""

import json
from langchain_core.messages import ToolMessage

from scout.metrics import (
    MIN_SALARY_SAMPLE_STRONG,
    MIN_SALARY_SAMPLE_WEAK,
    MIN_SKILL_POSTINGS,
    compute_all_metrics,
    compute_hiring_outlook,
    compute_salary_metrics,
    compute_skill_metrics,
)
from scout.nodes import dedupe_filter, write_brief
from scout.schemas import Insight, MarketBrief


def test_fix1_total_market_count_captured_and_used_in_outlook():
    payload = {
        "ok": True,
        "count": 216,
        "postings": [
            {"id": str(i), "title": "Data Analyst", "company": f"Co{i}", "location": "BLR"}
            for i in range(20)
        ],
    }
    out = dedupe_filter({"messages": [ToolMessage(content=json.dumps(payload), tool_call_id="t1")]})
    assert out["total_market_count"] == 216

    # Even with a small sample (20), market count 216 + 20 unique employers -> Competitive
    outlook = compute_hiring_outlook(
        total_market_count=216,
        sample_size=20,
        recency={"posted_last_7_days": 5},
        employers={"unique_employers": 20, "top_employer_share": 0.05},
        salary={"disclosed_share": 0.1},
    )
    assert outlook["label"] == "Competitive"
    assert "216 open postings on Adzuna" in outlook["reason"]


def test_fix2_salary_sample_thresholds_and_formatting():
    assert MIN_SALARY_SAMPLE_WEAK == 5
    assert MIN_SALARY_SAMPLE_STRONG == 10

    # 3 disclosed salaries (<5) -> insufficient pay data
    p3 = [{"id": str(i), "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "0"} for i in range(3)]
    s3, _ = compute_salary_metrics(p3, country="us")
    assert s3["band_text"] == "Insufficient pay data (n=3)"
    assert s3["confidence"] == "Low"

    # 6 disclosed salaries (5-9) -> directional + Low + thousands separators
    p6 = [{"id": str(i), "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "0"} for i in range(6)]
    s6, _ = compute_salary_metrics(p6, country="us")
    assert "directional" in s6["band_text"]
    assert "110,000" in s6["band_text"]
    assert s6["confidence"] == "Low"

    # 10 disclosed salaries (>=10) -> non-directional + Medium
    p10 = [{"id": str(i), "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "0"} for i in range(10)]
    s10, _ = compute_salary_metrics(p10, country="us")
    assert "directional" not in s10["band_text"]
    assert s10["confidence"] == "Medium"


def test_fix3_fix4_fix5_confidence_skills_and_clarified_title(monkeypatch):
    assert MIN_SKILL_POSTINGS == 3

    extractions = [
        {"posting_id": "1", "skills": ["SQL", "Python", "RareSkill"]},
        {"posting_id": "2", "skills": ["SQL", "Python"]},
        {"posting_id": "3", "skills": ["SQL", "Docker"]},
        {"posting_id": "4", "skills": ["SQL"]},
    ]
    top = compute_skill_metrics(extractions, total_postings=10)
    assert len(top) == 1
    assert top[0]["display"] == "SQL (4/10)"

    # Fake LLM intentionally returns wrong confidence ("High" on n=4) and raw title ("Engineer")
    fake_brief = MarketBrief(
        summary="216 open postings on Adzuna; analysed a sample of 10.",
        insights=[
            Insight(text="SQL is top skill.", confidence="High", n_postings=4),
            Insight(text="All 10 postings.", confidence="Low", n_postings=10),
        ],
        recommendations={
            "suggested_title": "Engineer",
            "salary_band": "wrong",
            "top_skills": ["wrong"],
        },
        hiring_outlook={"label": "Favourable", "reason": "placeholder"},
        run_notes={"questions_asked": [], "answers_given": [], "postings_analysed": 0, "assumptions": []},
    )

    class FakeStruct:
        def invoke(self, _prompt):
            return fake_brief

    monkeypatch.setattr("scout.nodes._structured_llm", lambda schema, llm=None: FakeStruct())
    postings = [{"id": str(i), "company": f"Co{i}", "created": "2026-12-10T00:00:00Z"} for i in range(10)]
    metrics, _ = compute_all_metrics(postings, extractions, country="us", total_market_count=216)

    out = write_brief(
        {
            "request": {
                "role": "Engineer",
                "location": "Texas",
                "clarified_role": "Software Engineer",
                "clarified_location": "Austin, Texas",
            },
            "search_plan": {"title_variants": ["Software Engineer"], "location": "Austin, Texas"},
            "postings": postings,
            "metrics": metrics,
            "clarifying_questions": ["Which engineering discipline?"],
            "user_answers": ["Software Engineer in Austin"],
            "assumptions": [],
            "run_notes": [],
        }
    )
    brief = out["brief"]
    # Fix 3: confidence recomputed from each insight's n_postings
    assert brief["insights"][0]["confidence"] == "Low"     # n=4 -> Low
    assert brief["insights"][1]["confidence"] == "Medium"  # n=10 -> Medium
    # Fix 4: top_skills formatted as "Skill (count/total)"
    assert brief["recommendations"]["top_skills"] == ["SQL (4/10)"]
    # Fix 5: suggested_title uses clarified role, not raw "Engineer"
    assert brief["recommendations"]["suggested_title"] == "Software Engineer"
    # Fix 2: salary_band enforced from metrics
    assert brief["recommendations"]["salary_band"] == "Insufficient pay data (n=0)"
