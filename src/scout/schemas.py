"""Pydantic schemas for structured LLM outputs and the final market brief."""

from typing import Literal
from pydantic import BaseModel, Field

ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class ClarityAssessment(BaseModel):
    """Structured decision on whether the hiring request is clear enough to search."""

    is_clear: bool = Field(
        description="True if role and location are specific enough to search; False if ambiguous."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty otherwise.",
    )
    assumptions_if_skipped: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions to log if proceeding despite minor ambiguity.",
    )


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling the Adzuna jobs tool."""

    title_variants: list[str] = Field(
        description="1 to 3 job title search queries to cover common naming variants."
    )
    location: str = Field(description="Target city, state, or region for the search.")
    country: str = Field(description="2-letter Adzuna country code, e.g. 'in', 'us', 'gb'.")
    max_days_old: int = Field(default=30, description="Maximum age of postings in days.")
    target_postings: int = Field(default=50, description="Target number of postings to gather.")


class PostingExtraction(BaseModel):
    """Per-posting structured extraction produced by the LLM (no numbers computed here)."""

    posting_id: str = Field(description="Exact ID of the job posting being extracted.")
    normalised_title: str = Field(description="Clean, standardised job title.")
    seniority: Literal["junior", "mid", "senior", "lead", "unspecified"] = Field(
        default="unspecified",
        description="Inferred seniority level from title and snippet.",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical or domain skills mentioned in the posting.",
    )


class BatchExtractionResult(BaseModel):
    """Wrapper for extracting a batch of job postings in one structured LLM call."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class Insight(BaseModel):
    """Single evidence-backed finding in the market brief."""

    text: str = Field(description="Concise finding grounded in the computed metrics.")
    confidence: ConfidenceTag = Field(description="Confidence tag computed from posting volume.")
    n_postings: int = Field(description="Number of postings backing this insight.")


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the customer success manager."""

    suggested_title: str = Field(description="Recommended job title to use in the posting.")
    salary_band: str = Field(
        description="Recommended salary band in target currency, or 'Not disclosed' if unavailable."
    )
    top_skills: list[str] = Field(
        description="Top skills employers ask for, to lead the job description with."
    )


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment."""

    label: HiringOutlookLabel
    reason: str = Field(description="One-line reason grounded in volume, pay, and recency.")


class RunNotes(BaseModel):
    """Audit trail of the agent run."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief output (serialized to brief.json and brief.md)."""

    summary: str = Field(description="2 to 3 sentences summarising the market for this role and location.")
    insights: list[Insight] = Field(description="Evidence-backed market insights.")
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes

