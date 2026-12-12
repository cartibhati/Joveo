"""Deterministic market metrics computed in Python (never by the LLM)."""

from collections import Counter
from datetime import datetime, timezone
import math
import statistics
from typing import Any

from scout.config import (
    CONFIDENCE_HIGH_MIN_POSTINGS,
    CONFIDENCE_MEDIUM_MIN_POSTINGS,
    COUNTRY_CURRENCY,
    FX_AS_OF_DATE,
    FX_RATES_TO_USD,
)
from scout.schemas import ConfidenceTag, HiringOutlookLabel

# --- Sample-size thresholds for salary & skill reporting ---
# >=10 employer-disclosed salaries gives a stable 25th-75th percentile band.
MIN_SALARY_SAMPLE_STRONG = 10
# 5-9 disclosed salaries is directional only (tagged Low); <5 is too thin to show a band.
MIN_SALARY_SAMPLE_WEAK = 5
# Require a skill to appear in >=3 postings so one-off buzzwords do not pollute recommendations.
MIN_SKILL_POSTINGS = 3

# Small alias dictionary for merging common skill spelling variants.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "sql": "SQL",
    "mysql": "MySQL",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "generative ai": "Generative AI",
    "genai": "Generative AI",
    "tableau": "Tableau",
    "docker": "Docker",
    "git": "Git",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
}


def normalise_skill(raw_skill: str) -> str:
    """Normalise skill casing and merge known spelling variants."""
    cleaned = " ".join(raw_skill.strip().split())
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def compute_confidence(n_postings: int, consistent: bool = True) -> ConfidenceTag:
    """Compute confidence tag deterministically from module-level thresholds."""
    if n_postings >= CONFIDENCE_HIGH_MIN_POSTINGS and consistent:
        return "High"
    if n_postings >= CONFIDENCE_MEDIUM_MIN_POSTINGS:
        return "Medium"
    return "Low"


def _annualise_salary(amount: float, currency: str) -> tuple[float, str | None]:
    """Infer hourly/monthly/annual pay by magnitude and return (annual_amount, note)."""
    if currency == "INR":
        if amount < 2_000:
            return amount * 2080, f"Converted hourly INR ({amount:,.0f}/hr) to annual (x2080)."
        if amount <= 300_000:
            return amount * 12, f"Converted monthly INR ({amount:,.0f}/mo) to annual (x12)."
        return amount, None
    # USD, GBP, EUR, CAD, AUD, SGD
    if amount < 200:
        return amount * 2080, f"Converted hourly {currency} ({amount:,.0f}/hr) to annual (x2080)."
    if amount <= 15_000:
        return amount * 12, f"Converted monthly {currency} ({amount:,.0f}/mo) to annual (x12)."
    return amount, None


def _convert_currency(amount: float, from_curr: str, to_curr: str) -> float:
    """Convert amount between two currencies using static FX_RATES_TO_USD."""
    if from_curr == to_curr:
        return amount
    usd_val = amount * FX_RATES_TO_USD[from_curr]
    return usd_val / FX_RATES_TO_USD[to_curr]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a pre-sorted non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def compute_salary_metrics(
    postings: list[dict[str, Any]],
    country: str,
    target_currency: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """Compute annual salary stats in one currency, ignoring Adzuna predicted salaries."""
    local_currency = COUNTRY_CURRENCY.get(country.lower(), "USD")
    req_curr = (target_currency or "").strip().upper()
    notes: list[str] = []

    use_currency = local_currency
    converting = False
    if req_curr and req_curr != local_currency:
        if req_curr in FX_RATES_TO_USD and local_currency in FX_RATES_TO_USD:
            use_currency = req_curr
            converting = True
            notes.append(
                f"Approximate FX conversion applied: {local_currency} -> {use_currency} "
                f"(1 {local_currency} = {FX_RATES_TO_USD[local_currency]} USD, "
                f"1 {use_currency} = {FX_RATES_TO_USD[use_currency]} USD, as of {FX_AS_OF_DATE})."
            )
        else:
            notes.append(
                f"Requested currency '{req_curr}' not in FX table; keeping local currency {local_currency}."
            )

    annual_values: list[float] = []
    predicted_skipped = 0
    period_conversions = 0

    for p in postings:
        if str(p.get("salary_is_predicted", "0")) == "1":
            predicted_skipped += 1
            continue
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        vals = [float(v) for v in (s_min, s_max) if v is not None and float(v) > 0]
        if not vals:
            continue
        mid = sum(vals) / len(vals)
        annual, conv_note = _annualise_salary(mid, local_currency)
        if conv_note:
            period_conversions += 1
        if converting:
            annual = _convert_currency(annual, local_currency, use_currency)
        annual_values.append(annual)

    if predicted_skipped:
        notes.append(
            f"Excluded {predicted_skipped} Adzuna-predicted salaries (salary_is_predicted == '1')."
        )
    if period_conversions:
        notes.append(
            f"Normalised {period_conversions} hourly/monthly salaries to annual figures by magnitude."
        )

    # Drop statistical outliers using 1.5*IQR when we have at least 4 disclosed salaries.
    outliers_dropped = 0
    if len(annual_values) >= 4:
        sorted_raw = sorted(annual_values)
        q1 = _percentile(sorted_raw, 0.25)
        q3 = _percentile(sorted_raw, 0.75)
        iqr = q3 - q1
        if iqr > 0:
            low_fence = q1 - 1.5 * iqr
            high_fence = q3 + 1.5 * iqr
            filtered = [v for v in sorted_raw if low_fence <= v <= high_fence]
            outliers_dropped = len(sorted_raw) - len(filtered)
            if filtered:
                annual_values = filtered
    if outliers_dropped:
        notes.append(f"Dropped {outliers_dropped} salary outlier(s) via 1.5x IQR filter.")

    total = len(postings)
    disclosed = len(annual_values)
    share = round(disclosed / total, 4) if total else 0.0

    if disclosed < MIN_SALARY_SAMPLE_WEAK:
        return {
            "currency": use_currency,
            "converted": converting,
            "disclosed_count": disclosed,
            "total_postings": total,
            "disclosed_share": share,
            "median": None,
            "p25": None,
            "p75": None,
            "confidence": "Low",
            "band_text": f"Insufficient pay data (n={disclosed})",
        }, notes

    sorted_clean = sorted(annual_values)
    med = round(statistics.median(sorted_clean))
    p25 = round(_percentile(sorted_clean, 0.25))
    p75 = round(_percentile(sorted_clean, 0.75))

    if disclosed < MIN_SALARY_SAMPLE_STRONG:
        sal_conf: ConfidenceTag = "Low"
        band_text = (
            f"{use_currency} {p25:,} - {p75:,} (Median: {use_currency} {med:,}) "
            f"[directional, n={disclosed}]"
        )
    else:
        sal_conf = compute_confidence(disclosed, consistent=True)
        band_text = f"{use_currency} {p25:,} - {p75:,} (Median: {use_currency} {med:,})"

    return {
        "currency": use_currency,
        "converted": converting,
        "disclosed_count": disclosed,
        "total_postings": total,
        "disclosed_share": share,
        "median": med,
        "p25": p25,
        "p75": p75,
        "confidence": sal_conf,
        "band_text": band_text,
    }, notes


def compute_recency_metrics(
    postings: list[dict[str, Any]],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute posting recency counts and median age in days."""
    ref = now or datetime.now(timezone.utc)
    ages: list[float] = []
    last_7 = 0
    last_30 = 0

    for p in postings:
        raw_dt = (p.get("created") or "").strip()
        if not raw_dt:
            continue
        try:
            dt = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (ref - dt).total_seconds() / 86400.0)
            ages.append(age_days)
            if age_days <= 7.0:
                last_7 += 1
            if age_days <= 30.0:
                last_30 += 1
        except ValueError:
            continue

    return {
        "posted_last_7_days": last_7,
        "posted_last_30_days": last_30,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
    }


def compute_employer_metrics(postings: list[dict[str, Any]], top_n: int = 5) -> dict[str, Any]:
    """Compute top hiring employers and employer concentration."""
    counts: Counter[str] = Counter()
    for p in postings:
        comp = (p.get("company") or "").strip()
        if comp and comp.lower() != "unknown":
            counts[comp] += 1

    total_named = sum(counts.values())
    top = [{"company": name, "count": cnt} for name, cnt in counts.most_common(top_n)]
    top_share = round(top[0]["count"] / len(postings), 4) if top and postings else 0.0
    return {
        "unique_employers": len(counts),
        "named_company_postings": total_named,
        "top_employers": top,
        "top_employer_share": top_share,
    }


def compute_skill_metrics(
    extractions: list[dict[str, Any]],
    total_postings: int,
    min_postings: int = MIN_SKILL_POSTINGS,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Count each normalised skill at most once per posting and filter by min_postings."""
    skill_counts: Counter[str] = Counter()
    for ext in extractions:
        unique_in_posting = {
            norm
            for raw in (ext.get("skills") or [])
            if (norm := normalise_skill(str(raw)))
        }
        for skill in unique_in_posting:
            skill_counts[skill] += 1

    denom = total_postings or len(extractions) or 1
    filtered = [
        (skill, cnt) for skill, cnt in skill_counts.most_common() if cnt >= min_postings
    ][:top_n]
    return [
        {
            "skill": skill,
            "count": cnt,
            "share": round(cnt / denom, 4),
            "confidence": compute_confidence(cnt),
            "display": f"{skill} ({cnt}/{denom})",
        }
        for skill, cnt in filtered
    ]


def compute_hiring_outlook(
    total_market_count: int,
    sample_size: int,
    recency: dict[str, Any],
    employers: dict[str, Any],
    salary: dict[str, Any],
) -> dict[str, str]:
    """Determine HiringOutlook using total Adzuna market count and employer concentration."""
    unique_emp = employers.get("unique_employers", 0)
    top_emp_share = employers.get("top_employer_share", 0.0)
    disclosed_share = salary.get("disclosed_share", 0.0)
    last_7 = recency.get("posted_last_7_days", 0)

    label: HiringOutlookLabel
    if total_market_count >= 50 and unique_emp >= 15:
        label = "Competitive"
        reason = (
            f"{total_market_count:,} open postings on Adzuna ({unique_emp} unique employers in "
            f"n={sample_size} sample, {last_7} in last 7 days); pay transparency ({disclosed_share:.0%}) "
            "and clear skill positioning matter."
        )
    elif total_market_count < 15 or (unique_emp <= 5 and total_market_count < 25):
        label = "Hard to fill"
        reason = (
            f"Thin market volume ({total_market_count:,} open postings on Adzuna, {unique_emp} unique "
            f"employers in n={sample_size} sample, top employer share {top_emp_share:.0%}); "
            "expect narrower candidate pool."
        )
    else:
        label = "Favourable"
        reason = (
            f"Moderate demand ({total_market_count:,} open postings on Adzuna, {unique_emp} unique "
            f"employers in n={sample_size} sample) with manageable competition."
        )

    return {"label": label, "reason": reason}


def compute_all_metrics(
    postings: list[dict[str, Any]],
    extractions: list[dict[str, Any]],
    country: str,
    target_currency: str = "",
    total_market_count: int | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Aggregate all deterministic metrics and confidence tags from postings + extractions."""
    sample_size = len(postings)
    market_count = total_market_count if total_market_count is not None else sample_size
    salary, salary_notes = compute_salary_metrics(postings, country=country, target_currency=target_currency)
    recency = compute_recency_metrics(postings, now=now)
    employers = compute_employer_metrics(postings)
    top_skills = compute_skill_metrics(extractions, total_postings=sample_size)
    outlook = compute_hiring_outlook(market_count, sample_size, recency, employers, salary)

    seniority_counts: Counter[str] = Counter(
        (ext.get("seniority") or "unspecified") for ext in extractions
    )

    top_skill_n = top_skills[0]["count"] if top_skills else 0
    metrics = {
        "total_market_count": market_count,
        "posting_count": sample_size,
        "confidence": {
            "volume": compute_confidence(sample_size, consistent=True),
            "salary": salary["confidence"],
            "skills": compute_confidence(top_skill_n, consistent=bool(top_skills)),
        },
        "recency": recency,
        "employers": employers,
        "salary": salary,
        "top_skills": top_skills,
        "seniority_breakdown": dict(seniority_counts),
        "hiring_outlook": outlook,
    }
    return metrics, salary_notes
