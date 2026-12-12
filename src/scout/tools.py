"""Adzuna Jobs API tool with tenacity retries and structured error handling."""

from typing import Any
import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from scout.config import ADZUNA_APP_ID, ADZUNA_APP_KEY, ADZUNA_BASE_URL


class RetryableAdzunaError(Exception):
    """Raised on HTTP 429 or 5xx responses so tenacity retries with backoff."""


@retry(
    retry=retry_if_exception_type((RetryableAdzunaError, httpx.TimeoutException, httpx.TransportError)),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_adzuna_page(
    country: str,
    page: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Execute one GET request against the Adzuna search endpoint with retries."""
    url = f"{ADZUNA_BASE_URL}/{country.lower()}/search/{page}"
    with httpx.Client(timeout=15.0) as client:
        response = client.get(url, params=params)
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableAdzunaError(f"Adzuna HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()


def _normalise_result(item: dict[str, Any], country: str) -> dict[str, Any]:
    """Keep only the fields needed downstream so state stays compact."""
    company = item.get("company") or {}
    location = item.get("location") or {}
    return {
        "id": str(item.get("id", "")),
        "title": item.get("title") or "",
        "company": company.get("display_name") or "Unknown",
        "location": location.get("display_name") or "",
        "country": country.lower(),
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": str(item.get("salary_is_predicted", "0")),
        "description": item.get("description") or "",
        "created": item.get("created") or "",
        "redirect_url": item.get("redirect_url") or "",
    }


@tool
def search_adzuna_jobs(
    what: str,
    where: str,
    country: str = "us",
    page: int = 1,
    max_days_old: int = 30,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """Search Adzuna for job postings matching a title, location, country, and recency window.

    Args:
        what: Job title or keywords (e.g. 'Data Analyst', 'Software Engineer').
        where: City, state, or region (e.g. 'Bangalore', 'Austin, Texas').
        country: 2-letter Adzuna country code ('in', 'us', 'gb', 'ca', 'au', etc.).
        page: 1-based result page number.
        max_days_old: Only return postings created within this many days.
        results_per_page: Number of results per page (1 to 50).
    """
    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:
        return {
            "ok": False,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
            "count": 0,
            "postings": [],
        }

    clamped_rpp = max(1, min(results_per_page, 50))
    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "results_per_page": clamped_rpp,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }

    try:
        data = _fetch_adzuna_page(country=country, page=page, params=params)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Adzuna API request failed: {exc}",
            "count": 0,
            "postings": [],
        }

    raw_results = data.get("results") or []
    postings = [_normalise_result(item, country) for item in raw_results]
    return {
        "ok": True,
        "error": None,
        "count": data.get("count", len(postings)),
        "returned": len(postings),
        "postings": postings,
    }

