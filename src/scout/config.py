"""Configuration, constants, FX table, and LLM factory for Talent Market Scout."""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# --- Models ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")

# --- Adzuna API ---
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

# --- Graph & Batch Limits ---
MAX_CLARIFY_ROUNDS = 2
MAX_SEARCH_RETRIES = 2
MAX_TOOL_CALL_ROUNDS = 4
MIN_POSTINGS_THRESHOLD = 15  # Below this, broaden search (up to MAX_SEARCH_RETRIES)
BATCH_SIZE = 50
MAX_BATCH_CONCURRENCY = 2  # Keep low to respect Gemini free-tier RPM limits

# --- Confidence Thresholds ---
# High: n >= 30 postings gives a statistically stable sample AND consistent signal.
# Medium: 10-29 postings (or n >= 30 with mixed/inconsistent signal) is directional with caveats.
# Low: < 10 postings is thin evidence; treat as directional only.
CONFIDENCE_HIGH_MIN_POSTINGS = 30
CONFIDENCE_MEDIUM_MIN_POSTINGS = 10

# --- Country -> Local Currency ---
COUNTRY_CURRENCY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
}

# --- Static Approximate FX Rates (to USD, as of 2026-12-01) ---
# Used ONLY when the user explicitly requests a currency different from the
# searched country's local currency. Every conversion is logged in run_notes.
FX_AS_OF_DATE = "2026-12-01"
FX_RATES_TO_USD = {
    "USD": 1.0,
    "INR": 0.0118,  # ~84.7 INR = 1 USD
    "GBP": 1.27,
    "EUR": 1.06,
    "CAD": 0.71,
    "AUD": 0.65,
    "SGD": 0.74,
}


def get_llm(model_name: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Return a configured Gemini chat model with built-in retry for 429/transient errors."""
    return ChatGoogleGenerativeAI(
        model=model_name or GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=temperature,
        max_retries=3,
    )

