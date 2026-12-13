# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** (Python 3.12) that turns a hiring request (`role`, `location`, and optional `seniority`, `remote`, `currency`) into an evidence-backed talent market brief (`brief.json` and `brief.md`): active job volume, employer concentration, annualised compensation bands, top requested skills, and a hiring outlook.

## Key Design Principle: LLM Extracts, Python Computes

- **LLM** handles ambiguity detection (`assess_clarity`), search-plan drafting (`plan_search`), Adzuna tool-call arguments (`fetch_postings`), per-posting skill/seniority extraction (`analyse_batch`), and narrative synthesis (`write_brief`).
- **Python (`metrics.py`)** deterministically computes every number: posting counts, recency, top employers, salary median & 25th–75th percentiles, pay-disclosure share, once-per-posting skill counts (with alias merging), confidence tags (`High >= 30`, `Medium 10–29`, `Low < 10`), and hiring outlook.

## Architecture

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_clarity(assess_clarity)
	clarify(clarify)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	tools(tools<hr/><small><em>__tools = search_adzuna_jobs</em></small>)
	dedupe_filter(dedupe_filter)
	broaden_search(broaden_search)
	analyse_batch(analyse_batch)
	aggregate(aggregate)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	aggregate --> write_brief;
	analyse_batch --> aggregate;
	approve_plan --> fetch_postings;
	assess_clarity -.-> clarify;
	assess_clarity -.-> plan_search;
	broaden_search --> fetch_postings;
	clarify --> assess_clarity;
	dedupe_filter -.-> analyse_batch;
	dedupe_filter -.-> broaden_search;
	fetch_postings -.-> dedupe_filter;
	fetch_postings -.-> tools;
	intake --> assess_clarity;
	plan_search --> approve_plan;
	tools --> fetch_postings;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Setup (Python 3.12 pinned via `uv`)

```bash
uv venv --python 3.12 .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (free tier at https://developer.adzuna.com/)
- `GEMINI_API_KEY` (https://aistudio.google.com/apikey)
- `GEMINI_MODEL` and `GEMINI_FALLBACK_MODEL` (configured in `.env`)

## How to Run

### CLI
```bash
# Clear request (skips clarifying pause, pauses for search plan approval)
python app.py --role "Data Analyst" --location "Bangalore"

# Ambiguous request (triggers clarifying pause + resume, then plan approval)
python app.py --role "Engineer" --location "Texas"

# Non-interactive plan approval
python app.py --role "Data Analyst" --location "Bangalore" --auto-approve-plan
```
Outputs are written to `outputs/brief.json`, `outputs/brief.md`, and `outputs/questions_asked.md` (or `--out-dir <path>`).

### Web UI (FastAPI + Modern Web UI)
```bash
uvicorn web_app:app --reload
# Open http://127.0.0.1:8000
```

### Streamlit UI (minimal alternative)
```bash
streamlit run ui.py
```

### Tests (no API key required)
```bash
pytest -v
```

## Project Layout

```text
├── app.py                  # Interactive CLI runner (interrupt/resume on thread_id)
├── web_app.py              # FastAPI SSE backend for the modern web UI
├── static/index.html       # Responsive HTML/CSS/JS dashboard & HITL controls
├── ui.py                   # Minimal Streamlit UI alternative
├── pyproject.toml          # Python >= 3.11 & pytest config
├── requirements.txt
├── .env.example
├── src/scout/
│   ├── config.py           # Env loading, constants, confidence thresholds, FX table, LLM factory
│   ├── state.py            # Typed ScoutState with field-by-field documentation
│   ├── schemas.py          # Pydantic schemas for structured outputs & MarketBrief
│   ├── tools.py            # @tool search_adzuna_jobs with tenacity backoff & error returns
│   ├── metrics.py          # Deterministic salary, recency, employer, skill, confidence & outlook math
│   ├── nodes.py            # Graph nodes & conditional routing functions
│   └── graph.py            # LangGraph StateGraph + MemorySaver checkpointer
├── tests/                  # Deterministic unit & edge-case tests using fake LLMs
└── samples/                # Saved clear & ambiguous sample runs
```

## Known Limitations

- **Truncated descriptions:** Adzuna's search API returns truncated job description snippets (~500 chars), not full job descriptions. Skill extraction reflects snippet mentions only and may miss skills listed further down.
- **Adzuna predicted salaries excluded:** Adzuna flags estimated pay with `salary_is_predicted == "1"`. We exclude predicted values so pay metrics reflect employer-disclosed salaries only, which often lowers the disclosed sample size (`n`).
- **Country coverage & FX conversion:** Coverage is limited to Adzuna's supported country codes (`in`, `us`, `gb`, `ca`, `au`, `de`, `fr`, `nl`, `sg`). Salaries are reported in local currency by default; explicit cross-currency conversion uses a static approximate FX table logged in `run_notes`.
- **Single-batch Adzuna fetch depth:** Bounded tool-call rounds (`MAX_TOOL_CALL_ROUNDS = 4`) cap API usage and latency, so very broad markets are sampled rather than exhaustively scraped.

