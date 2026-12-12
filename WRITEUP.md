# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture
The agent is built as an explicit LangGraph `StateGraph` (`src/scout/graph.py`) backed by a typed `ScoutState` dictionary (`src/scout/state.py`). Every routing decision lives in the graph topology:
- **Clarity gate (`assess_clarity` -> `clarify` or `plan_search`):** Uses structured output (`ClarityAssessment`) to separate clear requests (e.g. `"Data Analyst, Bangalore"`) from ambiguous ones (e.g. `"Engineer, Texas"`), capped at `MAX_CLARIFY_ROUNDS = 2`.
- **Bounded tool loop (`fetch_postings` <-> `tools`):** The LLM is bound to `search_adzuna_jobs` (`@tool`) and chooses title variants, location, `max_days_old`, and page numbers, capped at `MAX_TOOL_CALL_ROUNDS = 4`.
- **Volume retry loop (`dedupe_filter` -> `broaden_search` -> `fetch_postings`):** If deduplicated postings fall below `MIN_POSTINGS_THRESHOLD = 15`, `broaden_search` widens `max_days_old` (retry 1) and then drops city filtering for a country-wide search (retry 2) before proceeding.
- **Parallel batch extraction (`Send` API):** `route_after_dedupe` fans out postings in chunks of 50 to parallel `analyse_batch` nodes, merging extractions via an `operator.add` reducer on `batch_results` with `max_concurrency = 2` for free-tier rate limits.

The core design rule is **LLM extracts, Python computes**. The LLM only extracts per-posting skills/seniority and writes the final narrative from a pre-computed `metrics` JSON object. Every number—salary medians, 25th–75th percentiles, pay disclosure share, recency, once-per-posting skill counts, confidence tags (`High >= 30`, `Medium 10–29`, `Low < 10`), and hiring outlook—is computed deterministically in `src/scout/metrics.py`.

## 2. Human-in-the-Loop
The graph has two explicit `interrupt()` pauses, persisted per `thread_id` via `MemorySaver`:
1. **`clarify`:** Suspends when `is_clear=False`, returning 1–3 targeted questions in `__interrupt__`. Resuming with `Command(resume=answer)` merges the user's answer into `user_answers` and loops back to `assess_clarity` so the updated context is re-evaluated.
2. **`approve_plan`:** Suspends after `plan_search` so the user can inspect, approve, or edit the proposed `SearchPlan` (titles, country code, `max_days_old`) before any Adzuna API calls execute.

Because state is checkpointed by `thread_id`, both the CLI (`app.py`) and Streamlit UI (`ui.py`) drive the exact same graph without blocking in-process.

## 3. Failure Modes
- **Snippet truncation:** Adzuna returns ~500-character description snippets, so skill counts under-report skills mentioned late in full job descriptions. To avoid noise from one-off mentions, we filter out skills appearing in fewer than `MIN_SKILL_POSTINGS = 3` postings.
- **Low pay disclosure:** In markets like India, most postings omit pay or carry Adzuna's `salary_is_predicted == "1"` estimate (which we exclude). We enforce `MIN_SALARY_SAMPLE_WEAK = 5` (below 5 shows `Insufficient pay data`) and `MIN_SALARY_SAMPLE_STRONG = 10` (5–9 shows a `directional` Low-confidence band).
- **Hourly/monthly magnitude heuristics:** Detecting hourly vs. monthly vs. annual pay by numeric thresholds can misclassify edge-case part-time annual salaries or executive monthly retainers.
- **Location mapping:** Non-standard or multi-city location strings rely on the LLM's 2-letter country mapping in `plan_search`; obscure regions not supported by Adzuna fail gracefully with logged tool errors.

## 4. What's Next
- Replace `MemorySaver` with a persistent checkpointer (`SqliteSaver` / Postgres) and add a `LangGraph Store` for cross-run user preferences (e.g., default currency).
- Add a second public jobs source or full-description fetch (where terms permit) to eliminate snippet-truncation bias.
- Add live FX rate lookup with caching and expose a simple FastAPI endpoint for CRM/ATS integration.

