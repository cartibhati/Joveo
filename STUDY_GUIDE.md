# Talent Market Scout — Interview Study Guide

This guide explains the core files line-by-line so you can defend every design decision in a live interview, including **what would break if you removed X**.

---

## Phase 1: `src/scout/graph.py`

`build_graph(checkpointer=None)` wires together the LangGraph `StateGraph`.

- **`builder = StateGraph(ScoutState)`**: Registers the typed dictionary schema so LangGraph knows every state key and reducer (like `add_messages` on `messages`).
  - *What breaks if removed?* LangGraph would not know how to merge node outputs into state, and `messages` would overwrite instead of append.
- **`builder.add_node(...)`**: Registers each step (`intake`, `assess_clarity`, `clarify`, `plan_search`, `fetch_postings`, `tools`, `dedupe_filter`, `analyse_batches`, `aggregate`, `write_brief`).
  - **`ToolNode([search_adzuna_jobs])`**: Prebuilt LangGraph node that inspects the last `AIMessage.tool_calls`, executes `@tool` functions, and appends `ToolMessage` results to `state["messages"]`.
  - *What breaks if removed?* The LLM could emit tool calls, but nothing would execute them or return results.
- **`add_conditional_edges("assess_clarity", route_after_clarity, ...)`**:
  - Routes to `"clarify"` when `is_clear` is `False` (and `clarify_count < 2`), or `"plan_search"` when clear.
  - `add_edge("clarify", "assess_clarity")` creates the human-in-the-loop loop so the user's answer is re-evaluated.
  - *What breaks if removed?* Ambiguous requests like `"Engineer, Texas"` would either skip clarification or loop without re-evaluating the answer.
- **`add_conditional_edges("fetch_postings", route_tool_calls, ...)`** + **`add_edge("tools", "fetch_postings")`**:
  - Implements the ReAct-style tool loop where the LLM decides which Adzuna queries/pages to call, capped by `MAX_TOOL_CALL_ROUNDS`.
  - *What breaks if the round cap is removed?* A confused model could call `search_adzuna_jobs` in an infinite loop, burning API quota.
- **`builder.compile(checkpointer=checkpointer or MemorySaver())`**:
  - Compiles the graph with a checkpointer so `interrupt()` can snapshot state by `thread_id` and resume from the exact node (`clarify`) on `Command(resume=...)`.
  - *What breaks if `MemorySaver` is removed?* `interrupt()` raises a runtime error because LangGraph cannot persist or resume paused state without a checkpointer.

---

## Phase 1: `src/scout/nodes.py`

- **`_structured_llm(schema, llm=None)`**:
  - Wraps `with_structured_output(schema)` with `.with_retry(stop_after_attempt=2)` and `.with_fallbacks([fallback_struct])` (using `GEMINI_FALLBACK_MODEL`).
  - *What breaks if removed?* A single malformed JSON response from the LLM would crash the run instead of retrying or falling back.
- **`intake(state)`**:
  - Normalises `request` keys and initialises counters (`clarify_count=0`, `retry_count=0`, `tool_call_rounds=0`) and empty lists so downstream nodes never hit `KeyError`.
- **`assess_clarity(state)`**:
  - Checks `clarify_count >= MAX_CLARIFY_ROUNDS` first as a hard guard. Otherwise asks the structured LLM whether `role` and `location` are specific enough, returning `is_clear` and 1–3 `questions`.
  - *What breaks if the `MAX_CLARIFY_ROUNDS` guard is removed?* A user who keeps giving vague answers could be trapped in an endless `clarify` loop.
- **`clarify(state)`**:
  - Calls `interrupt({"questions": questions})`. LangGraph pauses execution and surfaces `questions` in `result["__interrupt__"]`. On `Command(resume=answer)`, execution resumes right after `interrupt()`, appends `answer` to `user_answers`, and increments `clarify_count`.
  - *What breaks if `interrupt()` is replaced with Python `input()`?* The graph could not pause/resume across HTTP requests, Streamlit reruns, or separate processes—it would block the thread in-process.
- **`plan_search(state)`**:
  - Uses `SearchPlan` structured output to map location to Adzuna's 2-letter country code (`Bangalore -> in`, `Texas -> us`) and draft 1–3 title variants, then seeds `messages` with a `SystemMessage` + `HumanMessage`.
- **`fetch_postings(state)`**:
  - Binds `search_adzuna_jobs` with `.bind_tools([search_adzuna_jobs])` so the model chooses `what`, `where`, `country`, `page`, and `max_days_old`, and increments `tool_call_rounds`.
- **`dedupe_filter(state)`**:
  - Parses `ToolMessage` JSON payloads from `messages`, logs any `ok=False` errors into `run_notes` and `errors` (without crashing), and deduplicates postings by `id` and `(title, company, location)` signature.
  - *What breaks if removed?* Calling multiple title variants (e.g. `"Data Analyst"` and `"Business Data Analyst"`) would double-count the same job postings in metrics.


---

## Phase 2: `src/scout/metrics.py` (Deterministic Computation)

The core rule is **LLM extracts, Python computes**. Every number in the brief is produced here so the LLM cannot hallucinate counts, medians, or confidence levels.

- **`SKILL_ALIASES` & `normalise_skill(raw_skill)`**:
  - Maps spelling variants (`"postgres"`, `"js"`, `"powerbi"`) to canonical names (`"PostgreSQL"`, `"JavaScript"`, `"Power BI"`).
  - *What breaks if removed?* `"Postgres"` and `"PostgreSQL"` would be counted as two separate skills, under-reporting true employer demand.
- **`compute_skill_metrics(extractions, total_postings)`**:
  - Uses a `set` per posting (`unique_in_posting`) before incrementing `Counter` so a posting that repeats `"SQL"` three times only counts once.
  - *What breaks if the per-posting `set` is removed?* Verbose job descriptions would skew skill rankings.
- **`compute_confidence(n_postings, consistent)`**:
  - Reads `CONFIDENCE_HIGH_MIN_POSTINGS = 30` and `CONFIDENCE_MEDIUM_MIN_POSTINGS = 10` from `config.py`.
  - *What breaks if delegated to the LLM?* The LLM could label a 4-posting sample as `"High"` confidence.
- **`_annualise_salary` & `compute_salary_metrics`**:
  - Explicitly skips `salary_is_predicted == "1"` (Adzuna estimates, not employer-disclosed pay).
  - Normalises hourly (`< 200` USD or `< 2000` INR -> `x2080`) and monthly (`<= 15,000` USD or `<= 300,000` INR -> `x12`) values to annual.
  - Drops statistical outliers via `1.5 * IQR` when `n >= 4`.
  - Reports in the local currency of `country` by default; converts via `FX_RATES_TO_USD` **only** if `request.currency` differs, logging the approximate rates and `FX_AS_OF_DATE`.
  - *What breaks if `salary_is_predicted` filtering or `_annualise_salary` is removed?* Estimated salaries would inflate disclosure rates, and an hourly rate like `$60/hr` averaged with `$120,000/yr` would corrupt the median.
- **`compute_hiring_outlook`**:
  - Deterministically picks `Competitive`, `Hard to fill`, or `Favourable` from posting volume, unique employers, 7-day recency, and pay disclosure share.

---

## Phase 2 Additions to `nodes.py` & `graph.py`

- **`route_after_dedupe` & `broaden_search`**:
  - If `len(postings) < MIN_POSTINGS_THRESHOLD (15)` and `retry_count < 2`, `broaden_search` widens `max_days_old` (retry 1) and then drops city restriction to country-wide (retry 2), resetting `tool_call_rounds = 0` and looping back to `fetch_postings`.
  - *What breaks if `retry_count` cap is removed?* Niche roles with <15 postings nationwide would loop forever.
- **`analyse_batches`**:
  - Chunks `postings` into batches of `BATCH_SIZE = 50` and calls `_extract_one_batch` (structured output) so large result sets stay within the context window.
- **`aggregate` & `write_brief`**:
  - `aggregate` runs `compute_all_metrics` and stores `metrics` in state.
  - `write_brief` passes **only** `metrics` JSON (not raw postings) to `_structured_llm(MarketBrief)` and deterministically populates `run_notes` from state.

---

## Phase 3: Parallel `Send` API, Second Pause & Streamlit UI

- **`state.py` (`batch_results: Annotated[list[dict[str, Any]], operator.add]`)**:
  - Uses Python's `operator.add` reducer so parallel `analyse_batch` nodes can each return `{"batch_results": [...]}` and LangGraph concatenates them safely.
  - *What breaks if `operator.add` is removed?* Parallel `Send` branches would raise `InvalidUpdateError` because multiple nodes cannot overwrite the same non-reducer key in one superstep.
- **`nodes.py` (`route_after_dedupe` + `analyse_batch`)**:
  - When `len(postings) >= 15` (or retries are exhausted), `route_after_dedupe` returns a list of `Send("analyse_batch", {"batch": chunk})` objects (50 postings each), bounded by `max_concurrency=2` in `config` to respect Gemini free-tier RPM limits.
  - *What breaks if `analyse_batch` wrote to `run_notes`?* `run_notes` has no reducer, so parallel branches writing to it would collide; instead, `aggregate` writes `run_notes` after the fan-in.
- **`nodes.py` (`approve_plan`)**:
  - Adds a second `interrupt({"plan": plan})` after `plan_search` so the user can review or edit `title_variants`, `location`, `country`, or `max_days_old` before any Adzuna API calls run.
- **`ui.py` (Streamlit)**:
  - Stores `graph` and `thread_id` in `st.session_state`, inspects `res["__interrupt__"][0].value` for `"questions"` or `"plan"`, and resumes via `Command(resume=...)` followed by `st.rerun()`.

---

## Phase 4: Quick Interview Cheat-Sheet

- **Why `StateGraph` + `TypedDict`?** Explicit control flow, inspectable state at every step, and `add_messages` / `operator.add` reducers for tool loops and `Send` fan-out.
- **Why `interrupt()` + `MemorySaver`?** Suspends execution cleanly on a `thread_id` without blocking a process, enabling both CLI and Streamlit UI to resume with `Command(resume=...)`.
- **Why `LLM extracts, Python computes`?** Prevents hallucinated medians, percentages, and confidence tags; every number in `brief.md` is traceable to `metrics.py`.
- **How are edge cases handled?** `MAX_CLARIFY_ROUNDS=2`, `MAX_TOOL_CALL_ROUNDS=4`, `MAX_SEARCH_RETRIES=2`, `tenacity` backoff on Adzuna 429/timeouts with structured error dicts, `with_retry` + `with_fallbacks` on structured LLM calls, and `Send` API batching at 50 postings for `>200` results.

---

## Output-Quality Fixes (Post-Phase 4)

- **`total_market_count` (`state.py`, `nodes.py`, `metrics.py`)**: Captures Adzuna's `count` on the first successful `ToolMessage` so `HiringOutlook` and the brief summary distinguish total open market volume (`N open postings on Adzuna`) from the fetched sample (`M`).
- **`MIN_SALARY_SAMPLE_WEAK = 5` & `MIN_SALARY_SAMPLE_STRONG = 10` (`metrics.py`)**: Prevents misleading percentile bands on tiny samples (`<5` -> `Insufficient pay data`, `5–9` -> `directional` + `Low`).
- **Per-insight confidence (`write_brief`)**: Recomputes `ins.confidence = compute_confidence(ins.n_postings)` in Python so an insight with `n=5` can never be tagged `High`.
- **`MIN_SKILL_POSTINGS = 3` (`metrics.py`)**: Filters noisy single-posting skills and formats each as `"Skill (count/total)"`.
- **Clarified title (`plan_search` + `write_brief`)**: Stores `clarified_role` from `SearchPlan.title_variants[0]` so `suggested_title` reflects the clarified role (e.g., `"Software Engineer"`, not `"Engineer"`).
