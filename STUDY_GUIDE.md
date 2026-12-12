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

