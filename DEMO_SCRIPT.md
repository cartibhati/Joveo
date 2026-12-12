# 2–3 Minute Demo Walkthrough Script

**0:00 – 0:30 | Problem & Architecture Overview**
- Open `README.md` (Mermaid diagram) and `src/scout/state.py`.
- Say: *"Talent Market Scout turns a hiring request into an evidence-backed brief. The core rule is **LLM extracts, Python computes**: the LLM handles ambiguity, tool arguments, and per-posting skill extraction, while `metrics.py` computes every number deterministically."*
- Point out `ScoutState` fields (`request`, `clarify_count`, `retry_count`, `batch_results` with `operator.add`, `metrics`, `brief`).

**0:30 – 1:15 | Live Run 1: Ambiguous Request (`"Engineer, Texas"`)**
- Run in terminal:
  ```powershell
  .venv\Scripts\python.exe app.py --role "Engineer" --location "Texas"
  ```
- Show the **first `interrupt()`** pausing at `clarify` and printing 2 targeted questions.
- Type: `Software Engineer, Austin, Texas`.
- Show the **second `interrupt()`** at `approve_plan` displaying the drafted `SearchPlan` (`country: "us"`, `Austin, Texas`), press Enter to approve.
- Highlight the generated `brief.md`: point out `Salary Band`, `Hiring Outlook`, `Confidence` tags (`[High | n=50]`, `[Low | n=50]`), and `Run Notes` (`Excluded X Adzuna-predicted salaries`).

**1:15 – 2:00 | Code Deep-Dive (`graph.py`, `tools.py`, `metrics.py`)**
- Open `src/scout/graph.py`: point out `MemorySaver`, conditional edges `route_after_clarity`, `route_tool_calls` (round cap), and `route_after_dedupe` (`broaden_search` max 2 retries vs. `Send` API fan-out).
- Open `src/scout/metrics.py`: show `salary_is_predicted == "1"` exclusion, hourly/monthly annualisation, 1.5x IQR outlier filtering, `SKILL_ALIASES` + once-per-posting `set` counting, and `CONFIDENCE_HIGH_MIN_POSTINGS = 30`.

**2:00 – 2:30 | Streamlit UI & Tests**
- Run `pytest -v` (22 tests passing in ~3.5s with fake LLMs, no API key needed).
- Briefly show `ui.py` (69 lines) handling both `interrupt()` pauses in the browser, and wrap up with known limitations (truncated Adzuna snippets, low pay disclosure).
