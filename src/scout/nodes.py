"""LangGraph node implementations for Talent Market Scout."""

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt

from scout.config import (
    BATCH_SIZE,
    GEMINI_FALLBACK_MODEL,
    MAX_CLARIFY_ROUNDS,
    MAX_SEARCH_RETRIES,
    MAX_TOOL_CALL_ROUNDS,
    MIN_POSTINGS_THRESHOLD,
    get_llm,
)
from scout.metrics import compute_all_metrics, compute_confidence
from scout.schemas import (
    BatchExtractionResult,
    ClarityAssessment,
    HiringOutlook,
    MarketBrief,
    RunNotes,
    SearchPlan,
)
from scout.state import ScoutState
from scout.tools import search_adzuna_jobs


def _structured_llm(schema: type, llm=None):
    """Return a structured-output runnable with retry and a lighter fallback model."""
    primary = llm or get_llm()
    fallback = get_llm(model_name=GEMINI_FALLBACK_MODEL)
    primary_struct = primary.with_structured_output(schema).with_retry(stop_after_attempt=2)
    fallback_struct = fallback.with_structured_output(schema)
    return primary_struct.with_fallbacks([fallback_struct])


def intake(state: ScoutState) -> dict[str, Any]:
    """Normalise the initial hiring request and initialise default state fields."""
    req = dict(state.get("request") or {})
    req.setdefault("role", "")
    req.setdefault("location", "")
    req.setdefault("seniority", "")
    req.setdefault("remote", "")
    req.setdefault("currency", "")
    return {
        "request": req,
        "clarifying_questions": state.get("clarifying_questions") or [],
        "user_answers": state.get("user_answers") or [],
        "clarify_count": state.get("clarify_count") or 0,
        "assumptions": state.get("assumptions") or [],
        "raw_postings": [],
        "total_market_count": 0,
        "postings": [],
        "retry_count": 0,
        "tool_call_rounds": 0,
        "batch_results": [],
        "metrics": {},
        "run_notes": state.get("run_notes") or [],
        "errors": state.get("errors") or [],
    }


def assess_clarity(state: ScoutState, llm=None) -> dict[str, Any]:
    """Decide whether the request is clear enough to search, or generate 1-3 questions."""
    req = state["request"]
    clarify_count = state.get("clarify_count", 0)
    answers = state.get("user_answers") or []
    assumptions = list(state.get("assumptions") or [])

    if clarify_count >= MAX_CLARIFY_ROUNDS:
        assumptions.append(
            f"Proceeded after {clarify_count} clarifying rounds with best-effort interpretation."
        )
        return {"is_clear": True, "assumptions": assumptions}

    prompt = (
        "You are a recruiting market analyst evaluating whether a hiring request is clear enough "
        "to query a jobs API.\n"
        "- Mark is_clear=True if BOTH the job role (specific function, e.g. 'Data Analyst') "
        "AND the location (specific city or unambiguous target, e.g. 'Bangalore') are clear.\n"
        "- Mark is_clear=False and ask 1 to 3 short, targeted questions if the role is too broad "
        "(e.g. 'Engineer', 'Manager', 'Developer' with no discipline) OR the location is a large "
        "state/country without clarifying whether they want a specific city, statewide, or remote "
        "(e.g. 'Texas').\n"
        "- If user answers are provided below and resolve the ambiguity (or if the user says "
        "'any'/'either'), mark is_clear=True and put any defaulted choices into assumptions_if_skipped.\n\n"
        f"Request: {json.dumps(req)}\n"
        f"Previous questions: {state.get('clarifying_questions') or []}\n"
        f"User answers so far: {answers}"
    )

    result: ClarityAssessment = _structured_llm(ClarityAssessment, llm=llm).invoke(prompt)
    assumptions.extend(result.assumptions_if_skipped)

    return {
        "is_clear": result.is_clear,
        "clarifying_questions": result.questions[:3]
        if not result.is_clear
        else state.get("clarifying_questions", []),
        "assumptions": assumptions,
    }


def clarify(state: ScoutState) -> dict[str, Any]:
    """Pause the graph with interrupt() to collect user answers to clarifying questions."""
    questions = state.get("clarifying_questions") or [
        "Could you clarify the exact job role and target city/remote preference?"
    ]
    # LangGraph suspends execution here and returns `questions` in __interrupt__.
    # Resuming via Command(resume=...) returns the user's answer into `answer`.
    answer = interrupt({"questions": questions})

    answers = list(state.get("user_answers") or [])
    if isinstance(answer, list):
        answers.extend(str(a) for a in answer)
    else:
        answers.append(str(answer))

    return {
        "user_answers": answers,
        "clarify_count": state.get("clarify_count", 0) + 1,
    }


def route_after_clarity(state: ScoutState) -> str:
    """Route to plan_search if clear or max clarify rounds reached; otherwise pause in clarify."""
    if state.get("is_clear") or state.get("clarify_count", 0) >= MAX_CLARIFY_ROUNDS:
        return "plan_search"
    return "clarify"


def plan_search(state: ScoutState, llm=None) -> dict[str, Any]:
    """Draft a structured search plan and seed the tool-calling message history."""
    req = dict(state["request"])
    answers = state.get("user_answers") or []

    prompt = (
        "Draft a search plan for the Adzuna jobs API based on the hiring request and any user answers.\n"
        "Map the location to a 2-letter Adzuna country code (e.g. Bangalore -> 'in', Texas/Austin -> 'us', "
        "London -> 'gb', Toronto -> 'ca', Sydney -> 'au').\n"
        "Provide 1 to 3 concise job title search variants, a clean location string, max_days_old (default 30), "
        "and target_postings (default 50).\n\n"
        f"Request: {json.dumps(req)}\n"
        f"User answers: {answers}"
    )

    plan: SearchPlan = _structured_llm(SearchPlan, llm=llm).invoke(prompt)
    plan_dict = plan.model_dump()
    req["country"] = plan.country.lower()
    if plan.title_variants:
        req["clarified_role"] = plan.title_variants[0]
    if plan.location:
        req["clarified_location"] = plan.location

    return {
        "request": req,
        "search_plan": plan_dict,
    }


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Second pause: let the user approve or edit the search plan before fetching."""
    plan = dict(state.get("search_plan") or {})
    req = dict(state.get("request") or {})
    assumptions = list(state.get("assumptions") or [])

    feedback = interrupt({"plan": plan})

    if isinstance(feedback, dict):
        plan.update({k: v for k, v in feedback.items() if v not in (None, "")})
        if "country" in plan:
            req["country"] = str(plan["country"]).lower()
        assumptions.append(f"User edited search plan: {json.dumps(feedback)}")
    elif isinstance(feedback, str) and feedback.strip() and feedback.strip().lower() not in {"ok", "yes", "approve", "approved", "y"}:
        # Try parsing JSON edits; otherwise treat as a location/title note
        try:
            parsed = json.loads(feedback)
            if isinstance(parsed, dict):
                plan.update(parsed)
                if "country" in plan:
                    req["country"] = str(plan["country"]).lower()
                assumptions.append(f"User edited search plan: {json.dumps(parsed)}")
        except json.JSONDecodeError:
            plan["title_variants"] = [feedback.strip()]
            assumptions.append(f"User updated search title to: {feedback.strip()}")

    system_msg = SystemMessage(
        content=(
            "You are a job market researcher. Use the `search_adzuna_jobs` tool to fetch real job postings "
            "according to the search plan. You may call the tool for 1-3 title variants or pages until you "
            "have gathered enough postings (around target_postings) or exhausted useful queries. "
            "When you are done calling tools, reply with a brief summary."
        )
    )
    human_msg = HumanMessage(
        content=f"Execute this approved search plan using `search_adzuna_jobs`:\n{json.dumps(plan)}"
    )

    return {
        "request": req,
        "search_plan": plan,
        "assumptions": assumptions,
        "messages": [system_msg, human_msg],
    }


def fetch_postings(state: ScoutState, llm=None) -> dict[str, Any]:
    """Invoke the tool-bound LLM to decide Adzuna search_adzuna_jobs arguments."""
    model = (llm or get_llm()).bind_tools([search_adzuna_jobs])
    response = model.invoke(state["messages"])
    return {
        "messages": [response],
        "tool_call_rounds": state.get("tool_call_rounds", 0) + 1,
    }


def route_tool_calls(state: ScoutState) -> str:
    """Continue to ToolNode if the model requested tool calls and round cap is not hit."""
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    rounds = state.get("tool_call_rounds", 0)
    if isinstance(last, AIMessage) and last.tool_calls and rounds < MAX_TOOL_CALL_ROUNDS:
        return "tools"
    return "dedupe_filter"


def dedupe_filter(state: ScoutState) -> dict[str, Any]:
    """Extract postings from ToolMessages, capture total Adzuna count, and deduplicate."""
    raw: list[dict[str, Any]] = []
    run_notes = list(state.get("run_notes") or [])
    errors = list(state.get("errors") or [])
    total_market_count = state.get("total_market_count", 0)

    for msg in state.get("messages") or []:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("ok") is True and not total_market_count and payload.get("count"):
            total_market_count = int(payload["count"])
        if payload.get("ok") is False and payload.get("error"):
            err = str(payload["error"])
            if err not in errors:
                errors.append(err)
                run_notes.append(f"Adzuna tool warning: {err}")
        for item in payload.get("postings") or []:
            raw.append(item)

    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []

    for p in raw:
        pid = str(p.get("id") or "").strip()
        sig = (
            (p.get("title") or "").strip().lower(),
            (p.get("company") or "").strip().lower(),
            (p.get("location") or "").strip().lower(),
        )
        if pid and pid in seen_ids:
            continue
        if sig in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(sig)
        deduped.append(p)

    retry_count = state.get("retry_count", 0)
    if len(deduped) < MIN_POSTINGS_THRESHOLD and retry_count >= MAX_SEARCH_RETRIES:
        note = (
            f"Search retries exhausted ({retry_count}/{MAX_SEARCH_RETRIES}); "
            f"proceeding with {len(deduped)} postings."
        )
        if note not in run_notes:
            run_notes.append(note)

    return {
        "raw_postings": raw,
        "total_market_count": total_market_count or len(deduped),
        "postings": deduped,
        "run_notes": run_notes,
        "errors": errors,
    }


def route_after_dedupe(state: ScoutState) -> str | list[Send]:
    """Broaden search if postings are below threshold and retries remain; else fan out batches via Send."""
    postings = state.get("postings") or []
    retry_count = state.get("retry_count", 0)
    if len(postings) < MIN_POSTINGS_THRESHOLD and retry_count < MAX_SEARCH_RETRIES:
        return "broaden_search"
    if not postings:
        return [Send("analyse_batch", {"batch": []})]
    return [
        Send("analyse_batch", {"batch": postings[i : i + BATCH_SIZE]})
        for i in range(0, len(postings), BATCH_SIZE)
    ]


def broaden_search(state: ScoutState) -> dict[str, Any]:
    """Widen search parameters (recency window and/or location) and trigger refetch."""
    retry_count = state.get("retry_count", 0) + 1
    plan = dict(state.get("search_plan") or {})
    run_notes = list(state.get("run_notes") or [])
    assumptions = list(state.get("assumptions") or [])

    if retry_count == 1:
        plan["max_days_old"] = max(int(plan.get("max_days_old", 30)), 60)
        msg_text = (
            f"Only {len(state.get('postings') or [])} postings found. Broaden retry 1/2: "
            f"increase max_days_old to {plan['max_days_old']} and try broader title variants "
            f"for {plan.get('location', '')} in country '{plan.get('country', 'us')}'."
        )
    else:
        plan["max_days_old"] = 90
        plan["location"] = ""
        msg_text = (
            f"Still only {len(state.get('postings') or [])} postings. Broaden retry 2/2: "
            f"search country-wide ('{plan.get('country', 'us')}') with where='' and max_days_old=90."
        )

    note = f"Broadened search (retry {retry_count}/{MAX_SEARCH_RETRIES}): {msg_text}"
    run_notes.append(note)
    assumptions.append(note)

    return {
        "retry_count": retry_count,
        "search_plan": plan,
        "tool_call_rounds": 0,
        "run_notes": run_notes,
        "assumptions": assumptions,
        "messages": [HumanMessage(content=msg_text)],
    }


def _extract_one_batch(batch: list[dict[str, Any]], llm=None) -> list[dict[str, Any]]:
    """Run structured per-posting extraction on a single batch of postings."""
    compact = [
        {
            "posting_id": str(p.get("id", "")),
            "title": p.get("title", ""),
            "company": p.get("company", ""),
            "description": (p.get("description") or "")[:450],
        }
        for p in batch
    ]
    prompt = (
        "Extract structured fields for each job posting below.\n"
        "For each posting, return:\n"
        "- posting_id: exact ID from input\n"
        "- normalised_title: clean standard job title\n"
        "- seniority: one of junior, mid, senior, lead, unspecified\n"
        "- skills: list of distinct technical/domain skills explicitly mentioned in the title or snippet.\n"
        "Do NOT invent skills not present in the text.\n\n"
        f"Postings:\n{json.dumps(compact)}"
    )
    res: BatchExtractionResult = _structured_llm(BatchExtractionResult, llm=llm).invoke(prompt)
    return [item.model_dump() for item in res.extractions]


def analyse_batch(state: dict[str, Any], llm=None) -> dict[str, Any]:
    """Analyse a single batch of postings (invoked in parallel via LangGraph Send API)."""
    batch = state.get("batch") or []
    if not batch:
        return {"batch_results": []}
    return {"batch_results": _extract_one_batch(batch, llm=llm)}


def analyse_batches(state: ScoutState, llm=None) -> dict[str, Any]:
    """Sequential fallback helper for analysing all postings in ~50-posting batches."""
    postings = state.get("postings") or []
    if not postings:
        return {"batch_results": []}
    extractions: list[dict[str, Any]] = []
    for i in range(0, len(postings), BATCH_SIZE):
        extractions.extend(_extract_one_batch(postings[i : i + BATCH_SIZE], llm=llm))
    return {"batch_results": extractions}


def aggregate(state: ScoutState) -> dict[str, Any]:
    """Compute all deterministic market metrics in Python from postings + extractions."""
    postings = state.get("postings") or []
    extractions = state.get("batch_results") or []
    req = state.get("request") or {}
    country = req.get("country") or (state.get("search_plan") or {}).get("country") or "us"
    currency = req.get("currency") or ""

    market_count = state.get("total_market_count") or len(postings)
    metrics, salary_notes = compute_all_metrics(
        postings=postings,
        extractions=extractions,
        country=country,
        target_currency=currency,
        total_market_count=market_count,
    )

    run_notes = list(state.get("run_notes") or [])
    if postings:
        limitation = "Adzuna descriptions are truncated snippets; skill extraction reflects snippet mentions only."
        if limitation not in run_notes:
            run_notes.append(limitation)
    else:
        no_post_note = "No postings retrieved; skipping batch skill extraction."
        if no_post_note not in run_notes:
            run_notes.append(no_post_note)

    for note in salary_notes:
        if note not in run_notes:
            run_notes.append(note)

    return {"metrics": metrics, "run_notes": run_notes}


def write_brief(state: ScoutState, llm=None) -> dict[str, Any]:
    """Generate the final structured MarketBrief from computed metrics JSON."""
    metrics = state.get("metrics") or {}
    req = state.get("request") or {}
    postings = state.get("postings") or []
    questions = state.get("clarifying_questions") or []
    answers = state.get("user_answers") or []
    assumptions = list(state.get("assumptions") or [])
    run_notes = list(state.get("run_notes") or [])

    effective_role = (
        req.get("clarified_role")
        or ((state.get("search_plan") or {}).get("title_variants") or [None])[0]
        or req.get("role", "the target role")
    )
    effective_loc = (
        req.get("clarified_location")
        or (state.get("search_plan") or {}).get("location")
        or req.get("location", "the target location")
    )
    market_count = metrics.get("total_market_count", len(postings))
    sample_size = metrics.get("posting_count", len(postings))
    salary_info = metrics.get("salary") or {}

    prompt = (
        f"Write a concise, evidence-backed Talent Market Brief about the target role '{effective_role}' "
        f"in '{effective_loc}' (the audience reading this brief is a Customer Success Manager, NOT the job role).\n"
        "STRICT RULES:\n"
        f"1. Suggested Title and Summary MUST use '{effective_role}' in '{effective_loc}' (not a vague unclarified title).\n"
        f"2. Summary and volume insight MUST state '{market_count:,} open postings on Adzuna; analysed a sample of {sample_size}'.\n"
        "3. Every number you cite MUST come directly from the computed metrics JSON below. Format all numbers with thousands separators.\n"
        "4. Each insight's n_postings MUST equal the number of postings supporting THAT specific claim "
        f"(e.g. volume insight n_postings={sample_size}, salary insight n_postings={salary_info.get('disclosed_count', 0)}, "
        "skill insight n_postings=that specific skill's count from metrics['top_skills']).\n"
        "5. Use the exact hiring_outlook from metrics['hiring_outlook'].\n"
        "6. If metrics['salary']['converted'] is True, state explicitly that salaries were converted using approximate FX rates.\n"
        "7. Summary must be 2-3 sentences.\n\n"
        f"Request: {json.dumps(req)}\n"
        f"Computed Metrics JSON:\n{json.dumps(metrics, indent=2)}\n"
        f"Assumptions & Run Notes:\n{json.dumps(assumptions + run_notes, indent=2)}"
    )

    brief_obj: MarketBrief = _structured_llm(MarketBrief, llm=llm).invoke(prompt)

    # Enforce deterministic fields in Python so LLM cannot drift on numbers/tags/title.
    for ins in brief_obj.insights:
        ins.confidence = compute_confidence(ins.n_postings)
    if salary_info.get("band_text"):
        brief_obj.recommendations.salary_band = salary_info["band_text"]
    top_skill_displays = [s["display"] for s in (metrics.get("top_skills") or []) if "display" in s]
    brief_obj.recommendations.top_skills = (
        top_skill_displays or ["Insufficient recurring skills (<3 postings each)"]
    )
    if answers:
        brief_obj.recommendations.suggested_title = effective_role
    if metrics.get("hiring_outlook"):
        brief_obj.hiring_outlook = HiringOutlook(**metrics["hiring_outlook"])

    # Guarantee audit fields are populated deterministically from state.
    combined_assumptions = list(dict.fromkeys(assumptions + run_notes))
    brief_obj.run_notes = RunNotes(
        questions_asked=questions,
        answers_given=answers,
        postings_analysed=len(postings),
        assumptions=combined_assumptions,
    )

    return {"brief": brief_obj.model_dump()}


def render_brief_markdown(brief: dict[str, Any]) -> str:
    """Render a MarketBrief dict as clean, readable Markdown."""
    lines = ["# Talent Market Brief", "", "## Summary", brief.get("summary", ""), ""]

    outlook = brief.get("hiring_outlook") or {}
    lines.extend(
        [
            "## Hiring Outlook",
            f"**{outlook.get('label', 'Unknown')}** — {outlook.get('reason', '')}",
            "",
            "## Key Insights",
        ]
    )
    for ins in brief.get("insights") or []:
        lines.append(
            f"- **[{ins.get('confidence', 'Low')} | n={ins.get('n_postings', 0)}]** {ins.get('text', '')}"
        )

    rec = brief.get("recommendations") or {}
    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Title:** {rec.get('suggested_title', '')}",
            f"- **Salary Band:** {rec.get('salary_band', 'Not disclosed')}",
            f"- **Top Skills to Lead With:** {', '.join(rec.get('top_skills') or [])}",
            "",
            "## Run Notes",
        ]
    )
    rn = brief.get("run_notes") or {}
    lines.append(f"- **Postings Analysed:** {rn.get('postings_analysed', 0)}")
    if rn.get("questions_asked"):
        lines.append("- **Clarifying Questions:**")
        for q in rn["questions_asked"]:
            lines.append(f"  - {q}")
    if rn.get("answers_given"):
        lines.append(f"- **User Answers:** {'; '.join(rn['answers_given'])}")
    if rn.get("assumptions"):
        lines.append("- **Assumptions & Limitations:**")
        for a in rn["assumptions"]:
            lines.append(f"  - {a}")

    return "\n".join(lines) + "\n"
