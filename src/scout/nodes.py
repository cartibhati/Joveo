"""LangGraph node implementations for Talent Market Scout."""

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from scout.config import (
    GEMINI_FALLBACK_MODEL,
    MAX_CLARIFY_ROUNDS,
    MAX_TOOL_CALL_ROUNDS,
    get_llm,
)
from scout.schemas import ClarityAssessment, SearchPlan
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
        "clarifying_questions": result.questions[:3] if not result.is_clear else state.get("clarifying_questions", []),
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

    system_msg = SystemMessage(
        content=(
            "You are a job market researcher. Use the `search_adzuna_jobs` tool to fetch real job postings "
            "according to the search plan. You may call the tool for 1-3 title variants or pages until you "
            "have gathered enough postings (around target_postings) or exhausted useful queries. "
            "When you are done calling tools, reply with a brief summary."
        )
    )
    human_msg = HumanMessage(
        content=f"Execute this search plan using `search_adzuna_jobs`:\n{json.dumps(plan_dict)}"
    )

    return {
        "request": req,
        "search_plan": plan_dict,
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
    """Extract postings from ToolMessages, log any API errors, and deduplicate."""
    raw: list[dict[str, Any]] = []
    run_notes = list(state.get("run_notes") or [])
    errors = list(state.get("errors") or [])

    for msg in state.get("messages") or []:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("ok") is False and payload.get("error"):
            err = str(payload["error"])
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

    return {
        "raw_postings": raw,
        "postings": deduped,
        "run_notes": run_notes,
        "errors": errors,
    }


# --- Phase 1 Stubs (replaced with full analysis & brief generation in Phase 2) ---


def analyse_batches(state: ScoutState) -> dict[str, Any]:
    """Phase 1 stub: pass through without LLM extraction."""
    return {"batch_results": []}


def aggregate(state: ScoutState) -> dict[str, Any]:
    """Phase 1 stub: record basic posting count."""
    return {"metrics": {"posting_count": len(state.get("postings") or [])}}


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Phase 1 stub: return a minimal placeholder brief."""
    count = len(state.get("postings") or [])
    return {
        "brief": {
            "summary": f"Phase 1 skeleton: gathered {count} deduplicated postings.",
            "run_notes": {
                "questions_asked": state.get("clarifying_questions") or [],
                "answers_given": state.get("user_answers") or [],
                "postings_analysed": count,
                "assumptions": state.get("assumptions") or [],
            },
        }
    }

