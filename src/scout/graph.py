"""LangGraph StateGraph wiring for Talent Market Scout."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from scout.nodes import (
    aggregate,
    analyse_batch,
    approve_plan,
    assess_clarity,
    broaden_search,
    clarify,
    dedupe_filter,
    fetch_postings,
    intake,
    plan_search,
    route_after_clarity,
    route_after_dedupe,
    route_tool_calls,
    write_brief,
)
from scout.state import ScoutState
from scout.tools import search_adzuna_jobs


def build_graph(checkpointer=None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake)
    builder.add_node("assess_clarity", assess_clarity)
    builder.add_node("clarify", clarify)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("tools", ToolNode([search_adzuna_jobs]))
    builder.add_node("dedupe_filter", dedupe_filter)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("aggregate", aggregate)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")

    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "assess_clarity")

    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")

    builder.add_conditional_edges(
        "fetch_postings",
        route_tool_calls,
        {"tools": "tools", "dedupe_filter": "dedupe_filter"},
    )
    builder.add_edge("tools", "fetch_postings")

    builder.add_conditional_edges(
        "dedupe_filter",
        route_after_dedupe,
        {"broaden_search": "broaden_search", "analyse_batch": "analyse_batch"},
    )
    builder.add_edge("broaden_search", "fetch_postings")

    builder.add_edge("analyse_batch", "aggregate")
    builder.add_edge("aggregate", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
