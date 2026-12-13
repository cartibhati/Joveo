"""FastAPI web server for Talent Market Scout with SSE streaming and HITL resume."""

import json
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scout.config import MAX_BATCH_CONCURRENCY
from scout.graph import build_graph
from scout.nodes import render_brief_markdown

app = FastAPI(title="Talent Market Scout")
GRAPH = build_graph()
STATIC_DIR = Path(__file__).resolve().parent / "static"


class RunRequest(BaseModel):
    role: str
    location: str
    seniority: str = ""
    remote: str = ""
    currency: str = ""


class ResumeRequest(BaseModel):
    thread_id: str
    resume_value: Any


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _stream_graph(input_obj: Any, thread_id: str):
    """Stream LangGraph node updates as SSE events, ending with interrupt or complete."""
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_BATCH_CONCURRENCY,
    }
    try:
        for update in GRAPH.stream(input_obj, config=config, stream_mode="updates"):
            for node_name in update.keys():
                if node_name == "__interrupt__":
                    continue
                yield _sse_event("node", {"node": node_name, "thread_id": thread_id})

        snapshot = GRAPH.get_state(config)
        if snapshot.tasks and any(t.interrupts for t in snapshot.tasks):
            interrupt_val = next(
                t.interrupts[0].value for t in snapshot.tasks if t.interrupts
            )
            yield _sse_event("interrupt", {"thread_id": thread_id, "payload": interrupt_val})
        else:
            vals = snapshot.values
            brief = vals.get("brief") or {}
            yield _sse_event(
                "complete",
                {
                    "thread_id": thread_id,
                    "brief": brief,
                    "markdown": render_brief_markdown(brief),
                    "metrics": vals.get("metrics") or {},
                    "postings": (vals.get("postings") or [])[:50],
                },
            )
    except Exception as exc:
        yield _sse_event("error", {"message": str(exc)})


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/run")
def run_agent(req: RunRequest):
    thread_id = str(uuid.uuid4())
    initial_state = {"request": req.model_dump()}
    return StreamingResponse(
        _stream_graph(initial_state, thread_id),
        media_type="text/event-stream",
    )


@app.post("/api/resume")
def resume_agent(req: ResumeRequest):
    return StreamingResponse(
        _stream_graph(Command(resume=req.resume_value), req.thread_id),
        media_type="text/event-stream",
    )
