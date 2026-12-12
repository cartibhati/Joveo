"""CLI runner for Talent Market Scout with human-in-the-loop interrupt/resume."""

import argparse
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

# Allow running directly from repo root (`python app.py ...`)
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scout.graph import build_graph
from scout.nodes import render_brief_markdown


def run_cli(
    role: str,
    location: str,
    seniority: str = "",
    remote: str = "",
    currency: str = "",
    out_dir: str = "outputs",
) -> dict:
    """Run the Talent Market Scout graph interactively and write brief.json + brief.md."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "request": {
            "role": role,
            "location": location,
            "seniority": seniority,
            "remote": remote,
            "currency": currency,
        }
    }

    print(f"[thread_id={thread_id}] Starting Talent Market Scout for: {role} in {location}")
    result = graph.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        questions = payload.get("questions") or []
        print("\nClarifying questions from the agent:")
        for idx, q in enumerate(questions, start=1):
            print(f"  {idx}. {q}")
        answer = input("\nYour answer: ").strip()
        result = graph.invoke(Command(resume=answer), config=config)

    brief = result.get("brief") or {}
    md_text = render_brief_markdown(brief)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "brief.json").write_text(json.dumps(brief, indent=2), encoding="utf-8")
    (out_path / "brief.md").write_text(md_text, encoding="utf-8")

    print("\n--- Run Complete ---")
    print(f"Raw postings: {len(result.get('raw_postings', []))} | Deduped: {len(result.get('postings', []))}")
    print(f"Saved: {out_path / 'brief.json'} and {out_path / 'brief.md'}\n")
    print(md_text)
    return result


def main():
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", required=True, help="Target job role (e.g. 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore')")
    parser.add_argument("--seniority", default="", help="Optional seniority")
    parser.add_argument("--remote", default="", help="Optional remote/on-site preference")
    parser.add_argument("--currency", default="", help="Optional target currency (e.g. USD, INR)")
    parser.add_argument("--out-dir", default="outputs", help="Directory to write brief.json and brief.md")
    args = parser.parse_args()
    run_cli(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        remote=args.remote,
        currency=args.currency,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
