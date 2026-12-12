"""Minimal Streamlit UI for Talent Market Scout (handles both interrupt/resume pauses)."""

import json
import sys
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scout.config import MAX_BATCH_CONCURRENCY
from scout.graph import build_graph
from scout.nodes import render_brief_markdown

st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.result = None

config = {
    "configurable": {"thread_id": st.session_state.thread_id},
    "max_concurrency": MAX_BATCH_CONCURRENCY,
}

with st.form("request_form"):
    c1, c2 = st.columns(2)
    role = c1.text_input("Role *", placeholder="Data Analyst")
    location = c2.text_input("Location *", placeholder="Bangalore")
    c3, c4, c5 = st.columns(3)
    seniority = c3.text_input("Seniority", placeholder="optional")
    remote = c4.text_input("Remote / On-site", placeholder="optional")
    currency = c5.text_input("Currency", placeholder="local default")
    submitted = st.form_submit_button("Run Scout")

if submitted and role and location:
    st.session_state.thread_id = str(uuid.uuid4())
    config["configurable"]["thread_id"] = st.session_state.thread_id
    st.session_state.result = st.session_state.graph.invoke(
        {"request": {"role": role, "location": location, "seniority": seniority, "remote": remote, "currency": currency}},
        config=config,
    )

res = st.session_state.result
if res and "__interrupt__" in res:
    payload = res["__interrupt__"][0].value
    if "questions" in payload:
        st.subheader("Clarifying Questions")
        for idx, q in enumerate(payload["questions"], start=1):
            st.write(f"{idx}. {q}")
        ans = st.text_input("Your answer", key="clarify_ans")
        if st.button("Submit Answer") and ans.strip():
            st.session_state.result = st.session_state.graph.invoke(Command(resume=ans.strip()), config=config)
            st.rerun()
    elif "plan" in payload:
        st.subheader("Approve or Edit Search Plan")
        plan_str = st.text_area("Search Plan (JSON)", value=json.dumps(payload["plan"], indent=2), height=180)
        if st.button("Approve & Fetch Postings"):
            st.session_state.result = st.session_state.graph.invoke(Command(resume=plan_str), config=config)
            st.rerun()
elif res and res.get("brief"):
    md = render_brief_markdown(res["brief"])
    st.markdown(md)
    st.download_button("Download brief.json", json.dumps(res["brief"], indent=2), file_name="brief.json")

