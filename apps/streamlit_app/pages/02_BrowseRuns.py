from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt import list_runs  # noqa: E402


def _init_session_state() -> None:
    if "runs_root" not in st.session_state:
        st.session_state["runs_root"] = "runs"
    if "selected_run_id" not in st.session_state:
        st.session_state["selected_run_id"] = None


_init_session_state()

st.title("Browse Runs")

runs_root = st.session_state["runs_root"]
try:
    records = list_runs(runs_root)
except Exception as exc:
    st.error(f"Failed to list runs: {exc}")
    records = []

col_left, col_right = st.columns([1, 1])
with col_left:
    if st.button("Refresh"):
        st.rerun()

run_ids = [record.run_id for record in records]
if run_ids:
    current = st.session_state.get("selected_run_id")
    index = run_ids.index(current) if current in run_ids else 0
    selected = st.selectbox("Select run_id", run_ids, index=index)
    st.session_state["selected_run_id"] = selected
else:
    st.info("No runs found.")

rows = [
    {
        "run_id": record.run_id,
        "created_at": record.created_at,
        "success": record.success,
        "j_final": record.j_final,
        "n_iter": record.n_iter,
        "nt_pulse": record.nt_pulse,
        "offsets_n": record.offsets_n,
        "b1_n": record.b1_n,
    }
    for record in records
]

if rows:
    st.dataframe(rows, use_container_width=True)
