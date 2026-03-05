from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt import warmup  # noqa: E402


def _init_session_state() -> None:
    if "runs_root" not in st.session_state:
        st.session_state["runs_root"] = "runs"
    if "use_custom_runs_root" not in st.session_state:
        st.session_state["use_custom_runs_root"] = False
    if "selected_run_id" not in st.session_state:
        st.session_state["selected_run_id"] = None
    if "active_run_id" not in st.session_state:
        st.session_state["active_run_id"] = None
    if "current_config" not in st.session_state:
        st.session_state["current_config"] = None


_init_session_state()

st.set_page_config(page_title="Refocus Optimizer", layout="wide")
st.title("Refocus Optimizer")
st.write("Chapter 2: Browse runs and visualize results.")

st.sidebar.header("Settings")
use_custom = st.sidebar.checkbox("custom runs_root", key="use_custom_runs_root")
if use_custom:
    st.sidebar.text_input("runs_root", key="runs_root")
else:
    if st.session_state.get("runs_root") != "runs":
        st.session_state["runs_root"] = "runs"
    st.sidebar.text_input("runs_root", key="runs_root", disabled=True)

if st.sidebar.button("Numba warmup"):
    with st.spinner("Warming up Numba..."):
        warmup()
    st.sidebar.success("Warmup complete.")
