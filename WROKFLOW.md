This file exists because the initial plan referenced WROKFLOW.md.
Please read WORKFLOW.md (correct spelling) for the actual workflow.

=== .gitignore ===
.venv/
pycache/
*.pyc

runs/
*.npz
*.npy
*.mp4
*.gif
*.png

.streamlit/
.DS_Store

=== pyproject.toml ===
[build-system]
requires = ["setuptools>=67", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "refocus-opt"
version = "0.0.1"
description = "B0/B1 robust refocusing RF pulse optimization (Bloch + adjoint + Numba)"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
"numpy",
"scipy",
"numba",
"matplotlib",
"streamlit",
]

[project.optional-dependencies]
dev = ["pytest", "ruff"]

[tool.setuptools.packages.find]
where = ["src"]

=== src/refocus_opt/init.py ===
all = []

=== apps/streamlit_app/app.py ===
import streamlit as st

st.set_page_config(page_title="Refocus Pulse Optimizer", layout="wide")
st.title("Refocus Pulse Optimizer")
st.write("Chapter 0 scaffold. Chapter 1 will implement core APIs and CLI runner.")
st.info("Runs will be stored under ./runs/<run_id> (gitignored).")

=== scripts/run_opt.py ===
def main():
print("Not implemented yet (Chapter 1).")

if name == "main":
main()

【最後に】
作成後、tree 相当のディレクトリ一覧を表示して、作ったものを確認できるようにしてください。