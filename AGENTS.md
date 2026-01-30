This repository is intended to be implemented largely by Codex in VSCode.
Follow the rules below strictly.

Core principles

Separate core and UI

src/refocus_opt/ MUST NOT import Streamlit or any GUI frameworks.

Streamlit should call CLI scripts (scripts/) or core APIs only.

Stable run storage

Save results under runs/<run_id>/ with fixed filenames:
config.json, summary.json, history.npz, final.npz, meta.json.

Do not change file formats without updating docs/tests.

Numba safety

Numba kernels must stay in src/refocus_opt/numba_kernels.py.

Avoid Python objects in @njit functions.

Prefer explicit scalar math for cross products.

Reproducibility

Store git commit hash, python/numba/scipy versions in meta.json.

Save the full input config into config.json.

History recording

Record optimization history (x_k, J_k, metrics) via SciPy callback.

Allow downsampling configurable in Config.

What NOT to do

Do NOT run long optimization loops directly inside Streamlit callbacks.

Do NOT store huge per-iteration magnetization tensors by default.

Store x_k and scalar metrics, recompute trajectories on demand.