"""Run only notebook 16; allow the authorized holdout read and forbid fitting."""
from pathlib import Path
import ast
import hashlib
import json
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "notebooks/16_Final_Holdout_Evaluation.ipynb"
OUT = ROOT / "reports/notebooks/16_final_holdout"
OUT.mkdir(parents=True, exist_ok=True)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


notebook = nbformat.read(PATH, as_version=4)
for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    code = "\n".join(line for line in cell.source.splitlines() if not line.lstrip().startswith("%"))
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"fit", "partial_fit", "fit_transform"}:
                raise RuntimeError("The final evaluation notebook must not fit an estimator or scaler.")

protected = []
for folder in ["data", "configs", "src", "reports/baselines", "reports/random_forest", "reports/layout_matching"]:
    protected.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
protected.extend(p for p in (ROOT / "notebooks").glob("*.ipynb") if p != PATH)
for folder in (ROOT / "reports/notebooks").iterdir():
    if folder.is_dir() and folder.name[:2].isdigit() and int(folder.name[:2]) <= 15:
        protected.extend(p for p in folder.rglob("*") if p.is_file())
protected.extend(ROOT / name for name in ["requirements.txt", "requirements-lock.txt"])
before = {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in sorted(set(protected))}
save_before = OUT / "protected_input_hashes.json"
if save_before.exists():
    assert json.loads(save_before.read_text(encoding="utf-8")) == before, "Preserved inputs changed since the first test."
save_before.write_text(json.dumps(before, indent=2) + "\n", encoding="utf-8")

kernel_root = ROOT / "reports/notebooks/_runtime/kernels"
spec_dir = kernel_root / "project2-holdout-evaluation"
spec_dir.mkdir(parents=True, exist_ok=True)
spec = {"argv": [str(ROOT / ".venv/Scripts/python.exe"), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Project2 holdout evaluation", "language": "python"}
(spec_dir / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")

GUARD = '''import sys as _review_sys

def _offline_evaluation(event, arguments):
    if event == "socket.connect" and len(arguments) > 1:
        address = arguments[1]
        if isinstance(address, tuple) and str(address[0]) not in {"127.0.0.1", "::1", "localhost"}:
            raise RuntimeError("External connections are blocked during final evaluation")
    if event == "socket.getaddrinfo" and arguments:
        if str(arguments[0]) not in {"127.0.0.1", "::1", "localhost"}:
            raise RuntimeError("External name lookup is blocked during final evaluation")
_review_sys.addaudithook(_offline_evaluation)

from sklearn.dummy import DummyRegressor as _Dummy
from sklearn.linear_model import LinearRegression as _Linear
from sklearn.ensemble import RandomForestRegressor as _Forest
from sklearn.neural_network import MLPRegressor as _Network
from sklearn.preprocessing import StandardScaler as _Scaler
from sklearn.pipeline import Pipeline as _Pipeline

def _forbid_training(*args, **kwargs):
    raise RuntimeError("Fitting is forbidden during frozen-model holdout evaluation")

for _estimator in [_Dummy, _Linear, _Forest, _Network, _Scaler, _Pipeline]:
    for _method in ["fit", "partial_fit", "fit_transform"]:
        if hasattr(_estimator, _method):
            setattr(_estimator, _method, _forbid_training)
'''

first_code = next(cell for cell in notebook.cells if cell.cell_type == "code")
original_source = first_code.source
first_code.source = GUARD + "\n" + original_source
manager = KernelManager(kernel_name="project2-holdout-evaluation",
                        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
client = NotebookClient(notebook, km=manager, timeout=300, allow_errors=False,
                        resources={"metadata": {"path": str(ROOT / "notebooks")}})
started = time.time()
print("START", PATH.name, flush=True)
try:
    client.execute(cleanup_kc=True)
finally:
    first_code.source = original_source
    nbformat.write(notebook, PATH)
nbformat.validate(notebook)
assert not [o for c in notebook.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
after = {name: fingerprint(ROOT / name) for name in before}
assert before == after, "A preserved input or fitted model changed."
report = {"notebook": PATH.name, "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
          "seconds": round(time.time() - started, 2), "errors": 0,
          "holdout_read_authorized": True, "holdout_evaluated": True,
          "fit_methods_blocked": True, "new_model_fits": 0,
          "external_python_network_blocked": True, "protected_files_unchanged": len(before),
          "protected_inputs_include_holdout_and_seven_models": True}
(OUT / "execution_verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print("PASS", json.dumps(report), flush=True)
