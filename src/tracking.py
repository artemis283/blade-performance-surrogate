"""Shared MLflow logging so every model run records the same information.

Local store under <repo>/mlruns (gitignored): run metadata in an SQLite file
(mlruns/mlflow.db; MLflow >= 3 puts the plain-file store in maintenance mode and
refuses it by default) and artifacts in mlruns/artifacts. View with:
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
Set MLFLOW_TRACKING_URI to log elsewhere.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MLRUNS = REPO_ROOT / "mlruns"
DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{MLRUNS / 'mlflow.db'}")


def git_info() -> dict:
    def _git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": str(bool(_git("status", "--porcelain", "--untracked-files=no"))),
    }


def hardware_info() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    info = {
        "hw_cpu": cpu,
        "hw_n_cpus": str(os.cpu_count()),
        "hw_platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["hw_device"] = "cuda"
            info["hw_gpu"] = torch.cuda.get_device_name(0)
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            info["hw_device"] = "mps"
        else:
            info["hw_device"] = "cpu"
    except ImportError:
        info["hw_device"] = "cpu"
    return info


def log_run(
    *,
    experiment: str,
    model_name: str,
    params: dict,
    metrics: dict,
    train_size: int,
    split: str,
    train_time_s: float,
    run_name: str | None = None,
    tags: dict | None = None,
    artifacts: dict | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
) -> str:
    """Log one training/evaluation run. Returns the MLflow run id.

    split: a short description of train -> eval sets, e.g. "train+val->heldout".
    artifacts: {filename: json-serialisable object} written as JSON artifacts.
    """
    import mlflow

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(MLRUNS / "artifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name or f"{model_name}-{split}-n{train_size}") as run:
        mlflow.set_tags({"model": model_name, "split": split, **git_info(), **hardware_info(), **(tags or {})})
        mlflow.log_params({"model": model_name, "train_size": train_size, "split": split, **params})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None and v == v})
        mlflow.log_metric("train_time_s", float(train_time_s))
        for fname, obj in (artifacts or {}).items():
            mlflow.log_text(json.dumps(obj, indent=1, default=float), fname)
        return run.info.run_id
