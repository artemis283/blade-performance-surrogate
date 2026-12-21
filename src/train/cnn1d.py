"""Training utilities for the 1D-CNN models: device choice, checkpoint/resume,
GPU energy metering, CNN-Base and CLIP training loops, SVR stage-2.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

from src.data.aerofoil import ColumnZScore, coord_scaler, field_spiral, spiral
from src.models.baselines import Standardizer
from src.models.cnn1d import CLIPModel, CNNBase, build_encoder

# ----------------------------------------------------------------------------- device / energy


def select_device(preference: str = "auto") -> torch.device:
    """CUDA, then Apple MPS, then CPU (or an explicit 'cuda' / 'mps' / 'cpu')."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_info(device: torch.device) -> dict:
    info = {"device": device.type}
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_count"] = str(torch.cuda.device_count())
        info["cuda_version"] = str(torch.version.cuda)
    return info


class GPUEnergyMeter:
    """Samples `nvidia-smi` power draw in a background thread and integrates it to Wh.

    Measures the GPU(s) given by CUDA_VISIBLE_DEVICES (all GPUs if unset). GPU board
    power only (no CPU, memory or cooling). Inactive (energy_wh = None) when
    nvidia-smi is not available, e.g. on Apple Silicon.
    """

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.available = shutil.which("nvidia-smi") is not None
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        self.gpu_ids = vis if vis and vis != "-1" else None
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = None

    def _read_watts(self) -> float | None:
        cmd = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
        if self.gpu_ids:
            cmd += ["-i", self.gpu_ids]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=5)
            return float(sum(float(v) for v in out.split() if v.replace(".", "", 1).isdigit()))
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            w = self._read_watts()
            if w is not None:
                self.samples.append((time.time(), w))
            self._stop.wait(self.interval_s)

    def __enter__(self):
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=10)

    @property
    def energy_wh(self) -> float | None:
        if len(self.samples) < 2:
            return None
        t = np.array([s[0] for s in self.samples])
        w = np.array([s[1] for s in self.samples])
        return float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(t)) / 3600.0)

    @property
    def mean_power_w(self) -> float | None:
        return float(np.mean([s[1] for s in self.samples])) if self.samples else None


# ----------------------------------------------------------------------------- data preparation


class Prepared:
    """Scalers fitted on the training subset; tensors for any subset."""

    def __init__(self, cfg: dict, ogrid: np.ndarray, train: dict):
        d = cfg["data"]
        self.rings = tuple(d.get("rings", (27, 101)))
        self.resample = d.get("resample")
        self.ogrid = ogrid
        self.coord = coord_scaler(d.get("coord_scaling", "global_std")).fit(self._geom_raw(train))
        self.extra = Standardizer().fit(np.asarray(train["inputs"], np.float64))
        self.y = Standardizer().fit(np.asarray(train["scalars"], np.float64))
        self.phys = ColumnZScore().fit(self._phys_raw(train))

    def _geom_raw(self, data):
        return spiral(np.asarray(data["points"], np.float64), self.ogrid, self.rings, self.resample)

    def _phys_raw(self, data):
        return field_spiral(np.asarray(data["Pressure"], np.float64), self.ogrid, self.rings, self.resample)

    def geom(self, data) -> torch.Tensor:
        return torch.tensor(self.coord.transform(self._geom_raw(data)), dtype=torch.float32)

    def extras(self, data) -> torch.Tensor:
        return torch.tensor(self.extra.transform(np.asarray(data["inputs"], np.float64)), dtype=torch.float32)

    def targets(self, data) -> torch.Tensor:
        return torch.tensor(self.y.transform(np.asarray(data["scalars"], np.float64)), dtype=torch.float32)

    def physics(self, data) -> torch.Tensor:
        return torch.tensor(self.phys.transform(self._phys_raw(data)), dtype=torch.float32)

    @property
    def seq_len(self):
        r = self.rings[1] - self.rings[0]
        a = self.ogrid.shape[1]
        return int(np.prod(self.resample)) if self.resample else r * a


# ----------------------------------------------------------------------------- checkpointing


class Checkpointer:
    """Saves model/optimiser/RNG/history every `every` epochs to <dir>/last.pt; resumes from it."""

    def __init__(self, directory: Path, every: int = 5):
        self.dir = Path(directory)
        self.every = every
        self.path = self.dir / "last.pt"

    def load(self, model, opt):
        if not self.path.exists():
            return None
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        return ck

    def save(self, epoch, model, opt, state: dict, force=False):
        if not force and epoch % self.every:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                    "torch_rng": torch.get_rng_state(), **state}, tmp)
        tmp.replace(self.path)  # atomic: an interrupted save never corrupts the checkpoint


def _batches(n, batch_size, rng, drop_last=False):
    perm = rng.permutation(n)
    stop = n - (n % batch_size) if drop_last and n >= batch_size else n
    for i in range(0, stop, batch_size):
        yield perm[i : i + batch_size]


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ----------------------------------------------------------------------------- CNN-Base


def train_cnn_base(cfg, prep: Prepared, train: dict, val: dict | None, seed: int, device, ckpt_dir: Path,
                   fixed_epochs: int | None = None, log=print) -> dict:
    """End-to-end MSE training. With `val`, tracks val loss and keeps the best epoch's weights
    (early stopping with patience); otherwise trains exactly `fixed_epochs`."""
    t = cfg["train"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CNNBase(build_encoder(cfg["encoder"]), n_extra=2, n_out=3,
                    head_hidden=tuple(cfg.get("head", {}).get("hidden", (256, 256))),
                    dropout=cfg.get("head", {}).get("dropout", 0.0)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    G, E, Y = prep.geom(train), prep.extras(train), prep.targets(train)
    if val is not None:
        Gv, Ev, Yv = prep.geom(val).to(device), prep.extras(val).to(device), prep.targets(val).to(device)
    n_epochs = fixed_epochs or int(t["epochs"])
    patience = int(t.get("early_stopping_patience", 0)) if val is not None else 0
    ck = Checkpointer(ckpt_dir, int(t.get("checkpoint_every", 5)))
    state = {"history": [], "best": np.inf, "best_epoch": 0, "best_state": None, "wait": 0, "rng": rng.bit_generator.state}
    start = 1
    loaded = ck.load(model, opt)
    if loaded:
        state = {k: loaded[k] for k in state}
        rng.bit_generator.state = loaded["rng"]
        start = loaded["epoch"] + 1
        log(f"  resumed from epoch {loaded['epoch']}")
    bs = int(t["batch_size"])
    for epoch in range(start, n_epochs + 1):
        model.train()
        tot = 0.0
        for idx in _batches(len(G), bs, rng, drop_last=len(G) > bs):
            idx = torch.as_tensor(idx)
            g, e, y = G[idx].to(device), E[idx].to(device), Y[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(g, e) - y) ** 2)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        rec = {"epoch": epoch, "train_mse": tot / len(G)}
        if val is not None:
            model.eval()
            with torch.no_grad():
                vl = torch.mean((model(Gv, Ev) - Yv) ** 2).item()
            rec["val_mse"] = vl
            if vl < state["best"]:
                state.update(best=vl, best_epoch=epoch, best_state=_cpu_state(model), wait=0)
            else:
                state["wait"] += 1
        state["history"].append(rec)
        state["rng"] = rng.bit_generator.state
        stop = patience and state["wait"] >= patience
        ck.save(epoch, model, opt, state, force=stop or epoch == n_epochs)
        if epoch == 1 or epoch % 10 == 0 or stop or epoch == n_epochs:
            log(f"  epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"))
        if stop:
            break
    if val is not None and state["best_state"] is not None:
        model.load_state_dict(state["best_state"])
    return {"model": model, "history": state["history"], "best_epoch": state["best_epoch"] if val is not None else n_epochs}


@torch.no_grad()
def predict_cnn_base(model, prep: Prepared, data: dict, device, batch_size=128) -> np.ndarray:
    model.eval()
    G, E = prep.geom(data), prep.extras(data)
    out = [model(G[i : i + batch_size].to(device), E[i : i + batch_size].to(device)).cpu() for i in range(0, len(G), batch_size)]
    return prep.y.inverse(torch.cat(out).numpy().astype(np.float64))


# ----------------------------------------------------------------------------- CLIP + SVR


def train_clip(cfg, prep: Prepared, train: dict, seed: int, device, ckpt_dir: Path, val: dict | None = None, log=print) -> dict:
    """Stage 1: contrastive alignment of geometry and pressure embeddings (no labels used)."""
    t = cfg["train"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CLIPModel(build_encoder(cfg["encoder"]), physics_dim=prep.seq_len,
                      init_temperature=float(cfg.get("clip", {}).get("init_temperature", 0.07))).to(device)
    # as in CLIP, the learnable temperature is not weight-decayed
    decay = [p for n, p in model.named_parameters() if n != "logit_scale"]
    opt = torch.optim.AdamW([{"params": decay}, {"params": [model.logit_scale], "weight_decay": 0.0}],
                            lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    G, P = prep.geom(train), prep.physics(train)
    if val is not None:
        Gv, Pv = prep.geom(val).to(device), prep.physics(val).to(device)
    n_epochs = int(t["epochs"])
    ck = Checkpointer(ckpt_dir, int(t.get("checkpoint_every", 5)))
    state = {"history": [], "rng": rng.bit_generator.state}
    start = 1
    loaded = ck.load(model, opt)
    if loaded:
        state = {k: loaded[k] for k in state}
        rng.bit_generator.state = loaded["rng"]
        start = loaded["epoch"] + 1
        log(f"  resumed from epoch {loaded['epoch']}")
    bs = int(t["batch_size"])
    for epoch in range(start, n_epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for idx in _batches(len(G), bs, rng, drop_last=len(G) > bs):  # contrastive batches need >1 sample
            idx = torch.as_tensor(idx)
            opt.zero_grad(set_to_none=True)
            loss = model.loss(G[idx].to(device), P[idx].to(device))
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        rec = {"epoch": epoch, "train_clip_loss": tot / max(nb, 1),
               "temperature": float(1.0 / model.logit_scale.clamp(max=np.log(100.0)).exp().item())}
        if val is not None:
            model.eval()
            with torch.no_grad():
                g, p = model(Gv, Pv)
                sim = g @ p.t()
                rec["val_top1_match"] = float((sim.argmax(1) == torch.arange(len(g), device=g.device)).float().mean())
        state["history"].append(rec)
        state["rng"] = rng.bit_generator.state
        ck.save(epoch, model, opt, state, force=epoch == n_epochs)
        if epoch == 1 or epoch % 10 == 0 or epoch == n_epochs:
            log(f"  epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"))
    return {"model": model, "history": state["history"]}


@torch.no_grad()
def embed(encoder, prep: Prepared, data: dict, device, normalize=False, batch_size=128) -> np.ndarray:
    encoder.eval()
    G = prep.geom(data)
    out = []
    for i in range(0, len(G), batch_size):
        z = encoder(G[i : i + batch_size].to(device))
        out.append(torch.nn.functional.normalize(z, dim=-1).cpu() if normalize else z.cpu())
    return torch.cat(out).numpy().astype(np.float64)


class SVRHead:
    """Stage 2: one SVR (2nd-order polynomial kernel) per scalar on standardised [embedding, Omega, P].

    Targets are standardised too, so C and epsilon act like MATLAB fitrsvm's defaults
    (BoxConstraint = IQR/1.349 ~ std, Epsilon = IQR/13.49 ~ 0.1 std) used in the paper.
    """

    def __init__(self, C=1.0, epsilon=0.1, degree=2, gamma="scale", coef0=1.0):
        self.kw = dict(kernel="poly", degree=degree, gamma=gamma, coef0=coef0)
        self.C, self.epsilon = C, epsilon

    def fit(self, Z, inputs, y):
        from sklearn.svm import SVR

        X = np.hstack([Z, inputs])
        self.xs, self.ys = Standardizer().fit(X), Standardizer().fit(y)
        Xs, ys = self.xs.transform(X), self.ys.transform(y)
        C = self.C if isinstance(self.C, (list, tuple)) else [self.C] * y.shape[1]
        eps = self.epsilon if isinstance(self.epsilon, (list, tuple)) else [self.epsilon] * y.shape[1]
        self.models = [SVR(C=C[j], epsilon=eps[j], **self.kw).fit(Xs, ys[:, j]) for j in range(y.shape[1])]
        return self

    def predict(self, Z, inputs):
        Xs = self.xs.transform(np.hstack([Z, inputs]))
        return self.ys.inverse(np.column_stack([m.predict(Xs) for m in self.models]))
