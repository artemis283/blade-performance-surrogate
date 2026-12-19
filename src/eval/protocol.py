"""Evaluation protocol: which samples train / tune / score each run.

- tuning      : fit on `train` (700), score on `val` (150)
- main        : fit on `train` + `val` (850), score on `heldout` (150)
- learning    : fit on each nested_training_sets_within_train subset, score on `heldout`

The 200 PLAID test samples (hidden outputs) are never loaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import evaluate


class Rotor37Data:
    def __init__(self, processed_dir: str | Path = "data/processed"):
        processed_dir = Path(processed_dir)
        z = np.load(processed_dir / "rotor37_train.npz")
        self.splits = json.loads((processed_dir / "splits.json").read_text())
        ids = z["sample_ids"]
        self.row = {int(s): i for i, s in enumerate(ids)}
        fn = list(z["field_names"])
        self.scalar_names = tuple(z["output_scalar_names"])
        self.points = z["points"]
        self.inputs = z["input_scalars"]
        self.scalars = z["output_scalars"]
        self.fields = {name: z["fields"][:, :, fn.index(name)] for name in ("Density", "Pressure", "Temperature")}

    def subset(self, ids) -> dict:
        rows = np.array([self.row[int(i)] for i in ids])
        return {
            "ids": np.asarray(ids),
            "points": self.points[rows],
            "inputs": self.inputs[rows],
            "scalars": self.scalars[rows],
            **{k: v[rows] for k, v in self.fields.items()},
        }

    def ids(self, name: str) -> list:
        if name == "train+val":
            return sorted(self.splits["train"] + self.splits["val"])
        if name in ("train", "val", "heldout"):
            return self.splits[name]
        return self.splits["nested_training_sets_within_train"][name]


def score(pred: dict, ref: dict) -> dict:
    return evaluate(
        ref["scalars"], pred["scalars"],
        {k: ref[k] for k in ("Density", "Pressure", "Temperature")},
        {k: pred[k] for k in ("Pressure", "Temperature")},
    )
