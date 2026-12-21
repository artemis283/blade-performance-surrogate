"""Rotor37 (PLAID format) loading utilities.

Core dependencies: numpy, plus plaid (``pyplaid==0.1.15``) only for reading the
raw CGNS samples. Once ``data/processed/rotor37_train.npz`` exists, downstream
code needs nothing but numpy (``np.load``) and the stdlib (``json``).

Usage (from the repo root):
    python -m src.data.rotor37 --raw data/raw --out data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np

NORMAL_NAMES = ("NormalsX", "NormalsY", "NormalsZ")
DEFAULT_SPLIT_SIZES = (700, 150, 150)  # train / val / held-out
DEFAULT_SEED = 42


# --------------------------------------------------------------------------- #
# Raw reading (the only part that needs plaid)
# --------------------------------------------------------------------------- #
def read_problem(raw_dir: str | Path) -> dict:
    """Read the problem definition: feature names and split -> sample ids."""
    from plaid.problem_definition import ProblemDefinition

    problem = ProblemDefinition()
    problem._load_from_dir_(Path(raw_dir) / "problem_definition")
    return {
        "task": problem.get_task(),
        "input_scalars": list(problem.get_input_scalars_names()),
        "output_scalars": list(problem.get_output_scalars_names()),
        "input_fields": list(problem.get_input_fields_names()),
        "output_fields": list(problem.get_output_fields_names()),
        "splits": {k: [int(i) for i in v] for k, v in problem.get_split().items()},
    }


def iter_samples(
    raw_dir: str | Path, ids: list[int], chunk_size: int = 100, verbose: bool = False
) -> Iterator[tuple[int, object]]:
    """Yield (sample_id, plaid Sample) in chunks so memory stays bounded."""
    from plaid.containers.dataset import Dataset

    for start in range(0, len(ids), chunk_size):
        chunk = list(ids[start : start + chunk_size])
        ds = Dataset()
        ds._load_from_dir_(Path(raw_dir) / "dataset", ids=chunk, verbose=verbose)
        for sid in chunk:
            yield sid, ds[sid]
        del ds


def sample_to_arrays(sample) -> dict:
    """Extract numpy arrays from one plaid Sample (vertex-located data only)."""
    elements = sample.get_elements()
    if set(elements) != {"QUAD_4"}:
        raise ValueError(f"Unexpected element types: {list(elements)}")
    return {
        "points": np.asarray(sample.get_nodes()),
        "connectivity": np.asarray(elements["QUAD_4"]),  # 0-based node indices
        "fields": {n: np.asarray(sample.get_field(n)) for n in sample.get_field_names()},
        "scalars": {str(n): float(sample.get_scalar(n)) for n in sample.get_scalar_names()},
    }


# --------------------------------------------------------------------------- #
# Stacking into arrays
# --------------------------------------------------------------------------- #
def load_arrays(
    raw_dir: str | Path,
    ids: list[int],
    input_scalars: list[str],
    output_scalars: list[str],
    output_fields: list[str],
    dtype=np.float32,
    verbose: bool = False,
) -> dict:
    """Load samples into stacked arrays. Requires a fixed mesh topology.

    Returns keys: points (n, N, 3), normals (n, N, 3), fields (n, N, F),
    input_scalars (n, 2), output_scalars (n, k), connectivity (E, 4),
    sample_ids (n,).
    """
    n = len(ids)
    out = None
    ref_conn = None
    for i, (sid, sample) in enumerate(iter_samples(raw_dir, ids, verbose=verbose)):
        a = sample_to_arrays(sample)
        if out is None:
            n_nodes = a["points"].shape[0]
            ref_conn = a["connectivity"]
            out = {
                "points": np.empty((n, n_nodes, 3), dtype),
                "normals": np.empty((n, n_nodes, 3), dtype),
                "fields": np.empty((n, n_nodes, len(output_fields)), dtype),
                "input_scalars": np.empty((n, len(input_scalars)), np.float64),
                "output_scalars": np.empty((n, len(output_scalars)), np.float64),
            }
        if a["points"].shape != out["points"].shape[1:] or not np.array_equal(
            a["connectivity"], ref_conn
        ):
            raise ValueError(f"Sample {sid}: topology differs from sample {ids[0]}")
        out["points"][i] = a["points"]
        out["normals"][i] = np.stack([a["fields"][k] for k in NORMAL_NAMES], axis=-1)
        out["fields"][i] = np.stack([a["fields"][k] for k in output_fields], axis=-1)
        out["input_scalars"][i] = [a["scalars"][k] for k in input_scalars]
        out["output_scalars"][i] = [a["scalars"][k] for k in output_scalars]
    out["connectivity"] = ref_conn.astype(np.int32)
    out["sample_ids"] = np.asarray(ids, dtype=np.int64)
    return out


def save_train_npz(raw_dir: str | Path, out_path: str | Path, verbose: bool = True) -> dict:
    """Load the 1000 training samples (split 'train_1000') and save a .npz."""
    prob = read_problem(raw_dir)
    ids = sorted(prob["splits"]["train_1000"])
    arrays = load_arrays(
        raw_dir, ids, prob["input_scalars"], prob["output_scalars"],
        prob["output_fields"], verbose=verbose,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        **arrays,
        input_scalar_names=np.array(prob["input_scalars"]),
        output_scalar_names=np.array(prob["output_scalars"]),
        field_names=np.array(prob["output_fields"]),
        normal_names=np.array(NORMAL_NAMES),
    )
    return arrays


# --------------------------------------------------------------------------- #
# Structured layout of the (fixed) surface mesh
# --------------------------------------------------------------------------- #
def structured_grid(connectivity: np.ndarray, ref_points: np.ndarray) -> dict:
    """Recover the structured (i, j) layout hidden in the unstructured quad mesh.

    The Rotor37 surface is a single structured block:
      * an O-grid of ``n_rings`` closed rings of ``n_around`` nodes each, wrapping
        around the blade. Ring 0 is the open hub boundary; the last ring lies
        on the tip face and is also the perimeter of the tip cap;
      * a tip-cap rectangle of ``cap_shape`` nodes whose perimeter is that last ring.

    Returns a dict with
      ogrid : (n_rings, n_around) int array of node indices. ``ogrid[k, j]`` is node j
              of ring k; column j follows one grid line from hub to tip, so
              ``field[ogrid]`` is a 2D (span-like x chord-like) image. Column 0 is the
              hub node with the largest axial coordinate x (trailing edge) and j first
              runs over the +z side of the blade.
      cap   : (n_a, n_b) int array for the tip-cap rectangle (perimeter == ogrid[-1]).
    Topology is identical in every sample, so compute this once (``ref_points`` is used
    only to fix the start node and direction) and reuse the index arrays everywhere.
    Depends on numpy only.
    """
    conn = np.asarray(connectivity, dtype=np.int64)
    n_nodes = int(conn.max()) + 1
    edges = np.concatenate([conn[:, [0, 1]], conn[:, [1, 2]], conn[:, [2, 3]], conn[:, [3, 0]]])
    edges.sort(axis=1)
    uedges, counts = np.unique(edges, axis=0, return_counts=True)
    nbr = [set() for _ in range(n_nodes)]
    for a, b in uedges:
        nbr[a].add(int(b))
        nbr[b].add(int(a))

    # Ordered hub boundary loop (edges used by exactly one quad).
    bnd = uedges[counts == 1]
    bnbr = {}
    for a, b in bnd:
        bnbr.setdefault(int(a), []).append(int(b))
        bnbr.setdefault(int(b), []).append(int(a))
    if any(len(v) != 2 for v in bnbr.values()):
        raise ValueError("boundary is not a single simple loop")
    start = next(iter(bnbr))
    loop, prev, cur = [start], None, start
    while True:
        nxt = [v for v in bnbr[cur] if v != prev]
        if nxt[0] == start:
            break
        prev, cur = cur, nxt[0]
        loop.append(cur)
    if len(loop) != len(bnbr):
        raise ValueError("boundary has more than one loop")
    n_around = len(loop)

    # Graph distance from the hub boundary = ring index within the O-grid.
    layer = np.full(n_nodes, -1)
    layer[loop] = 0
    front, k = list(loop), 0
    while front:
        nxt = sorted({v for u in front for v in nbr[u] if layer[v] < 0})
        layer[nxt] = k + 1
        front, k = nxt, k + 1
    sizes = np.bincount(layer)
    n_rings = int(np.argmax(sizes != n_around)) if np.any(sizes != n_around) else len(sizes)

    # Fix start (trailing edge at hub = max x) and direction (+z side first).
    loop = np.array(loop)
    loop = np.roll(loop, -int(np.argmax(ref_points[loop, 0])))
    q = max(1, n_around // 20)
    if ref_points[loop[q], 2] < ref_points[loop[-q], 2]:
        loop = np.r_[loop[:1], loop[1:][::-1]]

    ogrid = np.empty((n_rings, n_around), dtype=np.int64)
    ogrid[0] = loop
    for k in range(n_rings - 1):
        for j, u in enumerate(ogrid[k]):
            up = [v for v in nbr[u] if layer[v] == k + 1]
            if len(up) != 1:
                raise ValueError(f"ring {k} node {u}: {len(up)} upward neighbours")
            ogrid[k + 1, j] = up[0]

    # Tip cap: the last ring is the perimeter of a rectangle whose 4 corners are the
    # only interior nodes with valence 3.
    last = ogrid[-1]
    corners = [j for j, u in enumerate(last) if len(nbr[u]) == 3]
    if len(corners) != 4:
        raise ValueError(f"expected 4 cap corners, found {len(corners)}")
    sides = np.diff(corners + [corners[0] + n_around])  # edges along each side
    c0 = corners[int(np.argmax(sides))]  # start at a corner followed by a long side
    per = np.roll(last, -c0)
    long_e, short_e = int(sides.max()), int(sides.min())
    n_a, n_b = short_e + 1, long_e + 1
    cap = np.full((n_a, n_b), -1, dtype=np.int64)
    cap[0, :] = per[: n_b]
    cap[:, -1] = per[long_e : long_e + n_a]
    cap[-1, ::-1] = per[long_e + short_e : 2 * long_e + short_e + 1]
    cap[::-1, 0] = np.r_[per[2 * long_e + short_e :], per[:1]]
    for i in range(1, n_a - 1):
        for j in range(1, n_b - 1):
            cand = (nbr[cap[i - 1, j]] & nbr[cap[i, j - 1]]) - {int(cap[i - 1, j - 1])}
            if len(cand) != 1:
                raise ValueError(f"cap fill failed at ({i}, {j})")
            cap[i, j] = cand.pop()
    # The filled interior must close up against the perimeter.
    for i in range(1, n_a - 1):
        if int(cap[i, n_b - 1]) not in nbr[cap[i, n_b - 2]]:
            raise ValueError("cap grid does not close")
    covered = np.union1d(ogrid.ravel(), cap.ravel())
    if covered.size != n_nodes or ogrid.size + cap[1:-1, 1:-1].size != n_nodes:
        raise ValueError("structured layout does not cover every node exactly once")
    return {"ogrid": ogrid, "cap": cap}


def save_grid_npz(connectivity, ref_points, out_path: str | Path) -> dict:
    """Compute structured_grid once and save the index arrays (ogrid, cap)."""
    grid = structured_grid(connectivity, np.asarray(ref_points, dtype=np.float64))
    np.savez(out_path, **grid)
    return grid


def load_train_npz(path: str | Path) -> dict:
    """Load the processed .npz back as a plain dict (numpy only)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(
    problem_splits: dict[str, list[int]],
    sizes: tuple[int, int, int] = DEFAULT_SPLIT_SIZES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Fixed random train/val/held-out split of 'train_1000', plus the
    official nested training subsets (train_8 ... train_1000) for reference."""
    ids = np.array(sorted(problem_splits["train_1000"]))
    if sum(sizes) != len(ids):
        raise ValueError(f"sizes {sizes} do not sum to {len(ids)}")
    perm = np.random.default_rng(seed).permutation(ids)
    a, b = sizes[0], sizes[0] + sizes[1]
    nested = {
        k: sorted(int(i) for i in v)
        for k, v in sorted(problem_splits.items(), key=lambda kv: len(kv[1]))
        if k.startswith("train_")
    }
    train = sorted(int(i) for i in perm[:a])
    train_set = set(train)
    return {
        "seed": seed,
        "sizes": {"train": sizes[0], "val": sizes[1], "heldout": sizes[2]},
        "train": train,
        "val": sorted(int(i) for i in perm[a:b]),
        "heldout": sorted(int(i) for i in perm[b:]),
        "nested_training_sets": nested,
        "nested_training_sets_within_train": {
            k: [i for i in v if i in train_set] for k, v in nested.items()
        },
        "note": (
            "train/val/heldout partition the official train_1000 ids. "
            "nested_training_sets are the official PLAID subsets and overlap "
            "val/heldout; nested_training_sets_within_train intersects each with "
            "'train' (still nested, smaller sizes) for leak-free learning curves. "
            "The 200-sample official test set is excluded."
        ),
    }


def save_test_inputs_npz(raw_dir: str | Path, out_path: str | Path, ref_connectivity: np.ndarray | None = None) -> dict:
    """Load INPUTS ONLY of the official 'test' split (outputs are hidden) and save a .npz.

    Keys: points (n, N, 3) float32, normals (n, N, 3) float32, input_scalars (n, 2)
    [Omega, P], sample_ids (n,) in problem-definition order, connectivity (E, 4).
    Raises if any test sample unexpectedly contains an output, or if the
    topology differs from `ref_connectivity` (the training mesh).
    """
    prob = read_problem(raw_dir)
    ids = prob["splits"]["test"]
    in_names = list(prob["input_scalars"])
    out_names = set(prob["output_scalars"]) | set(prob["output_fields"])
    pts, nrm, inp, conn = [], [], [], None
    for sid, sample in iter_samples(raw_dir, ids):
        a = sample_to_arrays(sample)
        present = (set(a["fields"]) | set(a["scalars"])) & out_names
        if present:
            raise ValueError(f"test sample {sid} unexpectedly has outputs {present}")
        conn = a["connectivity"] if conn is None else conn
        if not np.array_equal(a["connectivity"], conn if ref_connectivity is None else ref_connectivity):
            raise ValueError(f"test sample {sid}: topology differs from the training mesh")
        pts.append(a["points"].astype(np.float32))
        nrm.append(np.stack([a["fields"][k] for k in NORMAL_NAMES], -1).astype(np.float32))
        inp.append([a["scalars"][k] for k in in_names])
    out = {
        "points": np.stack(pts), "normals": np.stack(nrm), "input_scalars": np.asarray(inp, np.float64),
        "sample_ids": np.asarray(ids, np.int64), "connectivity": np.asarray(conn, np.int32),
        "input_scalar_names": np.asarray(in_names),
    }
    np.savez(out_path, **out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    out = Path(args.out)
    arrays = save_train_npz(args.raw, out / "rotor37_train.npz")
    print({k: v.shape for k, v in arrays.items()})
    save_grid_npz(arrays["connectivity"], arrays["points"][0], out / "rotor37_grid.npz")
    splits = make_splits(read_problem(args.raw)["splits"])
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    print("wrote", out / "rotor37_train.npz", "and", out / "splits.json")


if __name__ == "__main__":
    main()
