"""Step 2 (inspect) and Step 3 (sanity checks) for the Rotor37 PLAID dataset.

Run from the repo root:
    python scripts/inspect_and_check.py [--raw data/raw]

Writes a machine-readable summary to reports/checks.json.
Test samples are only inspected for *structure* (which features exist, mesh
shape); none of their values are used for anything.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.rotor37 import iter_samples, read_problem, sample_to_arrays  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--report", default="reports/checks.json")
    args = ap.parse_args()

    # ---------------- Step 2: problem definition ----------------
    prob = read_problem(args.raw)
    print("=== Problem definition ===")
    for k in ["task", "input_scalars", "output_scalars", "input_fields", "output_fields"]:
        print(f"{k:15s}: {prob[k]}")
    splits = prob["splits"]
    print("splits:")
    for k, v in splits.items():
        print(f"  {k:11s} n={len(v):5d}  ids[:8]={sorted(v)[:8]}")

    train_ids = sorted(splits["train_1000"])
    test_ids = sorted(splits["test"])
    all_ids = train_ids + test_ids

    # ---------------- Step 2: a few samples ----------------
    show = {train_ids[0], train_ids[1], train_ids[500], test_ids[0]}

    # ---------------- Step 3: scan every sample ----------------
    ref_conn = None
    node_counts, elem_counts, conn_same, field_len_ok = {}, {}, {}, {}
    elem_types = set()
    nan_report = []
    scalar_sets, field_sets = {}, {}
    for sid, sample in iter_samples(args.raw, all_ids, chunk_size=100, verbose=False):
        elem_types |= set(sample.get_elements())
        a = sample_to_arrays(sample)
        n_nodes = a["points"].shape[0]
        conn = a["connectivity"]
        if ref_conn is None:
            ref_conn = conn
        node_counts[sid] = n_nodes
        elem_counts[sid] = conn.shape[0]
        conn_same[sid] = conn.shape == ref_conn.shape and bool(np.array_equal(conn, ref_conn))
        field_len_ok[sid] = all(v.shape == (n_nodes,) for v in a["fields"].values())
        scalar_sets[sid] = tuple(sorted(a["scalars"]))
        field_sets[sid] = tuple(sorted(a["fields"]))
        bad = [k for k, v in a["fields"].items() if not np.all(np.isfinite(v))]
        if not np.all(np.isfinite(a["points"])):
            bad.append("points")
        bad += [k for k, v in a["scalars"].items() if not np.isfinite(v)]
        if bad:
            nan_report.append((sid, bad))

        if sid in show:
            print(f"\n=== Sample {sid} ({'test' if sid in test_ids else 'train'}) ===")
            for k, v in a["scalars"].items():
                print(f"  scalar {k:18s} = {v:.6g}")
            for k, v in a["fields"].items():
                print(f"  field  {k:12s} shape={v.shape} min={v.min():.4g} max={v.max():.4g}")
            print(f"  nodes={n_nodes}  elements={ {t: e.shape for t, e in sample.get_elements().items()} }")
            print(f"  cell-centre fields: {sample.get_field_names(location='CellCenter')}")

    counts = np.array([node_counts[i] for i in all_ids])
    tr_scalars = {scalar_sets[i] for i in train_ids}
    tr_fields = {field_sets[i] for i in train_ids}
    te_scalars = {scalar_sets[i] for i in test_ids}
    te_fields = {field_sets[i] for i in test_ids}
    out_names = set(prob["output_scalars"]) | set(prob["output_fields"])

    order = sorted((k for k in splits if k.startswith("train_")), key=lambda k: len(splits[k]))
    nested_pairs = [
        (a, b, set(splits[a]) <= set(splits[b])) for a, b in zip(order[:-1], order[1:])
    ]

    results = {
        "1_fields_per_node": all(field_len_ok.values()),
        "2_fixed_topology": {
            "node_count_min_mean_max": [int(counts.min()), float(counts.mean()), int(counts.max())],
            "element_count_unique": sorted(set(elem_counts.values())),
            "element_types": sorted(elem_types),
            "same_connectivity_all_samples": all(conn_same.values()),
        },
        "3_nan_or_missing": {
            "samples_with_nonfinite": nan_report,
            "train_scalar_sets": [list(s) for s in tr_scalars],
            "train_field_sets": [list(s) for s in tr_fields],
        },
        "4_test_has_no_outputs": {
            "test_scalar_sets": [list(s) for s in te_scalars],
            "test_field_sets": [list(s) for s in te_fields],
            "no_outputs": all(not (set(s) & out_names) for s in te_scalars | te_fields),
        },
        "5_nested": {
            "pairs": [f"{a} ⊂ {b}: {ok}" for a, b, ok in nested_pairs],
            "all_nested": all(ok for *_, ok in nested_pairs),
            "test_disjoint_from_train": not (set(splits["test"]) & set(train_ids)),
            "split_sizes": {k: len(v) for k, v in splits.items()},
        },
        "6_counts": {
            "input_scalars": prob["input_scalars"],
            "output_scalars": prob["output_scalars"],
            "input_fields": prob["input_fields"],
            "output_fields": prob["output_fields"],
        },
    }
    print("\n=== Step 3 checks ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
