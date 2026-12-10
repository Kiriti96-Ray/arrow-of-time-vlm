"""Summarize two matched evaluation runs with source-level bootstrap intervals."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    report = json.loads(path.read_text())
    if report["settings"]["mode"] != "eval":
        raise ValueError("Expected held-out evaluation scores")
    return {(r["id"], r["task"]): r["correct"] for r in report["rows"]}


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("Both runs must have identical source IDs and tasks")
    ids = sorted({i for i, _ in reference})
    indices = np.random.default_rng(17).integers(len(ids), size=(10000, len(ids)))
    changes = {}

    def interval(values):
        return [round(100 * float(x), 2) for x in np.quantile(values[indices].mean(1), [.025, .975])]

    summary = {}
    for task in ["motion", "shape"]:
        a, b = [np.array([s[i, task] for i in ids]) for s in (reference, candidate)]
        delta = b.all(1).astype(float) - a.all(1)
        changes[task] = delta
        summary[task] = dict(sources=len(ids), reference_pairs=int(a.all(1).sum()),
                             candidate_pairs=int(b.all(1).sum()),
                             reference_clip_accuracy=float(a.mean()), candidate_clip_accuracy=float(b.mean()),
                             paired_change_pp=float(100 * delta.mean()), ci95_pp=interval(delta))
    diff = changes["motion"] - changes["shape"]
    summary["motion_minus_shape_change"] = dict(pp=float(100 * diff.mean()), ci95_pp=interval(diff))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.reference), read(args.candidate)), indent=2))
