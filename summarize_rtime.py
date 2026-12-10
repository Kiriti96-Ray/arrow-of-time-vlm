"""Summarize one-shot Stage 4 external transfer results on RTime-QA."""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("results/rtime")
CONDITIONS = {
    "bf16": "BF16 base, video only",
    "nf4": "NF4 reference base, video only",
    "first_frame": "NF4 base, first frame repeated",
    "v1": "Published v1 adapter",
    "track_lora": "NF4 track-conditioned LoRA",
    "bf16_track_lora": "BF16 track-conditioned LoRA",
}


def bootstrap_delta(ref_vals, cand_vals, seed=17):
    diff = np.asarray(cand_vals, dtype=float) - np.asarray(ref_vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(10000, len(diff)))
    ci = np.quantile(diff[idx].mean(1), [0.025, 0.975]) * 100.0
    return float(diff.mean() * 100.0), [round(float(x), 2) for x in ci]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=Path("runs/rtime/evals"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for key in CONDITIONS:
        path = args.runs_dir / f"{key}.json"
        if path.is_file():
            rows = json.loads(path.read_text())["rows"]
            loaded[key] = {r["id"]: r for r in rows}

    if not loaded:
        raise FileNotFoundError(f"No RTime-QA evaluation files found in {args.runs_dir}")

    first = next(iter(loaded))
    ids = sorted(loaded[first])
    for key, rmap in loaded.items():
        if sorted(rmap) != ids:
            raise ValueError(f"Mismatched IDs in {key}")

    lines = [
        "# Stage 4 One-Shot External Transfer: RTime-QA",
        "",
        f"Evaluated once on {len(ids)} unique forward/reverse video pairs from `Ricky06662/RTime-QA` (zero source overlap with synthetic, DAVIS-14, VLM4D, or TempCompass splits).",
        "",
        "| System | Strict Pairs | Pair % | Clip % | Mean Loss |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    summary = {"sources": len(ids), "systems": {}, "contrasts": {}}

    for key, label in CONDITIONS.items():
        if key not in loaded:
            continue
        rmap = loaded[key]
        ph = [all(rmap[i]["correct"]) for i in ids]
        ch = [c for i in ids for c in rmap[i]["correct"]]
        loss = float(np.mean([rmap[i]["loss"] for i in ids]))
        summary["systems"][key] = {
            "label": label,
            "pairs_correct": int(sum(ph)),
            "sources": len(ids),
            "pair_accuracy_pct": float(100.0 * np.mean(ph)),
            "clip_accuracy_pct": float(100.0 * np.mean(ch)),
            "mean_loss": loss,
        }
        lines.append(
            f"| {label} | {sum(ph)}/{len(ids)} | {100*np.mean(ph):.1f}% | {100*np.mean(ch):.1f}% | {loss:.3f} |"
        )

    lines.extend(["", "## Source-bootstrap contrasts", "", "| Contrast | Change (pp) | 95% CI |", "| --- | ---: | --- |"])
    for a, b in [
        ("bf16", "nf4"),
        ("first_frame", "nf4"),
        ("nf4", "v1"),
        ("nf4", "track_lora"),
        ("bf16", "bf16_track_lora"),
        ("bf16_track_lora", "track_lora"),
    ]:
        if a not in loaded or b not in loaded:
            continue
        va = [all(loaded[a][i]["correct"]) for i in ids]
        vb = [all(loaded[b][i]["correct"]) for i in ids]
        delta, ci = bootstrap_delta(va, vb)
        summary["contrasts"][f"{a}_to_{b}"] = {"change_pp": delta, "ci95_pp": ci}
        lines.append(f"| {a} → {b} | {delta:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
