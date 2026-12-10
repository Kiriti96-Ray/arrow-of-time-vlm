"""Summarize Stage 2 real-video diagnostic evaluations with source-bootstrap intervals and stratification."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("results/real_diagnostic")
CONDITIONS = {
    "bf16": "BF16 base, video only",
    "nf4": "NF4 reference base, video only",
    "packed": "NF4 packed base, video only",
    "first_frame": "NF4 base, first frame repeated",
    "v1": "Published v1 adapter",
    "track_only": "NF4 base + coordinates",
    "track_lora": "NF4 track-conditioned LoRA",
    "fused": "NF4 track LoRA + motion head",
    "bf16_track_lora": "BF16 track-conditioned LoRA",
    "bf16_fused": "BF16 track LoRA + motion head",
}


def load_rows(path):
    data = json.loads(path.read_text())
    motion = {r["id"]: r for r in data["rows"] if r["task"] == "motion"}
    inv = {r["id"]: r for r in data["rows"] if r["task"] == "invariant"}
    return motion, inv


def bootstrap_delta(ref_vals, cand_vals, seed=17):
    diff = np.asarray(cand_vals, dtype=float) - np.asarray(ref_vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(10000, len(diff)))
    ci = np.quantile(diff[idx].mean(1), [0.025, 0.975]) * 100.0
    return float(diff.mean() * 100.0), [round(float(x), 2) for x in ci]


def pair_stats(rows_by_id, ids):
    pair_hits = [all(rows_by_id[i]["correct"]) for i in ids]
    clip_hits = [c for i in ids for c in rows_by_id[i]["correct"]]
    losses = [rows_by_id[i]["loss"] for i in ids]
    return {
        "sources": len(ids),
        "pairs_correct": int(sum(pair_hits)),
        "pair_accuracy_pct": float(100.0 * np.mean(pair_hits)) if ids else 0.0,
        "clip_accuracy_pct": float(100.0 * np.mean(clip_hits)) if clip_hits else 0.0,
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=Path("runs/real_diagnostic/evals"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for key in CONDITIONS:
        path = args.runs_dir / f"{key}.json"
        if path.is_file():
            loaded[key] = load_rows(path)

    if not loaded:
        raise FileNotFoundError(f"No diagnostic evaluation files found in {args.runs_dir}")

    first_key = next(iter(loaded))
    motion_ids = sorted(loaded[first_key][0])
    inv_ids = sorted(loaded[first_key][1])
    for key, (m, inv) in loaded.items():
        if sorted(m) != motion_ids or sorted(inv) != inv_ids:
            raise ValueError(f"Mismatched IDs in {key}")

    # Group IDs by stratum, pair_type, and tracker detectability.
    ref_m = loaded[first_key][0]
    strata = defaultdict(list)
    pair_types = defaultdict(list)
    track_groups = {"track_both_detected": [], "track_missing": []}
    motion_med = float(np.median([ref_m[i]["video_stats"]["unstable_pixel_fraction"] for i in motion_ids]))
    cam_groups = {"low_bg_instability": [], "high_bg_instability": []}

    for i in motion_ids:
        r = ref_m[i]
        strata[r["stratum"]].append(i)
        pair_types[r["pair_type"]].append(i)
        if all(r["track_detected"]):
            track_groups["track_both_detected"].append(i)
        else:
            track_groups["track_missing"].append(i)
        if r["video_stats"]["unstable_pixel_fraction"] <= motion_med:
            cam_groups["low_bg_instability"].append(i)
        else:
            cam_groups["high_bg_instability"].append(i)

    lines = [
        "# Stage 2 Real-Video Diagnostic Evaluation",
        "",
        f"Evaluated on {len(motion_ids)} unique source videos (plus {len(inv_ids)} matched reversal-invariant control questions on the same sources).",
        "",
        "## Overall strict pair & clip accuracy",
        "",
        "| System | Motion Pairs | Motion Pair % | Motion Clip % | Motion Loss | Invariant Pairs | Invariant % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    summary = {"total_motion_sources": len(motion_ids), "total_invariant_sources": len(inv_ids), "systems": {}, "contrasts": {}, "stratified": {}}

    for key, label in CONDITIONS.items():
        if key not in loaded:
            continue
        m_map, inv_map = loaded[key]
        ms = pair_stats(m_map, motion_ids)
        invs = pair_stats(inv_map, inv_ids)
        summary["systems"][key] = {"label": label, "motion": ms, "invariant": invs}
        lines.append(
            f"| {label} | {ms['pairs_correct']}/{ms['sources']} | {ms['pair_accuracy_pct']:.1f}% | {ms['clip_accuracy_pct']:.1f}% | {ms['mean_loss']:.3f} | {invs['pairs_correct']}/{invs['sources']} | {invs['pair_accuracy_pct']:.1f}% |"
        )

    # Deterministic geometry baseline on all sources
    geom_hits = [ref_m[i]["geometry"] == ref_m[i]["labels"] for i in motion_ids]
    geom_clip = [g == l for i in motion_ids for g, l in zip(ref_m[i]["geometry"], ref_m[i]["labels"])]
    summary["systems"]["geometry"] = {
        "label": "Deterministic track geometry (abstentions = miss)",
        "motion": {
            "sources": len(motion_ids),
            "pairs_correct": int(sum(geom_hits)),
            "pair_accuracy_pct": float(100.0 * np.mean(geom_hits)),
            "clip_accuracy_pct": float(100.0 * np.mean(geom_clip)),
        },
    }
    lines.append(
        f"| Deterministic track geometry (abstentions = miss) | {sum(geom_hits)}/{len(motion_ids)} | {100*np.mean(geom_hits):.1f}% | {100*np.mean(geom_clip):.1f}% | — | — | — |"
    )

    # Key paired contrasts (source-level bootstrap)
    contrast_pairs = [
        ("bf16", "nf4"),
        ("nf4", "packed"),
        ("first_frame", "nf4"),
        ("bf16", "first_frame"),
        ("nf4", "v1"),
        ("nf4", "track_only"),
        ("track_only", "track_lora"),
        ("track_lora", "fused"),
        ("bf16_track_lora", "track_lora"),
        ("bf16_fused", "fused"),
        ("v1", "fused"),
    ]
    lines.extend(["", "## Source-bootstrap contrasts", "", "| Contrast | Motion Δ (pp) | 95% CI | Invariant Δ (pp) | Motion − Invariant Δ (pp) | 95% CI |", "| --- | ---: | --- | ---: | ---: | --- |"])
    for a, b in contrast_pairs:
        if a not in loaded or b not in loaded:
            continue
        ma, ia = loaded[a]
        mb, ib = loaded[b]
        ref_m_vec = [all(ma[i]["correct"]) for i in motion_ids]
        cand_m_vec = [all(mb[i]["correct"]) for i in motion_ids]
        m_delta, m_ci = bootstrap_delta(ref_m_vec, cand_m_vec)

        ref_i_vec = [all(ia[i]["correct"]) for i in inv_ids]
        cand_i_vec = [all(ib[i]["correct"]) for i in inv_ids]
        i_delta, i_ci = bootstrap_delta(ref_i_vec, cand_i_vec)

        # Compute motion - invariant paired difference on the shared invariant subset.
        shared_m_ref = [all(ma[i]["correct"]) for i in inv_ids]
        shared_m_cand = [all(mb[i]["correct"]) for i in inv_ids]
        shared_diff_ref = np.array(shared_m_ref, dtype=float) - np.array(ref_i_vec, dtype=float)
        shared_diff_cand = np.array(shared_m_cand, dtype=float) - np.array(cand_i_vec, dtype=float)
        mi_delta, mi_ci = bootstrap_delta(shared_diff_ref, shared_diff_cand)

        summary["contrasts"][f"{a}_to_{b}"] = {
            "motion_pp": m_delta,
            "motion_ci95_pp": m_ci,
            "invariant_pp": i_delta,
            "invariant_ci95_pp": i_ci,
            "motion_minus_invariant_shared_pp": mi_delta,
            "motion_minus_invariant_shared_ci95_pp": mi_ci,
        }
        lines.append(
            f"| {a} → {b} | {m_delta:+.2f} | [{m_ci[0]:+.2f}, {m_ci[1]:+.2f}] | {i_delta:+.2f} | {mi_delta:+.2f} | [{mi_ci[0]:+.2f}, {mi_ci[1]:+.2f}] |"
        )

    # Stratification breakdowns
    for group_title, groups in [
        ("By dataset stratum", strata),
        ("By pair type", pair_types),
        ("By tracker detection", track_groups),
        ("By background instability (median split)", cam_groups),
    ]:
        lines.extend(["", f"## {group_title}", ""])
        cols = ["System"] + [f"{g} (n={len(ids)})" for g, ids in sorted(groups.items())]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] + ["---:" for _ in groups]) + " |")
        summary["stratified"][group_title] = {}
        for key, label in CONDITIONS.items():
            if key not in loaded:
                continue
            m_map, _ = loaded[key]
            row_cells = [label]
            summary["stratified"][group_title][key] = {}
            for g, ids in sorted(groups.items()):
                st = pair_stats(m_map, ids)
                summary["stratified"][group_title][key][g] = st
                row_cells.append(f"{st['pairs_correct']}/{st['sources']} ({st['pair_accuracy_pct']:.1f}%)")
            lines.append("| " + " | ".join(row_cells) + " |")
        # Add geometry row
        row_cells = ["Deterministic track geometry"]
        summary["stratified"][group_title]["geometry"] = {}
        for g, ids in sorted(groups.items()):
            gh = sum(ref_m[i]["geometry"] == ref_m[i]["labels"] for i in ids)
            pct = 100.0 * gh / len(ids) if ids else 0.0
            summary["stratified"][group_title]["geometry"][g] = {"pairs_correct": int(gh), "sources": len(ids), "pair_accuracy_pct": float(pct)}
            row_cells.append(f"{gh}/{len(ids)} ({pct:.1f}%)")
        lines.append("| " + " | ".join(row_cells) + " |")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
