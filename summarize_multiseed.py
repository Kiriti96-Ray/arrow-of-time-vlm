"""Aggregate multi-seed BF16 vs NF4 track-conditioned evaluation runs."""
import json
from pathlib import Path

import numpy as np

from analyze import compare, read

RUNS = Path("runs/multiseed")
OUT = Path("results/multiseed")
SEEDS = (17, 23, 31)


def paths_for(precision, seed):
    if precision == "nf4" and seed == 17:
        return (
            Path("runs/fresh_adapted/scores.json"),
            Path("runs/fresh_fused/scores.json"),
            Path("runs/real_track_lora.json"),
            Path("runs/real_fused.json"),
        )
    tag = f"{precision}_s{seed}"
    return (
        RUNS / f"{tag}_adapted" / "scores.json",
        RUNS / f"{tag}_fused" / "scores.json",
        RUNS / f"{tag}_real_lora.json",
        RUNS / f"{tag}_real_fused.json",
    )


def synth_counts(path):
    rows = json.loads(path.read_text())["rows"]
    motion = [r for r in rows if r["task"] == "motion"]
    line = [r for r in motion if r["path"] == "line"]
    loop = [r for r in motion if r["path"] == "loop"]
    shape = [r for r in rows if r["task"] == "shape"]
    return {
        "motion": sum(all(r["correct"]) for r in motion),
        "line": sum(all(r["correct"]) for r in line),
        "loop": sum(all(r["correct"]) for r in loop),
        "shape": sum(all(r["correct"]) for r in shape),
        "n_motion": len(motion),
    }


def real_counts(path):
    rows = json.loads(path.read_text())
    return sum(all(r["correct"]) for r in rows), len(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"seeds": list(SEEDS), "runs": {}, "contrasts": {}}
    lines = [
        "# Multi-seed BF16 vs NF4 track-conditioned comparison",
        "",
        "All conditions train for 2 epochs (512 AdamW updates) on synthetic sources 1024–1151 with coordinate prompts (`--track --objective label-pair`) and evaluate on 128 fresh synthetic sources (30000–30127) plus the 14 eligible DAVIS sequences.",
        "",
        "## Per-seed results",
        "",
        "| Precision | Seed | LoRA Motion | LoRA Line | LoRA Loop | LoRA Shape | Fused Motion | DAVIS LoRA | DAVIS Fused |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for precision in ("nf4", "bf16"):
        summary["runs"][precision] = {}
        lora_totals, fused_totals, davis_lora_totals, davis_fused_totals = [], [], [], []
        for seed in SEEDS:
            ap, fp, rlp, rfp = paths_for(precision, seed)
            ac = synth_counts(ap)
            fc = synth_counts(fp)
            rl_hit, rl_n = real_counts(rlp)
            rf_hit, rf_n = real_counts(rfp)
            summary["runs"][precision][str(seed)] = {
                "adapted": ac,
                "fused": fc,
                "davis_lora": {"correct": rl_hit, "total": rl_n},
                "davis_fused": {"correct": rf_hit, "total": rf_n},
            }
            lora_totals.append(ac["motion"] / ac["n_motion"] * 100.0)
            fused_totals.append(fc["motion"] / fc["n_motion"] * 100.0)
            davis_lora_totals.append(rl_hit / rl_n * 100.0)
            davis_fused_totals.append(rf_hit / rf_n * 100.0)
            lines.append(
                f"| {precision.upper()} | {seed} | {ac['motion']}/{ac['n_motion']} | {ac['line']}/64 | {ac['loop']}/64 | {ac['shape']}/128 | {fc['motion']}/{fc['n_motion']} | {rl_hit}/{rl_n} | {rf_hit}/{rf_n} |"
            )

        summary["runs"][precision]["aggregate"] = {
            "lora_motion_pct_mean": float(np.mean(lora_totals)),
            "lora_motion_pct_sd": float(np.std(lora_totals, ddof=1)),
            "fused_motion_pct_mean": float(np.mean(fused_totals)),
            "fused_motion_pct_sd": float(np.std(fused_totals, ddof=1)),
            "davis_lora_pct_mean": float(np.mean(davis_lora_totals)),
            "davis_fused_pct_mean": float(np.mean(davis_fused_totals)),
        }

    lines.extend(["", "## Matched BF16 -> NF4 paired comparisons (synthetic 128 sources)", ""])
    lines.append("| Seed | Stage | BF16 pairs | NF4 pairs | Change (pp) | 95% Source Bootstrap CI |")
    lines.append("| ---: | --- | ---: | ---: | ---: | --- |")
    for seed in SEEDS:
        bf_ap, bf_fp, _, _ = paths_for("bf16", seed)
        nf_ap, nf_fp, _, _ = paths_for("nf4", seed)
        c_lora = compare(read(bf_ap), read(nf_ap))
        c_fused = compare(read(bf_fp), read(nf_fp))
        summary["contrasts"][f"seed_{seed}_bf16_to_nf4_lora"] = c_lora
        summary["contrasts"][f"seed_{seed}_bf16_to_nf4_fused"] = c_fused
        for stage, c in (("LoRA only", c_lora), ("LoRA + head", c_fused)):
            m = c["motion"]
            lines.append(
                f"| {seed} | {stage} | {m['reference_pairs']}/128 | {m['candidate_pairs']}/128 | {m['paired_change_pp']:+.2f} | [{m['ci95_pp'][0]:+.2f}, {m['ci95_pp'][1]:+.2f}] |"
            )

    lines.extend(["", "## Precision aggregate (mean ± SD across 3 seeds)", ""])
    for precision in ("bf16", "nf4"):
        agg = summary["runs"][precision]["aggregate"]
        lines.append(
            f"- **{precision.upper()}**: synthetic LoRA = {agg['lora_motion_pct_mean']:.1f}% ± {agg['lora_motion_pct_sd']:.1f}%, synthetic fused = {agg['fused_motion_pct_mean']:.1f}% ± {agg['fused_motion_pct_sd']:.1f}%, DAVIS LoRA = {agg['davis_lora_pct_mean']:.1f}%, DAVIS fused = {agg['davis_fused_pct_mean']:.1f}%."
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
