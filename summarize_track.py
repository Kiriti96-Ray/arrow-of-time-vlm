"""Build release tables and source-level intervals from the completed follow-up runs."""
import json
import shutil
from pathlib import Path

import numpy as np

from analyze import compare, read
from experiment import scene
from tracking import geometry_answer, track


RUNS = Path("runs")
OUT = Path("results/track")
SYNTH = {
    "raw": "NF4 base, video only",
    "original": "Published v1 adapter",
    "raw_pair": "Label-pair LoRA, video only",
    "bf16_track": "BF16 base + coordinates",
    "track_only": "NF4 base + coordinates",
    "adapted": "NF4 track-conditioned LoRA",
    "fused": "NF4 track-conditioned LoRA + fitted motion head",
    "adapted_static": "Track LoRA, first frame repeated",
    "fused_static": "Full system, first frame repeated",
}
REAL = {"original":"Published v1 adapter", "track_lora":"Track-conditioned LoRA", "fused":"LoRA + fitted motion head"}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=["# Track-conditioned follow-up","", "Strict accuracy counts a source only when both the forward and reversed questions are correct. See [the protocol](../../TRACK.md) for source selection and model details.",
           "", "## Fresh synthetic sources", "", "| System | Motion | Straight | Loop | Shape |",
           "| --- | ---: | ---: | ---: | ---: |"]
    scores = {}
    for key, label in SYNTH.items():
        path = RUNS / ("fresh_"+key) / "scores.json"
        scores[key] = read(path)
        rows = json.loads(path.read_text())["rows"]
        if len(rows) != 256 or set(r["id"] for r in rows) != set(range(30000,30128)):
            raise ValueError(f"Incomplete synthetic run {key}")
        def fraction(task, path_type=None):
            subset = [r for r in rows if r["task"]==task and (path_type is None or r["path"]==path_type)]
            return f"{sum(all(r['correct']) for r in subset)}/{len(subset)}"
        lines.append(f"| {label} | {fraction('motion')} | {fraction('motion','line')} | {fraction('motion','loop')} | {fraction('shape')} |")
        shutil.copyfile(path,OUT/(key+".json"))
    by_type = {"line":[], "loop":[]}
    for i in range(30000,30128):
        clip, directions, _ = scene(i)
        correct = [geometry_answer(track(c), directions)==d for c,d in zip([clip,clip[::-1]],directions[::-1])]
        by_type["loop" if directions[1]=="clockwise" else "line"].append(all(correct))
    lines.append(f"| Deterministic track geometry | {sum(sum(v) for v in by_type.values())}/128 | {sum(by_type['line'])}/64 | {sum(by_type['loop'])}/64 | — |")
    contrasts={f"{a}_to_{b}":compare(scores[a],scores[b]) for a,b in [
        ("original","fused"),("adapted","fused"),("raw_pair","adapted"),("track_only","adapted"),("bf16_track","track_only")]}
    lines.extend(["","## DAVIS transfer","","| System | Both directions correct |", "| --- | ---: |"])
    paired = {}
    for key,label in REAL.items():
        path = RUNS/("real_"+key+".json")
        rows=json.loads(path.read_text())
        hits={r["sequence"]: all(r["correct"]) for r in rows}
        paired[key]=hits
        lines.append(f"| {label} | {sum(hits.values())}/{len(rows)} |")
        shutil.copyfile(path,OUT/path.name)
    geom=sum(r["geometry"]==r["labels"] for r in rows)
    lines.append(f"| Deterministic track geometry (abstentions count as misses) | {geom}/{len(rows)} |")
    seq=sorted(paired["original"])
    assert all(set(v)==set(seq) for v in paired.values())
    change=np.array([int(paired["fused"][s])-int(paired["original"][s]) for s in seq])
    rng=np.random.default_rng(17)
    ci=np.quantile(rng.choice(change,(10000,len(seq))).mean(1),[.025,.975])*100
    contrasts["real_original_to_fused"]={"sources":len(seq),"change_pp":100*float(change.mean()),"ci95_pp":ci.tolist()}
    (OUT/"contrasts.json").write_text(json.dumps(contrasts,indent=2)+"\n")
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
