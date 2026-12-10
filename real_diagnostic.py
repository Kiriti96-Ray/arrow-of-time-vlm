"""Evaluate a model configuration on the pre-registered real-video diagnostic split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from experiment import BASE, REV, nf4_roundtrip, video_prompt
from motion_head import add_residual, load_head
from packed_nf4 import pack_decoder
from tracking import geometry_answer, track, track_prompt


def score_pair(model, processor, device, token_ids, clips, question, choices, targets, use_track, head=None):
    prompt = f"{question} A: {choices[0]}. B: {choices[1]}. Answer with A or B."
    prompts = [(track_prompt(c).strip() + " " + prompt) if use_track else prompt for c in clips]
    data = video_prompt(processor, clips, prompts, fps=4).to(device)
    logits = model(**data, use_cache=False, logits_to_keep=1).logits[:, -1, token_ids].float()
    if head is not None:
        logits = add_residual(logits, clips, choices, head)
    label_tensor = torch.tensor(targets, device=device)
    loss = float(F.cross_entropy(logits, label_tensor).item())
    preds = [choices[i] for i in logits.argmax(1).tolist()]
    margin = (logits[:, 1] - logits[:, 0]).detach().cpu().tolist()
    return preds, [i == j for i, j in zip(logits.argmax(1).tolist(), targets)], margin, loss


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("runs/real_diagnostic/manifest.json"))
    p.add_argument("--precision", choices=["bf16", "nf4"], default="nf4")
    p.add_argument("--packed", action="store_true")
    p.add_argument("--adapter")
    p.add_argument("--motion-head")
    p.add_argument("--track", action="store_true")
    p.add_argument("--first-frame", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.packed and args.precision != "nf4":
        p.error("--packed requires NF4 precision")

    torch.manual_seed(17)
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    processor = AutoProcessor.from_pretrained(BASE, revision=REV)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, attn_implementation="eager"
    )
    if args.precision == "nf4" and not args.packed:
        nf4_roundtrip(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    if args.packed:
        pack_decoder(model.get_base_model() if isinstance(model, PeftModel) else model)
    model.to(device).eval()

    token_ids = [processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in ("A", "B")]
    head = load_head(args.motion_head) if args.motion_head else None

    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.parent
    sources = manifest["sources"][: args.limit] if args.limit else manifest["sources"]

    rows = []
    for n, item in enumerate(sources):
        fwd = np.load(root / item["fwd_clip"])
        rev = np.load(root / item["rev_clip"])
        clips = [fwd, rev]
        if args.first_frame:
            clips = [np.repeat(c[:1], 8, axis=0) for c in clips]

        motion_targets = [item["choices"].index(lbl) for lbl in item["labels"]]
        preds, correct, margin, loss = score_pair(
            model, processor, device, token_ids, clips,
            item["question"], item["choices"], motion_targets, args.track, head=head
        )
        pts_fwd, pts_rev = track(clips[0]), track(clips[1])
        geom = [geometry_answer(pts_fwd, item["choices"]), geometry_answer(pts_rev, item["choices"])]
        rows.append({
            "id": item["source_id"],
            "task": "motion",
            "dataset": item["dataset"],
            "stratum": item["stratum"],
            "pair_type": item["pair_type"],
            "choices": item["choices"],
            "labels": item["labels"],
            "answers": preds,
            "correct": correct,
            "margin": margin,
            "loss": loss,
            "geometry": geom,
            "track_detected": [pts_fwd is not None, pts_rev is not None],
            "video_stats": item["video_stats"],
        })

        if item["invariant"] is not None:
            inv = item["invariant"]
            inv_targets = [inv["choices"].index(inv["answer"])] * 2
            ipreds, icorrect, imargin, iloss = score_pair(
                model, processor, device, token_ids, clips,
                inv["question"], inv["choices"], inv_targets, args.track, head=None
            )
            rows.append({
                "id": item["source_id"],
                "task": "invariant",
                "dataset": item["dataset"],
                "stratum": item["stratum"],
                "pair_type": "invariant",
                "choices": inv["choices"],
                "labels": [inv["answer"], inv["answer"]],
                "answers": ipreds,
                "correct": icorrect,
                "margin": imargin,
                "loss": iloss,
            })

        if n % 32 == 0 or n + 1 == len(sources):
            print(f"real_diagnostic {n + 1}/{len(sources)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": device,
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    m_rows = [r for r in rows if r["task"] == "motion"]
    i_rows = [r for r in rows if r["task"] == "invariant"]
    print(f"motion pairs: {sum(all(r['correct']) for r in m_rows)} / {len(m_rows)}")
    if i_rows:
        print(f"invariant pairs: {sum(all(r['correct']) for r in i_rows)} / {len(i_rows)}")


if __name__ == "__main__":
    main()
