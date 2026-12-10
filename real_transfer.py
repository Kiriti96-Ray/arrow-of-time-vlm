"""Evaluate net screen displacement on single-object DAVIS clips, using masks only for labels."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from experiment import BASE, REV, nf4_roundtrip, video_prompt
from motion_head import add_residual, load_head
from tracking import geometry_answer, track, track_prompt


def read_image(archive, name):
    with Image.open(io.BytesIO(archive.read(name))) as image:
        return image.copy()


def examples(archive):
    names = archive.namelist()
    masks = sorted(n for n in names if "/Annotations/480p/" in n and n.endswith(".png") and "__MACOSX" not in n)
    groups = {}
    for name in masks:
        groups.setdefault(name.split("/")[-2], []).append(name)
    for sequence, paths in sorted(groups.items()):
        sampled = [paths[i] for i in np.linspace(0, len(paths)-1, 8).round().astype(int)]
        foreground_ids = set()
        centers = []
        for path in sampled:
            mask = np.asarray(read_image(archive, path))
            foreground = (mask > 0) & (mask < 255)
            foreground_ids.update(np.unique(mask[foreground]).tolist())
            y, x = np.where(foreground)
            if len(x) == 0:
                break
            centers.append([x.mean()/mask.shape[1], y.mean()/mask.shape[0]])
        if len(centers) != 8 or len(foreground_ids) != 1:
            continue
        dx, dy = np.subtract(centers[-1], centers[0])
        major, minor = sorted([abs(dx), abs(dy)], reverse=True)
        if major < 0.10 or major < 1.5 * minor:
            continue
        if abs(dx) >= abs(dy):
            choices = ["left", "right"]
            answer = "right" if dx > 0 else "left"
        else:
            choices = ["up", "down"]
            answer = "down" if dy > 0 else "up"
        if int.from_bytes(hashlib.sha256(sequence.encode()).digest()[:2], "big") % 2:
            choices.reverse()
        frames = []
        for path in sampled:
            image = read_image(archive, path.replace("/Annotations/", "/JPEGImages/")[:-4]+".jpg")
            frames.append(np.asarray(ImageOps.pad(image.convert("RGB"), (112,112), method=Image.Resampling.BILINEAR)))
        yield sequence, np.stack(frames), choices, answer


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--precision", choices=["bf16", "nf4"], default="nf4")
    p.add_argument("--adapter")
    p.add_argument("--motion-head")
    p.add_argument("--track", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    processor = AutoProcessor.from_pretrained(BASE, revision=REV)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, attn_implementation="eager")
    if args.precision == "nf4":
        nf4_roundtrip(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    ids = [processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in "AB"]
    head = load_head(args.motion_head) if args.motion_head else None
    rows = []
    with zipfile.ZipFile(args.archive) as z:
        for name, frames, choices, answer in examples(z):
            clips = [frames, frames[::-1].copy()]
            q = f"From first to last, in which direction does the main foreground object move across the screen? A: {choices[0]}. B: {choices[1]}. Answer with A or B."
            prompts = [(track_prompt(c).strip()+" "+q) if args.track else q for c in clips]
            data = video_prompt(processor, clips, prompts, 4).to(device)
            logits = model(**data, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
            if head is not None:
                logits = add_residual(logits, clips, choices, head)
            labels = [answer, choices[1-choices.index(answer)]]
            preds = [choices[i] for i in logits.argmax(1).tolist()]
            geometric = [geometry_answer(track(c), choices) for c in clips]
            rows.append(dict(sequence=name, choices=choices, labels=labels, answers=preds,
                             correct=[v==w for v,w in zip(preds,labels)], geometry=geometric))
    if not rows:
        raise ValueError("No sequences met the documented selection criteria")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+"\n")
    print("Real motion pairs:", sum(all(r["correct"]) for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
