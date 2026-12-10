"""One-shot Stage 4 external transfer evaluation on RTime-QA (390 paired clips)."""
import argparse
import hashlib
import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from experiment import BASE, REV, nf4_roundtrip, video_prompt
from packed_nf4 import pack_decoder
from tracking import track, track_prompt
from video_io import _ensure_swift_helper, decode_zip_video

CACHE_DIR = Path("runs/rtime")


def prepare_rtime():
    manifest_path = CACHE_DIR / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text())

    zpath = hf_hub_download("Ricky06662/RTime-QA", "RTime_LMMEval.zip", repo_type="dataset")
    with zipfile.ZipFile(zpath) as z:
        raw = json.loads(z.read("RTime_LMMEval/sorted_rtimelmmeval_test.json"))

    seen = set()
    unique = []
    for row in raw:
        vid = str(row["video_id"])
        if vid in seen:
            continue
        seen.add(vid)
        fwd_cap = row["forward_captions"].strip()
        rev_cap = row["reverse_captions"].strip()
        if not fwd_cap or not rev_cap or fwd_cap == rev_cap:
            continue
        choices = [fwd_cap, rev_cap]
        if int.from_bytes(hashlib.sha256(vid.encode()).digest()[:2], "big") % 2:
            choices.reverse()
        unique.append({
            "video_id": vid,
            "choices": choices,
            "labels": [fwd_cap, rev_cap],
        })

    clips_dir = CACHE_DIR / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    _ensure_swift_helper()
    tlocal = threading.local()

    def get_zip():
        if not hasattr(tlocal, "z"):
            tlocal.z = zipfile.ZipFile(zpath)
        return tlocal.z

    def decode_one(args):
        idx, item = args
        z = get_zip()
        vid = item["video_id"]
        fwd = decode_zip_video(z, f"RTime_LMMEval/compress_forward/{vid}.mp4", num_frames=8, size=112)
        rev = decode_zip_video(z, f"RTime_LMMEval/compress_reverse/{vid}.mp4", num_frames=8, size=112)
        fwd_rel = f"clips/{vid}_fwd.npy"
        rev_rel = f"clips/{vid}_rev.npy"
        np.save(CACHE_DIR / fwd_rel, fwd)
        np.save(CACHE_DIR / rev_rel, rev)
        entry = dict(item)
        entry["fwd_clip"] = fwd_rel
        entry["rev_clip"] = rev_rel
        return entry

    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, entry in enumerate(pool.map(decode_one, enumerate(unique))):
            manifest.append(entry)
            if (k + 1) % 50 == 0 or k + 1 == len(unique):
                print(f"prepared RTime-QA {k + 1}/{len(unique)}", flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", choices=["bf16", "nf4"], default="nf4")
    p.add_argument("--packed", action="store_true")
    p.add_argument("--adapter")
    p.add_argument("--track", action="store_true")
    p.add_argument("--first-frame", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    manifest = prepare_rtime()
    if args.prepare_only:
        print("Prepared RTime-QA sources:", len(manifest))
        return
    if not args.out:
        p.error("--out is required unless --prepare-only is passed")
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
    rows = []
    for n, item in enumerate(manifest):
        fwd = np.load(CACHE_DIR / item["fwd_clip"])
        rev = np.load(CACHE_DIR / item["rev_clip"])
        clips = [fwd, rev]
        if args.first_frame:
            clips = [np.repeat(c[:1], 8, axis=0) for c in clips]
        q = f"Which description better matches the chronological order of events in the video? A: {item['choices'][0]} B: {item['choices'][1]} Answer with A or B."
        prompts = [(track_prompt(c).strip() + " " + q) if args.track else q for c in clips]
        data = video_prompt(processor, clips, prompts, fps=4).to(device)
        logits = model(**data, use_cache=False, logits_to_keep=1).logits[:, -1, token_ids].float()
        targets = [item["choices"].index(lbl) for lbl in item["labels"]]
        loss = float(F.cross_entropy(logits, torch.tensor(targets, device=device)).item())
        preds = [item["choices"][i] for i in logits.argmax(1).tolist()]
        rows.append({
            "id": item["video_id"],
            "choices": item["choices"],
            "labels": item["labels"],
            "answers": preds,
            "correct": [i == j for i, j in zip(logits.argmax(1).tolist(), targets)],
            "margin": (logits[:, 1] - logits[:, 0]).detach().cpu().tolist(),
            "loss": loss,
            "track_detected": [track(clips[0]) is not None, track(clips[1]) is not None],
        })
        if n % 50 == 0 or n + 1 == len(manifest):
            print(f"RTime-QA {n + 1}/{len(manifest)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": device,
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("RTime-QA pairs:", sum(all(r["correct"]) for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
