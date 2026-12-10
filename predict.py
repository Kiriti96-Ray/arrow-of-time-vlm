"""Score two candidate answers for a GIF, or a directory of ordered image frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from experiment import BASE, REV, nf4_roundtrip, video_prompt
from packed_nf4 import pack_decoder
from tracking import track_prompt
from motion_head import add_residual, load_head


def sample_frames(path):
    def resize(image):
        return np.asarray(ImageOps.pad(image.convert("RGB"), (112, 112), method=Image.Resampling.BILINEAR))

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not files:
            raise ValueError("Expected PNG or JPEG frames in the directory")
        frames = []
        for j in np.linspace(0, len(files) - 1, 8).round().astype(int):
            with Image.open(files[j]) as frame:
                frames.append(resize(frame))
    else:
        with Image.open(path) as animation:
            if not getattr(animation, "is_animated", False):
                raise ValueError("Expected an animated image or a directory of frames")
            frames = []
            for j in np.linspace(0, animation.n_frames - 1, 8).round().astype(int):
                animation.seek(int(j))
                frames.append(resize(animation))
    return np.stack(frames)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("question")
    p.add_argument("choice_a")
    p.add_argument("choice_b")
    model_args = p.add_mutually_exclusive_group()
    model_args.add_argument("--adapter", default="Kiriti-Ray/arrow-of-time-vlm")
    model_args.add_argument("--track-model", help="Load a complete track-conditioned LoRA and trajectory head from one directory or Hub repo")
    p.add_argument("--motion-head", help="Local head file or Hugging Face repository")
    p.add_argument("--track", action="store_true", help="Use the track-conditioned adapter input format")
    p.add_argument("--packed", action="store_true")
    p.add_argument("--fps", type=float, default=4, help="Effective FPS of the eight sampled frames")
    args = p.parse_args()
    if args.fps <= 0:
        p.error("--fps must be positive")
    if args.track_model:
        args.adapter = args.motion_head = args.track_model
        args.track = True
    frames = sample_frames(args.video)
    processor = AutoProcessor.from_pretrained(BASE, revision=REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, attn_implementation="eager")
    if not args.packed:
        nf4_roundtrip(model)
    model = PeftModel.from_pretrained(model, args.adapter)
    if args.packed:
        pack_decoder(model.get_base_model())
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    prompt = f"{args.question} A: {args.choice_a}. B: {args.choice_b}. Answer with A or B."
    if args.track:
        prompt = track_prompt(frames).strip() + " " + prompt
    batch = video_prompt(processor, [frames], prompt, args.fps).to(device)
    logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
    ids = [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in "AB"]
    scores = logits[ids].float()
    if args.motion_head:
        scores = add_residual(scores[None, :], [frames], [args.choice_a, args.choice_b], load_head(args.motion_head))[0]
    label = int(scores.argmax())
    print(json.dumps({"choice": "AB"[label], "answer": [args.choice_a, args.choice_b][label],
                      "B_minus_A_logit": float(scores[1] - scores[0])}))


if __name__ == "__main__":
    main()
