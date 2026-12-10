"""Paired motion pilot for Qwen2.5-VL. Run from the repository root."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.video_utils import VideoMetadata

from packed_nf4 import LEVELS, pack_decoder
from tracking import track_prompt
from motion_head import add_residual, load_head

BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
def scene(i):
    rng = random.Random(i)
    circle = bool(i % 2)
    vertical = bool((i // 2) % 2)
    backdrop = tuple(rng.randrange(20, 85) for _ in range(3))
    fill = tuple(rng.randrange(155, 256) for _ in range(3))
    radius = rng.randrange(9, 18)
    cross = rng.randrange(32, 82)
    start, end = rng.randrange(18, 27), rng.randrange(85, 95)
    directions = ("up", "down") if vertical else ("left", "right")
    positions = [(cross, x) if vertical else (x, cross) for x in np.linspace(start, end, 8)]
    if (i // 8) % 2:
        # Same first and last image in both directions: endpoint cues cannot solve these pairs.
        center = (rng.randrange(47, 65), rng.randrange(47, 65))
        orbit = rng.randrange(23, 30)
        phase = rng.uniform(0, 2 * np.pi)
        angles = phase + np.arange(7) * (2 * np.pi / 7)
        positions = [(center[0] + orbit * np.cos(t), center[1] + orbit * np.sin(t)) for t in angles]
        positions.append(positions[0])
        directions = ("counterclockwise", "clockwise")
    frames = []
    for cx, cy in positions:
        image = Image.new("RGB", (112, 112), backdrop)
        draw = ImageDraw.Draw(image)
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        (draw.ellipse if circle else draw.rectangle)(box, fill=fill)
        frames.append(np.asarray(image))
    return np.stack(frames), directions, ("circle" if circle else "square")


@torch.no_grad()
def nf4_roundtrip(model):
    """Reference numerics, BF16-resident after reconstruction. No packed inference."""
    levels = torch.tensor(LEVELS)
    midpoints = (levels[1:] + levels[:-1]) / 2
    for layer in model.model.language_model.layers:
        for module in layer.modules():
            if not isinstance(module, nn.Linear):
                continue
            flat = module.weight.view(-1)
            for block in flat.split(1024 * 1024):
                weights = block.float().view(-1, 64)
                scale = weights.abs().amax(1, keepdim=True).clamp_min(1e-12)
                indices = torch.bucketize(weights / scale, midpoints)
                block.copy_((levels[indices] * scale).reshape(-1))


def video_prompt(processor, clips, question, fps):
    questions = [question] * len(clips) if isinstance(question, str) else question
    if len(questions) != len(clips):
        raise ValueError("Each clip needs one prompt")
    prompts = [processor.apply_chat_template([{"role": "user", "content": [
        {"type": "video"}, {"type": "text", "text": q}]}],
        tokenize=False, add_generation_prompt=True) for q in questions]
    meta = [VideoMetadata(total_num_frames=len(c), fps=fps, frames_indices=list(range(len(c)))) for c in clips]
    data = processor(text=prompts, padding=True, videos=clips, video_metadata=meta,
                     do_sample_frames=False, size={"shortest_edge": 112**2, "longest_edge": 112**2},
                     cap_pixels_per_frame=False,
                     return_tensors="pt")
    return data


def inputs(processor, i, question_type, device, first_frame=False, with_track=False):
    frames, directions, shape = scene(i)
    if question_type == "motion":
        question = "In which direction does the shape move across the screen?"
        choices = list(directions)
        correct = [directions[1], directions[0]]
    else:
        question = "Which shape is moving?"
        choices = ["circle", "square"]
        correct = [shape, shape]
    if (i // 4) % 2:
        choices.reverse()
    question += f" A: {choices[0]}. B: {choices[1]}. Answer with A or B."
    clips = [frames, frames[::-1].copy()]
    if first_frame:
        clips = [np.repeat(clip[:1], 8, axis=0) for clip in clips]
    if with_track:
        question = [track_prompt(clip).strip() + " " + question for clip in clips]
    data = video_prompt(processor, clips, question, fps=4)
    return data.to(device), torch.tensor([choices.index(c) for c in correct], device=device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "train"])
    p.add_argument("--precision", choices=["bf16", "nf4"], default="nf4")
    p.add_argument("--objective", choices=["ce", "paired", "pointwise", "label-pair"], default="ce")
    p.add_argument("--teacher", type=Path)
    p.add_argument("--packed", action="store_true", help="Keep decoder linear weights in 4-bit storage between matmuls")
    p.add_argument("--adapter")
    p.add_argument("--motion-head", help="Optional fitted residual for supported direction choices")
    p.add_argument("--track", action="store_true", help="Include pixel-estimated centers in chronological order")
    p.add_argument("--first-frame", action="store_true", help="Repeat the initial frame eight times")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(BASE, revision=REV)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, attn_implementation="eager")
    if a.packed and a.precision != "nf4":
        p.error("--packed requires NF4 precision")
    if a.precision == "nf4" and not a.packed:
        nf4_roundtrip(model)
    model.requires_grad_(False)
    train = a.mode == "train"
    if train:
        layers = len(model.model.language_model.layers)
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                            target_modules=r"model\.language_model\.layers\.(%s)\.self_attn\.(q_proj|v_proj)" %
                            "|".join(map(str, range(layers-6, layers))))
        model = get_peft_model(model, config)
    elif a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    if a.packed:
        pack_decoder(model.get_base_model() if isinstance(model, PeftModel) else model)
    model.to(device).train(train)
    if train:
        optimizer = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=0.0002)
    teacher = {}
    if a.teacher:
        teacher = {(r["id"], r["task"]): r for r in json.loads(a.teacher.read_text())["rows"]}
    if train and a.objective in {"paired", "pointwise"} and not teacher:
        p.error("distillation requires --teacher from BF16 eval on training IDs")
    tokens = [processor.tokenizer.encode(s, add_special_tokens=False) for s in ["A", "B"]]
    assert all(len(x) == 1 for x in tokens)
    token_ids = [x[0] for x in tokens]
    head = load_head(a.motion_head) if a.motion_head else None
    if head is not None and train:
        p.error("Fit the motion head separately using frozen training-split scores")
    rows = []
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.set_grad_enabled(train):
        for epoch in range(a.epochs if train else 1):
            ids = list(range(a.start, a.start + a.count))
            if train:
                random.Random(a.seed + epoch).shuffle(ids)
            for n, i in enumerate(ids):
                for task in ["motion", "shape"]:
                    batch, labels = inputs(processor, i, task, device, a.first_frame, a.track)
                    logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, token_ids].float()
                    if head is not None and task == "motion":
                        video, directions, _ = scene(i)
                        clips = [video, video[::-1]]
                        if a.first_frame:
                            clips = [np.repeat(c[:1], 8, axis=0) for c in clips]
                        choices = directions[::-1] if (i // 4) % 2 else directions
                        logits = add_residual(logits, clips, choices, head)
                    loss = F.cross_entropy(logits, labels)
                    margin = logits[:, 1] - logits[:, 0]
                    if train and a.objective == "label-pair" and task == "motion":
                        signed_gap = (margin[0] - margin[1]) * (2 * labels[0] - 1)
                        loss = loss + 0.25 * F.softplus(2.0 - signed_gap)
                    if train and a.objective in {"paired", "pointwise"} and task == "motion":
                        ref = teacher[i, task]
                        if ref["correct"] == [True, True]:
                            target = torch.tensor(ref["margin"], device=device)
                            student = margin
                            if a.objective == "paired":
                                target, student = target.diff(), student.diff()
                            loss = loss + 0.25 * F.smooth_l1_loss(student, target)
                    if train:
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([w for w in model.parameters() if w.requires_grad], 1.0)
                        optimizer.step()
                    rows.append(dict(id=i, task=task, path="loop" if (i // 8) % 2 else "line", correct=(logits.argmax(1) == labels).tolist(),
                                     margin=margin.detach().tolist(), loss=loss.item()))
                if n % 16 == 0:
                    print(f"{a.mode} epoch {epoch+1}, source {n+1}/{len(ids)}", flush=True)
    if train:
        model.save_pretrained(a.out / "adapter")
    result = {"settings": {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
              "device": device, "rows": rows}
    (a.out / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    for task in ["motion", "shape"]:
        scores = [all(r["correct"]) for r in rows if r["task"] == task]
        print(task, sum(scores), "/", len(scores))


if __name__ == "__main__":
    main()
