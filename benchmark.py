"""Measure model footprint and synchronized inference latency at fixed frame count and batch size."""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from torch import nn
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from experiment import BASE, REV, nf4_roundtrip, scene, video_prompt
from motion_head import add_residual, load_head
from packed_nf4 import PackedNF4Linear, pack_decoder
from tracking import track_prompt

CONDITIONS = ("bf16", "nf4", "packed", "nf4_track", "packed_track")


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def device_memory_mib(device):
    if device == "mps":
        return {
            "allocated_mib": torch.mps.current_allocated_memory() / (1024 ** 2),
            "driver_mib": torch.mps.driver_allocated_memory() / (1024 ** 2),
        }
    if device == "cuda":
        return {
            "allocated_mib": torch.cuda.memory_allocated() / (1024 ** 2),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024 ** 2) if sys.platform == "darwin" else 1024
    return {"max_rss_mib": rss / divisor}


def tensor_bytes(module):
    seen = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is None:
            continue
        key = (tensor.data_ptr(), tensor.numel(), tensor.element_size())
        if key not in seen:
            seen.add(key)
            total += tensor.numel() * tensor.element_size()
    return total


def decoder_linear_bytes(model):
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    total = 0
    for layer in base.model.language_model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for module in parent.children():
                if isinstance(module, (nn.Linear, PackedNF4Linear)):
                    total += tensor_bytes(module)
                elif hasattr(module, "base_layer") and isinstance(module.base_layer, (nn.Linear, PackedNF4Linear)):
                    total += tensor_bytes(module.base_layer)
    return total


def adapter_bytes(model):
    if not isinstance(model, PeftModel):
        return 0
    return sum(p.numel() * p.element_size() for n, p in model.named_parameters() if "lora_" in n)


def build_batch(processor, device, frame_count, batch_size, use_track):
    frames, directions, _ = scene(30000)
    if frame_count != len(frames):
        idx = np.linspace(0, len(frames) - 1, frame_count).round().astype(int)
        frames = frames[idx]
    clips = [frames, frames[::-1].copy()][:batch_size]
    if batch_size > 2:
        clips = [clips[k % 2] for k in range(batch_size)]
    question = f"In which direction does the shape move across the screen? A: {directions[0]}. B: {directions[1]}. Answer with A or B."
    prompts = [(track_prompt(c).strip() + " " + question) if use_track else question for c in clips]
    return video_prompt(processor, clips, prompts, fps=4).to(device), clips, directions


@torch.inference_mode()
def run_condition(condition, adapter_dir, frame_count, batch_sizes, warmup, iters):
    torch.manual_seed(17)
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(BASE, revision=REV)
    processor.tokenizer.padding_side = "left"

    packed = condition in ("packed", "packed_track")
    use_track = condition in ("nf4_track", "packed_track")
    precision = "bf16" if condition == "bf16" else "nf4"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, attn_implementation="eager"
    )
    if precision == "nf4" and not packed:
        nf4_roundtrip(model)
    if use_track:
        model = PeftModel.from_pretrained(model, adapter_dir)
    if packed:
        pack_decoder(model.get_base_model() if isinstance(model, PeftModel) else model)

    model.to(device).eval()
    synchronize(device)
    load_mem = device_memory_mib(device)

    total_b = tensor_bytes(model)
    dec_b = decoder_linear_bytes(model)
    lora_b = adapter_bytes(model)
    other_b = total_b - dec_b - lora_b

    token_ids = [processor.tokenizer.encode(s, add_special_tokens=False)[0] for s in ("A", "B")]
    head = load_head(adapter_dir) if use_track else None

    per_batch = {}
    for bs in batch_sizes:
        batch, clips, directions = build_batch(processor, device, frame_count, bs, use_track)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def step():
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, token_ids].float()
            if head is not None:
                logits = add_residual(logits, clips, directions, head)
            return logits

        last_logits = None
        for _ in range(warmup):
            last_logits = step()
            synchronize(device)

        times_ms = []
        for _ in range(iters):
            synchronize(device)
            t0 = time.perf_counter()
            last_logits = step()
            synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        post_mem = device_memory_mib(device)
        arr = np.array(times_ms, dtype=float)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        per_batch[str(bs)] = {
            "batch_size": bs,
            "frames": frame_count,
            "median_ms": float(q50),
            "iqr_ms": float(q75 - q25),
            "mean_ms": float(arr.mean()),
            "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "ms_per_clip_median": float(q50 / bs),
            "post_forward_memory": post_mem,
            "logits": last_logits.detach().cpu().tolist(),
        }

    return {
        "condition": condition,
        "backend": "bf16" if precision == "bf16" else ("packed_nf4" if packed else "nf4_roundtrip"),
        "track_conditioned": use_track,
        "device": device,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "storage_mib": {
            "total_model": total_b / (1024 ** 2),
            "decoder_linear": dec_b / (1024 ** 2),
            "adapter": lora_b / (1024 ** 2),
            "vision_and_other": other_b / (1024 ** 2),
        },
        "storage_bytes": {
            "total_model": total_b,
            "decoder_linear": dec_b,
            "adapter": lora_b,
            "vision_and_other": other_b,
        },
        "load_memory": load_mem,
        "batches": per_batch,
    }


def format_markdown(report):
    lines = [
        "# Memory and Synchronized Latency Benchmark",
        "",
        f"Device: `{report['device']}` (`{report['platform']}`), PyTorch `{report['torch_version']}`, frames per clip: `{report['frames']}`, warmup: `{report['warmup']}`, iterations: `{report['iters']}`.",
        "",
        "## Model weight & buffer storage",
        "",
        "| Condition | Backend | Total (MiB) | Decoder linear (MiB) | Adapter (MiB) | Vision & other (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for c in CONDITIONS:
        r = report["conditions"][c]
        s = r["storage_mib"]
        lines.append(
            f"| {c} | `{r['backend']}` | {s['total_model']:.1f} | {s['decoder_linear']:.1f} | {s['adapter']:.1f} | {s['vision_and_other']:.1f} |"
        )
    lines.extend([
        "",
        "## Synchronized inference latency & runtime memory",
        "",
        "| Condition | Batch size | Median (ms) | IQR (ms) | Mean ± SD (ms) | ms / clip | Allocated / Driver (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for c in CONDITIONS:
        r = report["conditions"][c]
        for bs in report["batch_sizes"]:
            b = r["batches"][str(bs)]
            mem = b["post_forward_memory"]
            if "driver_mib" in mem:
                mem_str = f"{mem['allocated_mib']:.1f} / {mem['driver_mib']:.1f}"
            elif "peak_allocated_mib" in mem:
                mem_str = f"{mem['allocated_mib']:.1f} / peak {mem['peak_allocated_mib']:.1f}"
            else:
                mem_str = f"RSS {mem['max_rss_mib']:.1f}"
            lines.append(
                f"| {c} | {bs} | {b['median_ms']:.1f} | {b['iqr_ms']:.1f} | {b['mean_ms']:.1f} ± {b['std_ms']:.1f} | {b['ms_per_clip_median']:.1f} | {mem_str} |"
            )
    if report.get("equivalence"):
        lines.extend(["", "## Numerical equivalence (packed vs reference NF4)", ""])
        for pair, diffs in report["equivalence"].items():
            parts = ", ".join(f"bs={bs}: max |Δlogit| = {val:.3e}" for bs, val in diffs.items())
            lines.append(f"- `{pair}`: {parts}")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", choices=CONDITIONS, help="Run a single benchmark condition (internal/worker mode)")
    p.add_argument("--adapter", default="runs/track_train/adapter")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    args = p.parse_args()

    if args.condition:
        res = run_condition(args.condition, args.adapter, args.frames, args.batch_sizes, args.warmup, args.iters)
        print(json.dumps(res))
        return

    results = {}
    for cond in CONDITIONS:
        cmd = [
            sys.executable,
            __file__,
            "--condition", cond,
            "--adapter", args.adapter,
            "--frames", str(args.frames),
            "--batch-sizes", *[str(b) for b in args.batch_sizes],
            "--warmup", str(args.warmup),
            "--iters", str(args.iters),
        ]
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
        out = subprocess.check_output(cmd, text=True, env=env)
        results[cond] = json.loads(out.strip().splitlines()[-1])
        print(f"benchmarked {cond}: decoder={results[cond]['storage_mib']['decoder_linear']:.1f} MiB", flush=True)

    equivalence = {}
    for ref, cand in (("nf4", "packed"), ("nf4_track", "packed_track")):
        diffs = {}
        for bs in args.batch_sizes:
            a = np.array(results[ref]["batches"][str(bs)]["logits"])
            b = np.array(results[cand]["batches"][str(bs)]["logits"])
            diffs[str(bs)] = float(np.abs(a - b).max())
        equivalence[f"{ref}_vs_{cand}"] = diffs

    first = results[CONDITIONS[0]]
    report = {
        "device": first["device"],
        "platform": first["platform"],
        "torch_version": first["torch_version"],
        "frames": args.frames,
        "batch_sizes": args.batch_sizes,
        "warmup": args.warmup,
        "iters": args.iters,
        "conditions": results,
        "equivalence": equivalence,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(format_markdown(report))
    print(md_path.read_text())


if __name__ == "__main__":
    main()
