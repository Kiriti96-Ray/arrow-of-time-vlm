"""Build a pre-registered 300+ source real-video diagnostic split (VLM4D + TempCompass)."""
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from video_io import decode_mp4_frames, decode_zip_video

OUT = Path("runs/real_diagnostic")
DAVIS14 = {
    "boat", "car-roundabout", "car-shadow", "car-turn", "dance-jump", "dance-twirl",
    "dog-agility", "drift-chicane", "drift-straight", "goat", "parkour", "rallye",
    "rollerblade", "soccerball",
}
VLM4D_PAIRS = (
    ("left", "right"),
    ("up", "down"),
    ("counterclockwise", "clockwise"),
    ("towards the camera", "away from the camera"),
)
VLM_BAD_RE = re.compile(
    r"(\bstart\b|\bbeginning\b|\bend\b|\binitially\b|\bfinally\b|\bfirst\b|\blast\b|"
    r"\bfacing\b|\bwhich side\b|\bside of\b|\btaken from\b|\bcome from\b|\blocated\b|"
    r"\bpositioned\b|\bramp\b|\bown perspective\b|\bcars? perspective\b|"
    r"\bperson.?s perspective\b|\bhand\b|\barm\b|\bfoot\b|\bleg\b|\bhead\b|"
    r"\bfrom the\b(?! camera)|\binto the\b|\bwith respect to\b|\bafter\b|\bbefore\b|"
    r"\bwhen\b|\bto\s+(?:face|get|enter|exit|open|go|place|put|pour|rinse|pick|wash|"
    r"access|empty|move|look|grab|hold|take|reach|cut|turn|check)\b)",
    re.I,
)
VLM_GOOD_RE = re.compile(
    r"\b(mov(e|es|ing)|spin(s|ning)?|rotat(e|es|ing)|jump(s|ing)?|run(s|ning)?|"
    r"walk(s|ing)?|pan(s|ning)?|fly(ing)?|swim(s|ming)?|travel(s|ing)?|headed|"
    r"swiping|swipe|pull(s|ing)?|push(es|ing)?|slide|sliding|roll(s|ing)?|turn(s|ed|ing)?)\b",
    re.I,
)
INV_BAD_RE = re.compile(
    r"(closer|further|away|towards|left|right|up|down|clockwise|forward|backward|"
    r"first|last|start|end|own perspective)",
    re.I,
)


def normalize_choice(text):
    low = str(text).strip().lower()
    if low == "counter-clockwise":
        return "counterclockwise"
    return low


def pair_key(pair):
    return "/".join(pair)


def deterministic_flip(source_id):
    return int.from_bytes(hashlib.sha256(source_id.encode()).digest()[:2], "big") % 2


def parse_tc_cm(question, answer):
    lines = [line.strip() for line in question.strip().splitlines() if line.strip()]
    if len(lines) != 3:
        return None
    opts = []
    for line in lines[1:]:
        match = re.match(r"^(?:Option \d+|Sentence [AB]|Caption [AB]):\s*(.+)$", line)
        if not match:
            return None
        opts.append(match.group(1).strip())
    for idx, line in enumerate(lines[1:]):
        if answer.strip() == line or answer.strip() == line.split(":", 1)[0].strip() or opts[idx] in answer:
            return lines[0], opts, opts[idx]
    return None


def parse_tc_mc_pair(fwd_row, rev_row):
    def parse_one(row):
        lines = [line.strip() for line in row["question"].strip().splitlines() if line.strip()]
        opts = {}
        for line in lines[1:]:
            match = re.match(r"^([A-D])\.\s*(.+)$", line)
            if match:
                opts[match.group(1)] = match.group(2).strip()
        key = row["answer"].split(".", 1)[0].strip()
        return lines[0], opts, opts.get(key, "")

    fh, fopts, fans = parse_one(fwd_row)
    _, ropts, rans = parse_one(rev_row)
    if fans and rans and fans != rans and fans in ropts.values() and rans in fopts.values():
        return fh, [fans, rans], fans, rans
    return None


def collect_vlm4d():
    qa_path = hf_hub_download("shijiezhou/VLM4D", "QA/real_mc.json", repo_type="dataset")
    rows = json.loads(Path(qa_path).read_text())

    by_vid = defaultdict(list)
    inv_by_vid = {}
    for row in rows:
        vname = row["video"].split("videos_real/")[-1]
        if vname.startswith("davis/") and vname.split("/")[1].replace(".mp4", "") in DAVIS14:
            continue
        ans_norm = normalize_choice(row["answer"])
        vals = {normalize_choice(v) for v in row["choices"].values()}
        for a, b in VLM4D_PAIRS:
            if ans_norm in (a, b) and a in vals and b in vals:
                if VLM_GOOD_RE.search(row["question"]) and not VLM_BAD_RE.search(row["question"]):
                    by_vid[vname].append((row, (a, b), ans_norm))
                break

        if "there are no" in ans_norm:
            others = [str(v) for v in row["choices"].values() if normalize_choice(v) not in (ans_norm, "not moving")]
            if others:
                inv_by_vid[vname] = {
                    "question": row["question"],
                    "choices": [str(row["answer"]), others[0]],
                    "answer": str(row["answer"]),
                }
        elif isinstance(row["answer"], int) and not INV_BAD_RE.search(row["question"]):
            others = [str(v) for v in row["choices"].values() if v != row["answer"]]
            if others and vname not in inv_by_vid:
                inv_by_vid[vname] = {
                    "question": row["question"],
                    "choices": [str(row["answer"]), others[0]],
                    "answer": str(row["answer"]),
                }

    items = []
    for vname in sorted(by_vid):
        # Deterministic pick of first qualifying question per unique video.
        row, pair, fwd_ans = by_vid[vname][0]
        rev_ans = pair[1] if fwd_ans == pair[0] else pair[0]
        choices = list(pair)
        source_id = f"vlm4d/{vname}"
        if deterministic_flip(source_id):
            choices.reverse()
        inv = inv_by_vid.get(vname)
        if inv is not None:
            inv = dict(inv)
            inv_choices = list(inv["choices"])
            if deterministic_flip(source_id + "/inv"):
                inv_choices.reverse()
            inv["choices"] = inv_choices
        items.append({
            "source_id": source_id,
            "dataset": "vlm4d",
            "stratum": vname.split("/")[0],
            "pair_type": pair_key(pair),
            "question": row["question"],
            "choices": choices,
            "labels": [fwd_ans, rev_ans],
            "video_rel": f"videos_real/{vname}",
            "invariant": inv,
        })
    return items


def collect_tempcompass():
    cm = load_dataset("lmms-eval/TempCompass", "caption_matching", split="test")
    mc = load_dataset("lmms-eval/TempCompass", "multi-choice", split="test")
    yn = load_dataset("lmms-eval/TempCompass", "yes_no", split="test")

    cm_vids = defaultdict(list)
    for row in cm:
        cm_vids[row["video_id"]].append(row)
    mc_vids = defaultdict(list)
    for row in mc:
        mc_vids[row["video_id"]].append(row)

    yn_bq = defaultdict(dict)
    for row in yn:
        is_rev = row["video_id"].endswith("_reverse")
        base = row["video_id"][:-8] if is_rev else row["video_id"]
        yn_bq[(base, row["question"])]["rev" if is_rev else "fwd"] = row["answer"]
    inv_by_base = {}
    for (base, q), d in sorted(yn_bq.items()):
        if "fwd" in d and "rev" in d and d["fwd"] == d["rev"] and base not in inv_by_base:
            inv_by_base[base] = {
                "question": q,
                "choices": ["yes", "no"],
                "answer": d["fwd"].strip().lower(),
            }

    bases = sorted({
        v[:-8] for v in set(cm["video_id"]) | set(mc["video_id"])
        if v.endswith("_reverse") and v[:-8] in (set(cm["video_id"]) | set(mc["video_id"]))
    })
    items = []
    for base in bases:
        picked = None
        for fr in cm_vids[base]:
            for rr in cm_vids[base + "_reverse"]:
                if fr["dim"] == rr["dim"] and fr["question"] == rr["question"] and fr["answer"] != rr["answer"]:
                    pf = parse_tc_cm(fr["question"], fr["answer"])
                    pr = parse_tc_cm(rr["question"], rr["answer"])
                    if pf and pr and pf[2] != pr[2]:
                        picked = (fr["dim"], pf[0], pf[1], pf[2], pr[2])
                        break
            if picked:
                break
        if not picked:
            for fr in mc_vids[base]:
                for rr in mc_vids[base + "_reverse"]:
                    if fr["dim"] == rr["dim"]:
                        pm = parse_tc_mc_pair(fr, rr)
                        if pm:
                            picked = (fr["dim"], pm[0], pm[1], pm[2], pm[3])
                            break
                if picked:
                    break
        if not picked:
            continue
        dim, header, opts, fwd_ans, rev_ans = picked
        source_id = f"tempcompass/{base}"
        choices = list(opts)
        if deterministic_flip(source_id):
            choices.reverse()
        inv = inv_by_base.get(base)
        if inv is not None:
            inv = dict(inv)
            inv_choices = list(inv["choices"])
            if deterministic_flip(source_id + "/inv"):
                inv_choices.reverse()
            inv["choices"] = inv_choices
        items.append({
            "source_id": source_id,
            "dataset": "tempcompass",
            "stratum": f"tempcompass_{dim}",
            "pair_type": f"tc_{dim}",
            "question": header,
            "choices": choices,
            "labels": [fwd_ans, rev_ans],
            "video_fwd": f"videos/{base}.mp4",
            "video_rev": f"videos/{base}_reverse.mp4",
            "invariant": inv,
        })
    return items


def background_motion_proxy(frames):
    video = np.asarray(frames, dtype=np.float32)
    diff = np.abs(np.diff(video, axis=0)).mean(axis=(1, 2, 3))
    bg = np.median(video, axis=0)
    fg_fraction = float((np.abs(video - bg).mean(axis=-1) > 15.0).mean())
    return {"mean_frame_diff": float(diff.mean()), "unstable_pixel_fraction": fg_fraction}


def main():
    clips_dir = OUT / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tc_zip_path = hf_hub_download("lmms-eval/TempCompass", "tempcompass_videos.zip", repo_type="dataset")

    vlm_items = collect_vlm4d()
    tc_items = collect_tempcompass()
    all_items = vlm_items + tc_items

    def fetch_vlm(item):
        return item["video_rel"], hf_hub_download("shijiezhou/VLM4D", item["video_rel"], repo_type="dataset")

    print(f"Fetching {len(vlm_items)} VLM4D clips in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        vlm_paths = dict(pool.map(fetch_vlm, vlm_items))
    print("Fetched VLM4D clips. Decoding frames...", flush=True)

    import threading
    thread_local = threading.local()

    def get_zip():
        if not hasattr(thread_local, "z"):
            thread_local.z = zipfile.ZipFile(tc_zip_path)
        return thread_local.z

    def process(args):
        idx, item = args
        if item["dataset"] == "vlm4d":
            fwd = decode_mp4_frames(vlm_paths[item["video_rel"]], num_frames=8, size=112)
            rev = fwd[::-1].copy()
        else:
            tc_zip = get_zip()
            fwd = decode_zip_video(tc_zip, item["video_fwd"], num_frames=8, size=112)
            rev = decode_zip_video(tc_zip, item["video_rev"], num_frames=8, size=112)

        fwd_rel = f"clips/{idx:04d}_fwd.npy"
        rev_rel = f"clips/{idx:04d}_rev.npy"
        np.save(OUT / fwd_rel, fwd)
        np.save(OUT / rev_rel, rev)

        entry = dict(item)
        entry["index"] = idx
        entry["fwd_clip"] = fwd_rel
        entry["rev_clip"] = rev_rel
        entry["video_stats"] = background_motion_proxy(fwd)
        return entry

    # Ensure Swift helper binary is compiled once before parallel decoding.
    from video_io import _ensure_swift_helper
    _ensure_swift_helper()
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, entry in enumerate(pool.map(process, enumerate(all_items))):
            manifest.append(entry)
            if (k + 1) % 25 == 0 or k + 1 == len(all_items):
                print(f"prepared {k + 1}/{len(all_items)} real diagnostic sources", flush=True)

    meta = {
        "total_sources": len(manifest),
        "by_dataset": dict(Counter(x["dataset"] for x in manifest)),
        "by_stratum": dict(Counter(x["stratum"] for x in manifest)),
        "by_pair_type": dict(Counter(x["pair_type"] for x in manifest)),
        "with_invariant": sum(x["invariant"] is not None for x in manifest),
        "sources": manifest,
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    Path("results/real_diagnostic_manifest_summary.json").write_text(
        json.dumps({k: v for k, v in meta.items() if k != "sources"}, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
