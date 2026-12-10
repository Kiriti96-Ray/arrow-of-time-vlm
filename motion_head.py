"""Calibrate a signed trajectory residual on top of frozen video-language logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F

from tracking import track

PAIRS = (("left", "right"), ("up", "down"), ("counterclockwise", "clockwise"))


def features(frames):
    points = track(frames)
    if points is None:
        return [0., 0., 0.]
    xy = np.asarray(points, dtype=float) / 10
    dx, dy = xy[-1] - xy[0]
    centered = xy - xy.mean(0)
    x, y = centered.T
    area = np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])
    return [float(dx), float(dy), float(area)]


def load_head(location):
    path = Path(location)
    if path.is_dir():
        path = path / "motion_head.json"
    elif not path.is_file():
        path = Path(hf_hub_download(location, "motion_head.json"))
    spec = json.loads(path.read_text())
    weights = np.array(spec["weights"],dtype=float)
    if spec["schema"] != 1 or weights.shape != (3, 3) or not np.isfinite(weights).all():
        raise ValueError("Invalid motion head")
    return weights


def add_residual(logits, clips, choices, weights):
    for channel, pair in enumerate(PAIRS):
        if set(choices) == set(pair):
            sign = 1 if choices[1] == pair[1] else -1
            residuals = [sign * np.dot(features(c), weights[channel]) for c in clips]
            delta = logits.new_tensor(residuals)
            return logits + torch.stack([-delta, delta],dim=-1)/2
    return logits


def fit(scores, output):
    from experiment import scene
    x, y, margin, channels = [], [], [], []
    for row in json.loads(scores.read_text())["rows"]:
        if row["task"] != "motion":
            continue
        i = row["id"]
        video, pair, _ = scene(i)
        flip = (i // 4) % 2
        for k, clip in enumerate([video, video[::-1]]):
            x.append(features(clip))
            channels.append(PAIRS.index(pair))
            y.append(1 if k == 0 else -1)
            margin.append(row["margin"][k] * (-1 if flip else 1))
    X = torch.tensor(x)
    Y = torch.tensor(y)
    base = torch.tensor(margin)
    weights = torch.zeros(3, 3, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights],max_iter=100,line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        pred = base + (X * weights[channels]).sum(1)
        objective = F.softplus(-Y * pred).mean() + 0.0001 * weights.square().sum()
        objective.backward()
        return objective

    optimizer.step(loss)
    output.write_text(json.dumps({"schema":1, "weights": weights.detach().tolist()},indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training_scores",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    fit(args.training_scores,args.output)
