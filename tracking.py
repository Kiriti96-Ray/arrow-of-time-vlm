"""Single-object tracking for short, fixed-camera clips. Screen y increases downwards."""
import numpy as np


def track(frames):
    video = np.asarray(frames, dtype=np.float32)
    background = np.median(video, axis=0)
    residual = np.abs(video - background).mean(axis=-1)
    points = []
    for frame in residual:
        peak = float(frame.max())
        if peak < 8:
            return None
        y, x = np.where(frame > max(8, peak * 0.55))
        if not len(x):
            return None
        points.append((round(float(x.mean()) * 10 / (frame.shape[1] - 1)),
                       round(float(y.mean()) * 10 / (frame.shape[0] - 1))))
    return points


def track_prompt(frames):
    points = track(frames)
    if points is None:
        return " No reliable moving object track was detected."
    positions = " ".join(f"({x},{y})" for x, y in points)
    return f" Estimated object centers from first to last on a 0-10 grid (x right, y down): {positions}."


def geometry_answer(points, choices):
    if points is None:
        return None
    xy = np.asarray(points)
    dx, dy = xy[-1] - xy[0]
    if set(choices) == {"clockwise", "counterclockwise"}:
        x, y = xy.T
        signed_area = np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
        return ("clockwise" if signed_area > 0 else "counterclockwise") if signed_area else None
    if set(choices) == {"left", "right"} and dx:
        return "right" if dx > 0 else "left"
    if set(choices) == {"up", "down"} and dy:
        return "down" if dy > 0 else "up"
    return None
