"""Extract fixed-count RGB frames from local video files or zip entries."""
import io
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SWIFT_SOURCE = """
import AVFoundation
import CoreGraphics
import ImageIO
import Foundation

let args = CommandLine.arguments
let videoPath = args[1]
let outDir = args[2]
let nFrames = Int(args[3])!

let asset = AVURLAsset(url: URL(fileURLWithPath: videoPath))
let duration = CMTimeGetSeconds(asset.duration)
guard duration.isFinite && duration > 0 else {
    fputs("Invalid video duration\\n", stderr)
    exit(2)
}
let gen = AVAssetImageGenerator(asset: asset)
gen.appliesPreferredTrackTransform = true
gen.requestedTimeToleranceBefore = .zero
gen.requestedTimeToleranceAfter = .zero

for i in 0..<nFrames {
    let t = duration * (Double(i) + 0.5) / Double(nFrames)
    let cm = CMTime(seconds: t, preferredTimescale: 600)
    let cg = try gen.copyCGImage(at: cm, actualTime: nil)
    let dstUrl = URL(fileURLWithPath: outDir).appendingPathComponent(String(format: "%02d.png", i))
    guard let dst = CGImageDestinationCreateWithURL(dstUrl as CFURL, "public.png" as CFString, 1, nil) else {
        exit(3)
    }
    CGImageDestinationAddImage(dst, cg, nil)
    CGImageDestinationFinalize(dst)
}
"""

_HELPER_BIN = Path(__file__).resolve().parent / "runs" / ".bin" / "decode_frames"


def _ensure_swift_helper():
    if _HELPER_BIN.is_file():
        return _HELPER_BIN
    if not shutil.which("swiftc"):
        raise RuntimeError("Neither ffmpeg nor swiftc is available to decode video files")
    _HELPER_BIN.parent.mkdir(parents=True, exist_ok=True)
    src = _HELPER_BIN.with_suffix(".swift")
    src.write_text(SWIFT_SOURCE)
    subprocess.run(["swiftc", "-O", str(src), "-o", str(_HELPER_BIN)], check=True)
    return _HELPER_BIN


def decode_mp4_frames(video_path, num_frames=8, size=112):
    helper = _ensure_swift_helper()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        subprocess.run([str(helper), str(video_path), str(out_dir), str(num_frames)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        frames = []
        for idx in range(num_frames):
            with Image.open(out_dir / f"{idx:02d}.png") as img:
                padded = ImageOps.pad(img.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR)
                frames.append(np.asarray(padded))
        return np.stack(frames)


def decode_zip_video(archive, entry_name, num_frames=8, size=112):
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / Path(entry_name).name
        tmp.write_bytes(archive.read(entry_name))
        return decode_mp4_frames(tmp, num_frames=num_frames, size=size)
