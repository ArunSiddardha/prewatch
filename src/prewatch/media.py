"""Thin wrappers over ffmpeg / ffprobe. prewatch never re-implements a decoder; it asks ffmpeg."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np


class MediaError(RuntimeError):
    pass


def _find(name: str) -> str:
    env = os.environ.get(f"PREWATCH_{name.upper()}")
    if env:
        return env
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} not found on PATH. Install FFmpeg (https://ffmpeg.org) or set PREWATCH_{name.upper()}.")
    return path


def ffmpeg() -> str:
    return _find("ffmpeg")


def ffprobe() -> str:
    return _find("ffprobe")


@dataclass
class Meta:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    vcodec: str
    has_audio: bool
    sample_rate: Optional[int]
    channels: Optional[int]
    acodec: Optional[str]

    @property
    def vertical(self) -> bool:
        return self.height > self.width

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def probe(path: str) -> Meta:
    if not os.path.isfile(path):
        raise MediaError(f"no such file: {path}")
    out = subprocess.run(
        [ffprobe(), "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise MediaError(f"ffprobe could not read {path}: {out.stderr.strip()[:300]}")
    j = json.loads(out.stdout)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise MediaError(f"{path} has no video stream")
    num, _, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    dur = float(j.get("format", {}).get("duration") or v.get("duration") or 0.0)
    w, h = int(v["width"]), int(v["height"])
    rot = _rotation(v)
    if rot in (90, 270):
        w, h = h, w
    return Meta(
        path=path, duration=dur, width=w, height=h, fps=round(fps, 3), vcodec=v.get("codec_name", "?"),
        has_audio=a is not None,
        sample_rate=int(a["sample_rate"]) if a and a.get("sample_rate") else None,
        channels=int(a["channels"]) if a and a.get("channels") else None,
        acodec=a.get("codec_name") if a else None,
    )


def _rotation(stream: dict) -> int:
    r = stream.get("tags", {}).get("rotate")
    if r is None:
        for sd in stream.get("side_data_list", []) or []:
            if "rotation" in sd:
                r = sd["rotation"]
    try:
        return abs(int(float(r))) % 360 if r is not None else 0
    except ValueError:
        return 0


def frames(path: str, fps: float, width: int, height: int) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time, HxWx3 uint8) frames sampled at `fps`, scaled to width x height."""
    cmd = [ffmpeg(), "-v", "error", "-i", path, "-vf", f"fps={fps},scale={width}:{height}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        i = 0
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield i / fps, np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
            i += 1


def frame_at(path: str, t: float, width: Optional[int] = None) -> np.ndarray:
    """One full-resolution (or width-scaled) frame at time t, for evidence thumbnails and OCR.
    A time at or past the last frame falls back to the last frame."""
    from io import BytesIO
    from PIL import Image
    vf = f"scale={width}:-2" if width else "null"
    for back in (0.0, 0.1, 0.25, 0.5, 1.0):
        out = subprocess.run(
            [ffmpeg(), "-v", "error", "-ss", f"{max(t - back, 0):.3f}", "-i", path, "-frames:v", "1", "-vf", vf,
             "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True,
        )
        if out.returncode == 0 and out.stdout:
            return np.asarray(Image.open(BytesIO(out.stdout)).convert("RGB"))
    raise MediaError(f"could not grab a frame at {t:.2f}s")


def audio(path: str, sr: int = 16000, mono: bool = True) -> np.ndarray:
    """Decode the first audio stream to float32 in [-1, 1]. Shape (n,) for mono, (n, ch) otherwise."""
    cmd = [ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1" if mono else "2", "-ar", str(sr),
           "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise MediaError(f"could not decode audio: {out.stderr.decode(errors='ignore')[:300]}")
    x = np.frombuffer(out.stdout, dtype=np.float32)
    return x if mono else x.reshape(-1, 2)


def filter_log(path: str, args: list[str]) -> str:
    """Run ffmpeg with analysis filters to a null sink and return its log (stderr)."""
    cmd = [ffmpeg(), "-hide_banner", "-nostats", "-i", path, *args, "-f", "null", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True, errors="ignore")
    if out.returncode != 0:
        raise MediaError(f"ffmpeg analysis failed: {out.stderr.strip()[-300:]}")
    return out.stderr
