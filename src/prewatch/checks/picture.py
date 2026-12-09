"""Picture checks that need no model: black stretches, frozen stretches, a weak first frame."""
from __future__ import annotations

import re

import numpy as np

from .. import media
from ..findings import CheckResult, Finding

_BLACK = re.compile(r"black_start:([\d.]+) black_end:([\d.]+) black_duration:([\d.]+)")
_FREEZE_START = re.compile(r"freeze_start: ([\d.]+)")
_FREEZE_END = re.compile(r"freeze_end: ([\d.]+)")


def run(meta: media.Meta, profile, opts: dict) -> tuple[list[Finding], list[CheckResult]]:
    # Short videos should keep moving; in long explainers a chart or screen held for a few seconds is normal.
    freeze_s = opts.get("freeze_seconds") or (2.0 if meta.duration <= 180 else 8.0)
    log = media.filter_log(meta.path, [
        "-an", "-vf",
        f"blackdetect=d=0.1:pix_th=0.10:pic_th=0.98,freezedetect=n=0.003:d={freeze_s}",
    ])
    findings: list[Finding] = []
    findings += _black(log, meta)
    findings += _freezes(log, meta, freeze_s)
    if not any(f.check == "black" and (f.start or 0) <= 0.05 for f in findings):
        findings += _first_frame(meta)
    results = [
        CheckResult("black", not any(f.check == "black" and f.severity == "error" for f in findings),
                    _summary(findings, "black", "no black stretches")),
        CheckResult("frozen", not any(f.check == "frozen" and f.severity == "error" for f in findings),
                    _summary(findings, "frozen", f"no frozen stretches over {freeze_s:g} s")),
    ]
    return findings, results


def _summary(findings, check, ok):
    n = sum(1 for f in findings if f.check == check)
    return ok if n == 0 else f"{n} found"


def _black(log: str, meta) -> list[Finding]:
    out = []
    for s, e, d in ((float(a), float(b), float(c)) for a, b, c in _BLACK.findall(log)):
        if s <= 0.05:
            # A black opening: on vertical platforms the first frame is the hook and often the thumbnail.
            sev = "error" if meta.vertical else ("warn" if d >= 0.5 else "info")
            out.append(Finding("black", sev, f"video opens on black for {d:.1f} s", s, e,
                               data={"duration": d}))
        elif e >= meta.duration - 0.1:
            out.append(Finding("black", "info", f"ends on black for {d:.1f} s", s, e, data={"duration": d}))
        elif d >= 0.5:
            # Short dips to black are usually deliberate transitions; long ones are not.
            sev = "warn" if d >= 1.5 else "info"
            out.append(Finding("black", sev, f"black screen for {d:.1f} s mid-video", s, e, data={"duration": d}))
    return out


def _freezes(log: str, meta, freeze_s: float) -> list[Finding]:
    starts = [float(x) for x in _FREEZE_START.findall(log)]
    ends = [float(x) for x in _FREEZE_END.findall(log)]
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else meta.duration
        d = e - s
        if e >= meta.duration - 0.15:
            out.append(Finding("frozen", "info", f"last {d:.1f} s are a still frame (fine for an end card)", s, e,
                               data={"duration": d}))
        else:
            # A held frame can be deliberate (a chart, a screen share), so only a long one fails.
            sev = "error" if d >= max(8.0, 3 * freeze_s) else "warn"
            out.append(Finding("frozen", sev, f"picture frozen for {d:.1f} s", s, e, data={"duration": d}))
    return out


def _first_frame(meta) -> list[Finding]:
    """A near-uniform first frame (one flat colour) reads as a blank thumbnail and a dead hook."""
    try:
        f = media.frame_at(meta.path, 0.0, width=320).astype(np.float32)
    except media.MediaError:
        return []
    if f.std() < 4.0:
        return [Finding("first_frame", "warn" if meta.vertical else "info",
                        "first frame is a flat colour; it is often the thumbnail and the hook", 0.0, 0.0,
                        data={"std": round(float(f.std()), 2)})]
    return []
