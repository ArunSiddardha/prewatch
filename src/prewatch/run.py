"""Run every check on one video and collect a Report."""
from __future__ import annotations

import time
from typing import Optional

from . import media, profiles
from .checks import captions, picture, sound, text
from .findings import CheckResult, Report

ALL = ("picture", "sound", "text", "captions")


def check(path: str, profile: Optional[str] = "auto", only=None, skip=None, **opts) -> Report:
    """Check a rendered video. `opts`: captions=path.srt, language="en", whisper_model="small",
    freeze_seconds=2.0, dead_air_seconds=1.5, text_fps=2.0, read_cps=17."""
    t0 = time.time()
    meta = media.probe(path)
    prof = profiles.load(profile, meta)
    want = [c for c in (only or ALL) if c not in (skip or ())]
    rep = Report(video=path, profile=prof.name, meta=meta.as_dict())

    def add(res):
        f, r = res[0], res[1]
        rep.findings.extend(f)
        rep.results.extend(r)

    if "picture" in want:
        add(picture.run(meta, prof, opts))
    if "sound" in want:
        add(sound.run(meta, prof, opts))
    evs = None
    if "text" in want or ("captions" in want and not opts.get("captions")):
        f, r, evs = text.run(meta, prof, opts)
        if "text" in want:
            add((f, r))
    if "captions" in want:
        if not opts.get("captions") and evs is None:
            rep.results.append(CheckResult("captions", True, "skipped: needs a caption file or the OCR extra", ran=False))
        else:
            add(captions.run(meta, prof, opts, ocr_events=evs))
    rep.seconds = time.time() - t0
    return rep
