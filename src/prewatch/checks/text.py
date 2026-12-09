"""On-screen text: text cut at the frame edge, text under the platform's UI, text too short to read.

Text is found with OCR on sampled frames (RapidOCR, Apache-2.0, ONNX Runtime, CPU). A finding is only
raised for text that has settled (seen in at least two samples at about the same place), so text that is
sliding in or out does not trip the edge check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import media
from ..findings import CheckResult, Finding

_engine = None


def available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


@dataclass
class Box:
    text: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return max(self.x1 - self.x0, 0) * max(self.y1 - self.y0, 0)


@dataclass
class TextEvent:
    """One piece of text and how long it stayed on screen."""
    key: str
    text: str
    start: float
    end: float
    boxes: list = field(default_factory=list)   # (t, Box) in source pixels
    seen: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def box_at_most_seen(self) -> Box:
        return max(self.boxes, key=lambda tb: tb[1].score)[1]


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", "", s.lower())


def read_frames(meta: media.Meta, fps: float, max_side: int = 1280, min_score: float = 0.6):
    """OCR every sampled frame. Returns [(t, [Box in source pixels])]."""
    scale = min(1.0, max_side / max(meta.width, meta.height))
    w, h = int(meta.width * scale) // 2 * 2, int(meta.height * scale) // 2 * 2
    sx, sy = meta.width / w, meta.height / h
    eng = _ocr()
    out = []
    for t, frame in media.frames(meta.path, fps, w, h):
        res, _ = eng(frame)
        boxes = []
        for pts, txt, score in res or []:
            score = float(score)
            if score < min_score or not txt.strip():
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            boxes.append(Box(txt.strip(), score, min(xs) * sx, min(ys) * sy, max(xs) * sx, max(ys) * sy))
        out.append((t, boxes))
    return out


def events(samples, fps: float, gap: int = 1) -> list[TextEvent]:
    """Join the same text across consecutive samples into events (allowing `gap` missed samples)."""
    step = 1.0 / fps
    active: dict[str, TextEvent] = {}
    done: list[TextEvent] = []
    last_seen: dict[str, float] = {}
    for t, boxes in samples:
        here = set()
        for b in boxes:
            k = _norm(b.text)
            if len(k) < 2:
                continue
            here.add(k)
            ev = active.get(k)
            if ev is None:
                ev = active[k] = TextEvent(k, b.text, t, t + step)
            ev.end = t + step
            ev.seen += 1
            ev.boxes.append((t, b))
            last_seen[k] = t
        for k in list(active):
            if k not in here and t - last_seen[k] > gap * step + 1e-6:
                done.append(active.pop(k))
    done.extend(active.values())
    return sorted(done, key=lambda e: e.start)


def run(meta: media.Meta, profile, opts: dict, samples=None):
    if samples is None:
        if not available():
            return ([], [CheckResult("text", True, "skipped: pip install 'prewatch[ocr]' to check on-screen text",
                                     ran=False)], [])
        fps = opts.get("text_fps") or (2.0 if meta.duration <= 180 else 1.0)
        samples = read_frames(meta, fps)
    else:
        fps = opts.get("text_fps", 2.0)
    evs = events(samples, fps)
    findings: list[Finding] = []
    findings += _edge_and_zone(evs, meta, profile)
    findings += _reading_time(evs, opts)
    n_ev = len(evs)
    results = [
        CheckResult("text_clipped", not any(f.check == "text_clipped" for f in findings),
                    f"{sum(f.check == 'text_clipped' for f in findings)} cut-off text found in {n_ev} text events"),
        CheckResult("safe_zone", not any(f.check == "safe_zone" and f.severity == "error" for f in findings),
                    f"{sum(f.check == 'safe_zone' for f in findings)} text events under the {profile.label} UI"
                    if profile.has_ui_zones else "no platform UI zones for this profile"),
        CheckResult("reading_time", True, f"{sum(f.check == 'reading_time' for f in findings)} text events too short to read"),
    ]
    return findings, results, evs


def _edge_and_zone(evs, meta, profile) -> list[Finding]:
    W, H = meta.width, meta.height
    em = profile.edge_margin
    sx0, sy0, sx1, sy1 = profile.safe_rect(W, H)
    out = []
    for ev in evs:
        settled = [(t, b) for t, b in ev.boxes]
        if ev.seen < 2:
            continue
        # Edge: the settled box sits on the frame border (left/right/top/bottom).
        edge_hits = []
        for t, b in settled:
            sides = [s for s, hit in (("left", b.x0 <= W * em), ("right", b.x1 >= W * (1 - em)),
                                      ("top", b.y0 <= H * em), ("bottom", b.y1 >= H * (1 - em))) if hit]
            if sides:
                edge_hits.append((t, b, sides))
        if len(edge_hits) >= 2:
            t, b, sides = edge_hits[len(edge_hits) // 2]
            out.append(Finding("text_clipped", "error",
                               f"text “{_short(ev.text)}” touches the {'/'.join(sides)} edge of the frame and may be cut off",
                               edge_hits[0][0], edge_hits[-1][0], box=_rect(b), confidence=min(1.0, b.score),
                               data={"text": ev.text, "sides": sides}))
            continue
        if not profile.has_ui_zones:
            continue
        # Safe zone: most of the box lies under the platform's UI.
        zone_hits = []
        for t, b in settled:
            inside = _overlap(b, (sx0, sy0, sx1, sy1)) / max(b.area, 1)
            if inside < 0.7:
                zone_hits.append((t, b, 1 - inside))
        if len(zone_hits) >= max(2, ev.seen // 2):
            t, b, frac = max(zone_hits, key=lambda z: z[2])
            where = _which_ui(b, (sx0, sy0, sx1, sy1))
            sev = "error" if frac >= 0.5 else "warn"
            out.append(Finding("safe_zone", sev,
                               f"text “{_short(ev.text)}” sits under the {profile.label} {where} "
                               f"({frac:.0%} of it covered)",
                               zone_hits[0][0], zone_hits[-1][0], box=_rect(b), confidence=min(1.0, b.score),
                               data={"text": ev.text, "covered": round(frac, 2), "ui": where}))
    return out


def _reading_time(evs, opts) -> list[Finding]:
    """Text must stay up long enough to read. Subtitle style guides use about 17 characters per second
    for adults (some allow 20); we flag text shown for under 75% of that time, with a 1 s floor."""
    cps = opts.get("read_cps", 17.0)
    out = []
    for ev in evs:
        words = len(ev.text.split())
        chars = len(ev.text)
        if words < 3:
            continue
        need = max(1.0, chars / cps)
        if ev.duration + 1e-6 < need * 0.75:
            out.append(Finding("reading_time", "warn",
                               f"\u201c{_short(ev.text)}\u201d is on screen about {ev.duration:.1f} s; "
                               f"{chars} characters need about {need:.1f} s to read",
                               ev.start, ev.end, box=_rect(ev.box_at_most_seen()), confidence=0.7,
                               data={"text": ev.text, "chars": chars, "needed_s": round(need, 2)}))
    return out


def _overlap(b: Box, r) -> float:
    x0, y0, x1, y1 = max(b.x0, r[0]), max(b.y0, r[1]), min(b.x1, r[2]), min(b.y1, r[3])
    return max(x1 - x0, 0) * max(y1 - y0, 0)


def _which_ui(b: Box, r) -> str:
    parts = []
    if b.y1 > r[3]:
        parts.append("bottom caption/title area")
    if b.x1 > r[2]:
        parts.append("right-side buttons")
    if b.y0 < r[1]:
        parts.append("top bar")
    if b.x0 < r[0]:
        parts.append("left edge")
    return " and ".join(parts) or "UI"


def _rect(b: Box) -> list:
    return [round(b.x0), round(b.y0), round(b.x1), round(b.y1)]


def _short(s: str, n: int = 40) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def caption_events(evs: list[TextEvent], meta: media.Meta) -> list[TextEvent]:
    """Text events that look like burned-in captions: lower part of frame, short-lived, horizontally centred."""
    out = []
    for ev in evs:
        b = ev.box_at_most_seen()
        cx = (b.x0 + b.x1) / 2 / meta.width
        cy = (b.y0 + b.y1) / 2 / meta.height
        if 0.3 < cx < 0.7 and cy > 0.45 and ev.duration < 8:
            out.append(ev)
    return out

