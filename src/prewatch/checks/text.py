"""On-screen text: text cut at the frame edge, text under the platform's UI, text too short to read.

Text is found with OCR on sampled frames (RapidOCR, Apache-2.0, ONNX Runtime, CPU). A finding is only
raised for text that has settled (seen in at least two samples at about the same place), so text that is
sliding in or out does not trip the edge check.
"""
from __future__ import annotations

import math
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
    angle: float = 0.0          # degrees from horizontal; overlay text is level, text in a scene often is not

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
            ang = math.degrees(math.atan2((pts[1][1] - pts[0][1]) * sy, (pts[1][0] - pts[0][0]) * sx))
            boxes.append(Box(txt.strip(), score, min(xs) * sx, min(ys) * sy, max(xs) * sx, max(ys) * sy, ang))
        out.append((t, boxes))
    return out


def events(samples, fps: float, gap: int = 2) -> list[TextEvent]:
    """Join the same text across samples into events. OCR reads one line slightly differently from frame to
    frame ("..." vs "..", "AI" vs "Al"), so a line joins an open event when the text is nearly the same and the
    box is in about the same place. Up to `gap` missed samples are bridged."""
    import difflib
    step = 1.0 / fps
    active: list[TextEvent] = []
    done: list[TextEvent] = []
    for t, boxes in samples:
        used = set()
        for b in boxes:
            k = _norm(b.text)
            if len(k) < 2:
                continue
            best, best_r = None, 0.0
            for i, ev in enumerate(active):
                if i in used:
                    continue
                last = ev.boxes[-1][1]
                near = abs(last.y0 - b.y0) < max(last.y1 - last.y0, b.y1 - b.y0) and \
                    abs((last.x0 + last.x1) - (b.x0 + b.x1)) / 2 < 0.25 * max(last.x1 - last.x0, b.x1 - b.x0, 1)
                if not near:
                    continue
                r = 1.0 if ev.key == k else difflib.SequenceMatcher(a=ev.key, b=k, autojunk=False).ratio()
                if r > best_r:
                    best, best_r = i, r
            if best is not None and best_r >= 0.85:
                ev = active[best]
                if b.score > ev.box_at_most_seen().score:
                    ev.text = b.text
            else:
                ev = TextEvent(k, b.text, t, t + step)
                active.append(ev)
                best = len(active) - 1
            used.add(best)
            ev.end = t + step
            ev.seen += 1
            ev.boxes.append((t, b))
        still = []
        for ev in active:
            (still if t - ev.boxes[-1][0] <= gap * step + 1e-6 else done).append(ev)
        active = still
    done.extend(active)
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
    findings += _reading_time(evs, opts, fps, meta)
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
    zones = profile.ui_rects(W, H)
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
        # Overlay text (titles, captions, labels) is level and holds still; text that is part of the scene
        # (a sign in footage, words on a 3D prop) is often tilted or moves with the camera. Only the first kind
        # is a layout mistake, so tilted or moving text is not reported as cut off.
        edge_hits = [(t, b, sd) for t, b, sd in edge_hits if abs(b.angle) <= 3.0]
        if len(edge_hits) >= 2:
            xs0 = [b.x0 for _, b, _ in edge_hits]
            xs1 = [b.x1 for _, b, _ in edge_hits]
            ys0 = [b.y0 for _, b, _ in edge_hits]
            moving = max(max(v) - min(v) for v in (xs0, xs1, ys0)) > 0.02 * max(W, H)
        if len(edge_hits) >= 2 and not moving:
            t, b, sides = edge_hits[len(edge_hits) // 2]
            out.append(Finding("text_clipped", "error",
                               f"text “{_short(ev.text)}” touches the {'/'.join(sides)} edge of the frame and may be cut off",
                               edge_hits[0][0], edge_hits[-1][0], box=_rect(b), confidence=min(1.0, b.score),
                               data={"text": ev.text, "sides": sides}))
            continue
        if not profile.has_ui_zones:
            continue
        # Safe zone: a good part of the box lies under the platform's buttons or text.
        zone_hits = []
        for t, b in settled:
            frac, names = _covered(b, zones)
            if frac >= 0.3:
                zone_hits.append((t, b, frac, names))
        if len(zone_hits) >= max(2, ev.seen // 2):
            t, b, frac, names = max(zone_hits, key=lambda z: z[2])
            where = " and ".join(dict.fromkeys(re.sub(r" \(.*\)$", "", n) for n in names))
            tiny = len(re.sub(r"\W", "", ev.text)) <= 2   # a stamp or a single number: worth a look, not a fail
            sev = "error" if frac >= 0.6 and not tiny else "warn"
            out.append(Finding("safe_zone", sev,
                               f"text \u201c{_short(ev.text)}\u201d sits under the {profile.label} {where} "
                               f"({frac:.0%} of it covered)",
                               zone_hits[0][0], zone_hits[-1][0], box=_rect(b), confidence=min(1.0, b.score),
                               data={"text": ev.text, "covered": round(frac, 2), "ui": where}))
    return out


def _reading_time(evs, opts, fps: float = 2.0, meta=None) -> list[Finding]:
    """Text must stay up long enough to read. Subtitle style guides use about 17 characters per second
    for adults (some allow 20); we flag text shown for under 75% of that time, with a 1 s floor."""
    cps = opts.get("read_cps", 17.0)
    out = []
    for ev in evs:
        words = len(ev.text.split())
        chars = len(ev.text)
        if words < 3 or (ev.seen < 2 and words < 5):
            continue  # one sample of a short line is usually a frame of an animation, not a flash
        b = ev.box_at_most_seen()
        if meta is not None and (b.y1 - b.y0) < 0.02 * meta.height:
            continue  # small source and credit lines are there to be glanced at, not read in full
        need = max(1.0, chars / cps)
        longest = ev.duration + 1.0 / fps     # sampling can miss up to one interval at the start
        if longest + 1e-6 < need * 0.75:
            out.append(Finding("reading_time", "warn",
                               f"\u201c{_short(ev.text)}\u201d is on screen about {ev.duration:.1f} s; "
                               f"{chars} characters need about {need:.1f} s to read",
                               ev.start, ev.end, box=_rect(ev.box_at_most_seen()), confidence=0.7,
                               data={"text": ev.text, "chars": chars, "needed_s": round(need, 2)}))
    return out


def _covered(b: Box, zones) -> tuple[float, list[str]]:
    """Fraction of the box under any UI rectangle (sampled on a 24x8 grid), and which rectangles."""
    hit, names = 0, []
    n = 0
    for gy in range(8):
        y = b.y0 + (gy + 0.5) * (b.y1 - b.y0) / 8
        for gx in range(24):
            x = b.x0 + (gx + 0.5) * (b.x1 - b.x0) / 24
            n += 1
            for name, (x0, y0, x1, y1) in zones:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    hit += 1
                    if name not in names:
                        names.append(name)
                    break
    return hit / max(n, 1), names


def _rect(b: Box) -> list:
    return [round(b.x0), round(b.y0), round(b.x1), round(b.y1)]


def _short(s: str, n: int = 40) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def caption_events(evs: list[TextEvent], meta: media.Meta) -> list[TextEvent]:
    """Burned-in captions: text in the middle-to-lower frame, horizontally centred, on screen under 8 s.
    Lines shown together (a two-line caption block) are merged into one cue, top line first."""
    cands = []
    for ev in evs:
        b = ev.box_at_most_seen()
        cx = (b.x0 + b.x1) / 2 / meta.width
        cy = (b.y0 + b.y1) / 2 / meta.height
        if 0.3 < cx < 0.7 and cy > 0.45 and ev.duration < 8:
            cands.append(ev)
    cands.sort(key=lambda e: (e.start, e.box_at_most_seen().y0))
    merged: list[TextEvent] = []
    for ev in cands:
        b = ev.box_at_most_seen()
        for m in merged:
            mb = m.box_at_most_seen()
            same_time = abs(m.start - ev.start) <= 0.5 and abs(m.end - ev.end) <= 0.6
            stacked = abs(b.y0 - mb.y1) < 1.5 * (b.y1 - b.y0) or abs(mb.y0 - b.y1) < 1.5 * (b.y1 - b.y0)
            if same_time and stacked:
                top_first = mb.y0 <= b.y0
                m.text = f"{m.text} {ev.text}" if top_first else f"{ev.text} {m.text}"
                m.start, m.end = min(m.start, ev.start), max(m.end, ev.end)
                break
        else:
            merged.append(TextEvent(ev.key, ev.text, ev.start, ev.end, list(ev.boxes), ev.seen))
    return merged
