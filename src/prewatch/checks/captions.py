"""Captions against the speech: are they on time, and do they say what was said?

Captions come from a subtitle file (SRT/VTT) or, for captions burned into the picture, from the OCR text
events. Speech comes from a local Whisper model (faster-whisper) with word timestamps.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from statistics import median

from .. import media
from ..findings import CheckResult, Finding


@dataclass
class Cue:
    start: float
    end: float
    text: str


@dataclass
class Word:
    start: float
    end: float
    text: str


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


# ---------- caption files ----------

_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _ts(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(f"bad timestamp {s!r}")
    h, mi, se, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(se) + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(path: str) -> list[Cue]:
    raw = open(path, encoding="utf-8-sig", errors="replace").read().replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", raw):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        for i, ln in enumerate(lines):
            if "-->" in ln:
                a, b = ln.split("-->")
                text = " ".join(lines[i + 1:])
                text = re.sub(r"<[^>]+>|\{[^}]+\}", "", text).strip()
                if text:
                    cues.append(Cue(_ts(a), _ts(b.split()[0]), text))
                break
    return cues


# ---------- speech ----------

def transcribe(meta: media.Meta, model: str = "small", language=None) -> list[Word]:
    from faster_whisper import WhisperModel
    wav = media.audio(meta.path, sr=16000)
    m = WhisperModel(model, device="auto", compute_type="int8")
    segs, _ = m.transcribe(wav, language=language, word_timestamps=True, vad_filter=True)
    words = []
    for seg in segs:
        for w in seg.words or []:
            if w.word.strip():
                words.append(Word(float(w.start), float(w.end), w.word.strip()))
    return words


def onset(wav, sr: int, w: Word) -> float:
    """Whisper word starts run early (often 0.2-0.4 s). Snap a word's start to where its sound actually
    rises: the first 10 ms frame between the Whisper start and the word's end that climbs above 40% of the
    way from the local floor to the local peak (in dB). Only ever moves the start later."""
    import numpy as np
    a, b = int(max(w.start - 0.1, 0) * sr), int(max(w.end, w.start + 0.1) * sr)
    seg = wav[a:b]
    hop = sr // 100
    if seg.size < 3 * hop:
        return w.start
    e = np.sqrt(np.convolve(seg ** 2, np.ones(hop) / hop, mode="valid")[::hop] + 1e-12)
    db = 20 * np.log10(e)
    lo, hi = np.percentile(db, 10), db.max()
    if hi - lo < 10:
        return w.start
    i = int(np.argmax(db > lo + 0.4 * (hi - lo)))
    return max(w.start, a / sr + i / 100)


# ---------- comparison ----------

def _tok(s: str) -> list[str]:
    return [t for t in re.sub(r"[^\w\s']", " ", s.lower()).split() if t]


def align(cues: list[Cue], words: list[Word], window: float = 3.0):
    """For each cue, find the run of spoken words that best matches it near its time.
    Returns [(cue, matched_words, similarity)]."""
    toks = [_tok(w.text) for w in words]
    flat = [(i, t) for i, ts in enumerate(toks) for t in ts]
    out = []
    for c in cues:
        ct = _tok(c.text)
        if not ct:
            continue
        near = [(i, t) for i, t in flat if c.start - window <= words[i].start <= c.end + window]
        if not near:
            out.append((c, [], 0.0))
            continue
        best = (0.0, 0, 0)
        n = len(ct)
        for a in range(len(near)):
            for L in range(max(1, n - 2), n + 3):
                seg = [t for _, t in near[a:a + L]]
                if not seg:
                    break
                r = difflib.SequenceMatcher(a=ct, b=seg, autojunk=False).ratio()
                if r > best[0]:
                    best = (r, a, a + L)
        r, a, b = best
        idx = sorted({i for i, _ in near[a:b]})
        out.append((c, [words[i] for i in idx], r))
    return out


def run(meta: media.Meta, profile, opts: dict, ocr_events=None):
    cues: list[Cue] = []
    source = None
    if opts.get("captions"):
        cues, source = parse_subtitles(opts["captions"]), "caption file"
    elif ocr_events:
        from .text import caption_events
        cues = [Cue(e.start, e.end, e.text) for e in caption_events(ocr_events, meta)]
        source = "burned-in captions (OCR)"
    if not cues:
        return [], [CheckResult("captions", True, "no captions found to check", ran=False)]
    if not meta.has_audio:
        return [], [CheckResult("captions", True, "no audio to check captions against", ran=False)]
    if not available():
        return [], [CheckResult("captions", True, "skipped: pip install 'prewatch[asr]' to check captions against speech",
                                ran=False)]

    words = transcribe(meta, model=opts.get("whisper_model", "small"), language=opts.get("language"))
    if not words:
        return [Finding("captions", "warn", f"{len(cues)} captions but no speech was heard")], \
               [CheckResult("captions", False, "no speech found")]

    wav = media.audio(meta.path, sr=16000)
    pairs = align(cues, words)
    ocr = bool(source) and source.startswith("burned")
    # OCR sampling at 2 fps cannot time a caption closer than about half a second.
    tol = opts.get("caption_offset_s", 0.6 if ocr else 0.3)
    findings, offsets = [], []
    for c, ws, sim in pairs:
        if not ws or sim < 0.35:
            if ocr:
                continue  # on-screen text that is not a caption (a title, a label): not our business here
            findings.append(Finding("caption_text", "warn",
                                    f"caption “{c.text[:60]}” does not match anything said near {c.start:.1f} s",
                                    c.start, c.end, confidence=0.6, data={"caption": c.text}))
            continue
        off = c.start - onset(wav, 16000, ws[0])
        offsets.append(off)
        said = " ".join(w.text for w in ws)
        if sim < 0.85:
            diff = _diff(c.text, said)
            findings.append(Finding("caption_text", "error" if sim < 0.6 else "warn",
                                    f"caption says “{c.text[:60]}” but the speech says “{said[:60]}”{diff}",
                                    c.start, c.end, confidence=round(sim, 2),
                                    data={"caption": c.text, "speech": said, "similarity": round(sim, 2)}))
        if abs(off) > tol:
            findings.append(Finding("caption_sync", "error" if abs(off) > 2 * tol else "warn",
                                    f"caption “{c.text[:40]}” shows {abs(off):.2f} s {'late' if off > 0 else 'early'}",
                                    c.start, c.end, confidence=0.8, data={"offset_s": round(off, 3)}))
    measured = {"cues": len(pairs), "source": source}
    if offsets:
        med = median(offsets)
        measured["median_offset_s"] = round(med, 3)
        if abs(med) > tol and len(offsets) >= 3:
            findings.insert(0, Finding("caption_sync", "error",
                                       f"captions are consistently {abs(med):.2f} s {'late' if med > 0 else 'early'} "
                                       "(often an audio offset in the render, not the captions)",
                                       data={"median_offset_s": round(med, 3)}))
    bad = sum(f.severity == "error" for f in findings)
    return findings, [CheckResult("captions", bad == 0,
                                  f"{len(pairs)} captions from {source}: {bad} errors, {len(findings) - bad} warnings",
                                  measured=measured)]


def _diff(cap: str, said: str) -> str:
    a, b = _tok(cap), _tok(said)
    changes = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "replace":
            changes.append(f"{' '.join(a[i1:i2])} → {' '.join(b[j1:j2])}")
        elif op == "delete":
            changes.append(f"extra: {' '.join(a[i1:i2])}")
        elif op == "insert":
            changes.append(f"missing: {' '.join(b[j1:j2])}")
    return f" ({'; '.join(changes[:3])})" if changes else ""
