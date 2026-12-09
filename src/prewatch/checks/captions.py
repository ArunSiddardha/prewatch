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

_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
_ORD = {"first": "one", "second": "two", "third": "three", "fifth": "five", "eighth": "eight", "ninth": "nine",
        "twelfth": "twelve"}
_SCALE = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}


def _ord_to_card(w: str) -> str:
    if w in _ORD:
        return _ORD[w]
    if w.endswith("ieth") and w[:-4] + "y" in _TENS:
        return w[:-4] + "y"
    if w.endswith("th") and w[:-2] in _UNITS:
        return w[:-2]
    return w


def _numbers(tokens: list[str]) -> list[str]:
    """Spelled-out English numbers to digits ("thirty six" -> "36", "thirtieth" -> "30"), so a caption that
    writes a number differently from the speech recogniser is not reported as a wrong word."""
    out, cur, total, active = [], 0, 0, False

    def flush():
        nonlocal cur, total, active
        if active:
            out.append(str(total + cur))
        cur, total, active = 0, 0, False

    for raw in tokens:
        w = _ord_to_card(raw)
        if w.isdigit() and len(w) <= 12:
            flush()
            cur, active = int(w), True   # "63 million" and "sixty-three million" end up the same
        elif w in _UNITS:
            cur += _UNITS[w]; active = True
        elif w in _TENS:
            cur += _TENS[w]; active = True
        elif w in _SCALE and active:
            if _SCALE[w] == 100:
                cur *= 100
            else:
                total += cur * _SCALE[w]; cur = 0
        elif w == "and" and active:
            continue
        else:
            flush()
            out.append(raw)
    flush()
    return out


def _tok(s: str, ocr: bool = False, numbers: bool = True) -> list[str]:
    s = s.lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)              # 1,000 -> 1000
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s)         # 30th -> 30
    s = s.replace("%", " percent ")
    toks = [t for t in re.sub(r"[^\w\s']", " ", s).split() if t]
    if numbers:
        toks = _numbers(toks)
    if ocr:  # characters OCR confuses with each other (AI/Al, O/0, I/1/l), mapped the same way on both sides
        toks = [t.translate(str.maketrans("l1|0", "iiio")) for t in toks]
    return toks


def align(cues: list[Cue], words: list[Word], window: float = 3.0, ocr: bool = False):
    """For each cue, find the run of spoken words that best matches it near its time.
    Returns [(cue, matched_words, similarity)]."""
    toks = [_tok(w.text, ocr) for w in words]
    flat = [(i, t) for i, ts in enumerate(toks) for t in ts]
    out = []
    for c in cues:
        ct = _tok(c.text, ocr)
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
    ocr = bool(source) and source.startswith("burned")
    if ocr:  # single words and labels in graphics are not captions
        cues = [c for c in cues if sum(bool(re.search(r"[a-zA-Z]{2,}", w)) for w in c.text.split()) >= 3]
    pairs = align(cues, words, ocr=ocr)
    # Burned-in captions are read from frames sampled at 2 fps and OCR is imperfect, so they get looser timing
    # and never fail a video on their own: they warn. A caption file is exact, so it can fail.
    tol = opts.get("caption_offset_s", 1.0 if ocr else 0.3)
    findings, offsets = [], []
    for c, ws, _ in pairs:
        said = " ".join(w.text for w in ws)
        ratio, changes = compare(c.text, said, ocr) if ws else (0.0, [])
        if ratio < 0.6:
            if not ocr:
                findings.append(Finding("caption_text", "warn",
                                        f"caption \u201c{c.text[:60]}\u201d does not match anything said near {c.start:.1f} s",
                                        c.start, c.end, confidence=0.6, data={"caption": c.text}))
            continue  # burned-in: probably a title or label, not a caption
        swaps = [ch for ch in changes if ch[0] == "replace"]
        gaps = [ch for ch in changes if ch[0] != "replace"]
        if ocr and (ratio < 0.85 or len(swaps) > 2):
            swaps = []  # OCR text that only partly matches is more likely a label or quote card than a caption
        if swaps or (gaps and not ocr):
            parts = [f"{a} \u2192 {b}" for _, a, b in swaps] + \
                    [f"{'extra' if k == 'delete' else 'missing'}: {a or b}" for k, a, b in gaps]
            sev = "warn" if ocr or not swaps else "error"
            findings.append(Finding("caption_text", sev,
                                    f"caption says \u201c{c.text[:60]}\u201d but the speech says \u201c{said[:60]}\u201d "
                                    f"({'; '.join(parts[:3])})",
                                    c.start, c.end, confidence=round(ratio, 2),
                                    data={"caption": c.text, "speech": said, "similarity": round(ratio, 2),
                                          "changes": parts}))
        if ratio < 0.8:
            continue  # timing is only trusted when the words clearly match
        off = c.start - onset(wav, 16000, ws[0])
        offsets.append(off)
        if abs(off) > tol:
            sev = "warn" if ocr or abs(off) <= 2 * tol else "error"
            findings.append(Finding("caption_sync", sev,
                                    f"caption \u201c{c.text[:40]}\u201d shows {abs(off):.2f} s {'late' if off > 0 else 'early'}",
                                    c.start, c.end, confidence=0.8, data={"offset_s": round(off, 3)}))
    measured = {"cues": len(pairs), "source": source}
    if offsets:
        med = median(offsets)
        measured["median_offset_s"] = round(med, 3)
        if abs(med) > (0.6 if ocr else tol) and len(offsets) >= (5 if ocr else 3):
            findings.insert(0, Finding("caption_sync", "warn" if ocr else "error",
                                       f"captions are consistently {abs(med):.2f} s {'late' if med > 0 else 'early'} "
                                       "(often an audio offset in the render, not the captions)",
                                       data={"median_offset_s": round(med, 3)}))
    bad = sum(f.severity == "error" for f in findings)
    return findings, [CheckResult("captions", bad == 0,
                                  f"{len(pairs)} captions from {source}: {bad} errors, {len(findings) - bad} warnings",
                                  measured=measured)]


def compare(cap: str, said: str, ocr: bool = False):
    """Best of comparing with spelled-out numbers turned into digits and without (OCR may merge "not one")."""
    a = _compare(cap, said, ocr, True)
    b = _compare(cap, said, ocr, False)
    return min((a, b), key=lambda r: (len(r[1]), -r[0]))


def _compare(cap: str, said: str, ocr: bool, numbers: bool):
    """Compare caption and speech letters with spaces and apostrophes removed, so OCR's dropped spaces
    ("notone") and possessives do not count. Differences at either end are ignored: they come from where the
    speech span was cut, not from the caption. Returns (similarity, [(op, caption_words, speech_words)])."""
    a_w = [t.replace("'", "") for t in _tok(cap, ocr, numbers)]
    b_w = [t.replace("'", "") for t in _tok(said, ocr, numbers)]
    A, B = "".join(a_w), "".join(b_w)
    if not A or not B:
        return 0.0, []
    a_of = [i for i, w in enumerate(a_w) for _ in w]
    b_of = [i for i, w in enumerate(b_w) for _ in w]
    sm = difflib.SequenceMatcher(a=A, b=B, autojunk=False)
    blocks = [m for m in sm.get_matching_blocks() if m.size]
    if not blocks:
        return 0.0, []
    # similarity over the matched core: from the first to the last matching character on each side
    a0, a1 = blocks[0].a, blocks[-1].a + blocks[-1].size
    b0, b1 = blocks[0].b, blocks[-1].b + blocks[-1].size
    matched = sum(m.size for m in blocks)
    ratio = 2 * matched / max((a1 - a0) + (b1 - b0), 1)
    ratio *= min(1.0, (a1 - a0) / max(len(A) * 0.7, 1))      # most of the caption must be in the core
    changes = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal" or i1 < a0 or i2 > a1 or j1 < b0 or j2 > b1 or i1 == 0 or j1 == 0 \
                or i2 == len(A) or j2 == len(B):
            continue
        cw = " ".join(dict.fromkeys(a_w[k] for k in {a_of[x] for x in range(i1, max(i2, i1 + 1)) if x < len(a_of)}))
        sw = " ".join(dict.fromkeys(b_w[k] for k in {b_of[x] for x in range(j1, max(j2, j1 + 1)) if x < len(b_of)}))
        if op == "replace":
            if cw != sw:
                changes.append(("replace", cw, sw))
        elif op == "delete" and i2 - i1 >= 3:
            changes.append(("delete", " ".join(dict.fromkeys(a_w[a_of[x]] for x in range(i1, i2))), ""))
        elif op == "insert" and j2 - j1 >= 3:
            changes.append(("insert", "", " ".join(dict.fromkeys(b_w[b_of[x]] for x in range(j1, j2)))))
    return ratio, changes
