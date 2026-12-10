"""Sound checks: loudness and true peak against the platform, sudden jumps, dead air, clipping,
and words cut at the very start or end of the file."""
from __future__ import annotations

import re

import numpy as np

from .. import media
from ..findings import CheckResult, Finding

_FRAME = re.compile(r"t: ([\d.]+)\s+TARGET:[-\d.]+ LUFS\s+M:\s*([-\d.]+) S:\s*([-\d.]+)")
_I = re.compile(r"I:\s+([-\d.]+) LUFS")
_LRA = re.compile(r"LRA:\s+([-\d.]+) LU")
_TP = re.compile(r"Peak:\s+([-\d.]+) dBFS")
_SIL_S = re.compile(r"silence_start: ([-\d.]+)")
_SIL_E = re.compile(r"silence_end: ([-\d.]+) \| silence_duration: ([\d.]+)")


def run(meta: media.Meta, profile, opts: dict) -> tuple[list[Finding], list[CheckResult]]:
    if not meta.has_audio:
        return ([Finding("audio", "warn", "no audio track")],
                [CheckResult("loudness", True, "no audio track", ran=False)])
    dead_air = opts.get("dead_air_seconds", 1.5)
    log = media.filter_log(meta.path, [
        "-v", "verbose", "-vn", "-af",
        f"ebur128=peak=true:framelog=verbose,silencedetect=n=-45dB:d={dead_air}",
    ])
    findings: list[Finding] = []
    results: list[CheckResult] = []

    integrated = _last_float(_I, log)
    lra = _last_float(_LRA, log)
    tp = _last_float(_TP, log)
    frames = [(float(t), float(m), float(s)) for t, m, s in _FRAME.findall(log)]

    f, r = _loudness(integrated, tp, lra, profile, meta)
    findings += f
    results.append(r)
    findings += _jumps(frames, integrated)
    findings += _dead_air(log, meta, profile)

    try:
        wav = media.audio(meta.path, sr=16000)
    except media.MediaError:
        wav = np.zeros(0, dtype=np.float32)
    findings += _clipping(meta)
    findings += _edges(wav, 16000, meta)
    results.append(CheckResult("sound_events", not any(x.severity == "error" for x in findings if x.check != "loudness"),
                               f"{sum(1 for x in findings if x.check != 'loudness')} sound findings"))
    return findings, results


def _last_float(rx, text):
    m = rx.findall(text)
    return float(m[-1]) if m else None


def _loudness(I, tp, lra, profile, meta):
    L = profile.loudness
    target, tol, tp_max = L["target"], L["tolerance"], L["true_peak_max"]
    measured = {"integrated_lufs": I, "true_peak_dbtp": tp, "lra_lu": lra, "target_lufs": target}
    out = []
    if I is None or I < -70:
        out.append(Finding("loudness", "error", "audio track is silent", data=measured))
        return out, CheckResult("loudness", False, "silent", measured=measured)
    if abs(I - target) > tol:
        quieter = I < target
        # Platforms turn loud audio down but rarely turn quiet audio up, so too quiet is the real problem.
        sev = "error" if quieter and (target - I) > 2 * tol else "warn"
        word = "quieter" if quieter else "louder"
        out.append(Finding("loudness", sev,
                           f"integrated loudness {I:.1f} LUFS is {abs(I - target):.1f} LU {word} than the "
                           f"{profile.label} target of {target:g} LUFS", data=measured))
    if tp is not None and tp > tp_max:
        out.append(Finding("loudness", "warn" if tp <= 0 else "error",
                           f"true peak {tp:.1f} dBTP is above {tp_max:g} dBTP; it may distort after the platform re-encodes",
                           data=measured))
    ok = not out
    summary = f"{I:.1f} LUFS, true peak {tp:.1f} dBTP" if tp is not None else f"{I:.1f} LUFS"
    return out, CheckResult("loudness", ok, summary, measured=measured)


def _jumps(frames, integrated):
    """Sudden loud moments: momentary loudness well above both the programme level and the last 3 s."""
    if not frames or integrated is None:
        return []
    t = np.array([f[0] for f in frames])
    M = np.array([f[1] for f in frames])
    out, last = [], -10.0
    for i in range(1, len(M)):
        prev = M[max(0, i - 30):i]                      # previous 3 s (100 ms frames)
        live = prev[prev > -70]
        base = max(integrated, float(np.percentile(live, 75)) if live.size else integrated)
        if M[i] > base + 8 and t[i] - last > 3:
            out.append(Finding("volume_jump", "warn",
                               f"sudden loud moment: {M[i] - integrated:.0f} LU above the video's level",
                               max(t[i] - 0.4, 0), t[i], data={"momentary_lufs": round(float(M[i]), 1)}))
            last = t[i]
    return out


def _dead_air(log, meta, profile):
    starts = [float(x) for x in _SIL_S.findall(log)]
    ends = [(float(a), float(b)) for a, b in _SIL_E.findall(log)]
    out = []
    for i, s in enumerate(starts):
        e, d = ends[i] if i < len(ends) else (meta.duration, meta.duration - s)
        if s <= 0.05 and d > 0.3:
            sev = "warn" if meta.vertical or d > profile.hook_seconds else "info"
            out.append(Finding("dead_air", sev, f"no sound for the first {d:.1f} s", s, e, data={"duration": d}))
        elif e >= meta.duration - 0.1:
            out.append(Finding("dead_air", "info", f"silent last {d:.1f} s", s, e, data={"duration": d}))
        else:
            out.append(Finding("dead_air", "warn", f"silence for {d:.1f} s mid-video", s, e, data={"duration": d}))
    return out


def _clipping(meta):
    """Count samples at digital full scale in the original stream (not resampled)."""
    try:
        x = media.audio(meta.path, sr=meta.sample_rate or 48000, mono=False)
    except media.MediaError:
        return []
    if x.size == 0:
        return []
    hot = np.abs(x) >= 0.9995
    n = int(hot.any(axis=1).sum()) if x.ndim == 2 else int(hot.sum())
    if n < 8:
        return []
    sr = meta.sample_rate or 48000
    first = float(np.argmax(hot.any(axis=1) if x.ndim == 2 else hot)) / sr
    return [Finding("clipping", "warn" if n < 200 else "error", f"{n} clipped audio samples (first at {first:.1f} s)",
                    first, first, data={"samples": n})]


def _edges(wav: np.ndarray, sr: int, meta) -> list[Finding]:
    """A word cut at the start or end: the file begins or ends mid-sound instead of in near-silence."""
    if wav.size < sr:
        return []
    if meta.duration:  # decoders can return a few ms past the container's end; that is not part of the video
        wav = wav[:int(round(meta.duration * sr))]
    peak = float(np.abs(wav).max()) or 1.0
    win = int(0.03 * sr)
    # AAC encoders add up to a frame or two of digital silence at each end (priming and padding);
    # skip that, up to 100 ms, so it does not hide a cut.
    quiet = np.abs(wav) > peak * 10 ** (-80 / 20)
    lim = int(0.1 * sr)
    head = int(np.argmax(quiet[:lim])) if quiet[:lim].any() else 0
    tail = int(np.argmax(quiet[::-1][:lim])) if quiet[::-1][:lim].any() else 0
    body = wav[head:wav.size - tail]
    if body.size < 2 * win:
        return []
    out = []
    # Compare with the video's usual loud level, not its single loudest sample, so one spike cannot hide a cut.
    n = body.size // win
    rms_w = np.sqrt(np.mean(body[:n * win].reshape(n, win) ** 2, axis=1))
    live = rms_w[rms_w > peak * 10 ** (-60 / 20)]
    ref = float(np.percentile(live, 90)) if live.size else peak
    for where, seg, t in (("starts", body[:win], 0.0), ("ends", body[-win:], meta.duration)):
        rms = float(np.sqrt(np.mean(seg ** 2)))
        rel_db = 20 * np.log10(max(rms, 1e-9) / ref)
        if rel_db > -20:
            # Shorts and Reels loop, and starting on full-volume music is a common hook, so on vertical video
            # this is a note, not a warning.
            sev = "info" if meta.vertical or where == "starts" else "warn"
            out.append(Finding("audio_edge", sev,
                               f"audio {where} mid-sound ({rel_db:.0f} dB re the usual level in the {'first' if where == 'starts' else 'last'} 30 ms): "
                               "a word or note may be cut", t, t, data={"edge_db": round(rel_db, 1)}))
    return out
