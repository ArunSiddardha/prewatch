"""Write a report three ways: the terminal, report.json for code and agents, report.html for people
(one evidence thumbnail per finding, with the problem boxed in red and the platform UI zone shaded)."""
from __future__ import annotations

import base64
import html
import io
import json
import os
import sys

from PIL import Image, ImageDraw

from . import media, profiles
from .findings import Report, tc

_C = {"error": "\033[31m", "warn": "\033[33m", "info": "\033[2m", "ok": "\033[32m", "end": "\033[0m", "b": "\033[1m"}
_TAG = {"error": "FAIL", "warn": "WARN", "info": "info"}
# Checks whose evidence is a picture. Sound findings get no thumbnail: a frame proves nothing about audio.
_VISUAL = {"black", "frozen", "first_frame", "text_clipped", "safe_zone", "reading_time", "caption_text", "caption_sync"}


def _c(k, s, color):
    return f"{_C[k]}{s}{_C['end']}" if color else s


def terminal(rep: Report, color=None, show_info=False) -> str:
    color = sys.stdout.isatty() if color is None else color
    m = rep.meta
    lines = [f"{_c('b', 'prewatch', color)}  {os.path.basename(rep.video)}  "
             f"{m['width']}x{m['height']} {m['fps']:g} fps {m['duration']:.1f} s  profile: {rep.profile}", ""]
    for f in sorted(rep.findings, key=lambda f: (f.start if f.start is not None else -1)):
        if f.severity == "info" and not show_info:
            continue
        lines.append(f"  {_c(f.severity, _TAG[f.severity], color)}  {f.when():<13} {f.message}")
    for r in rep.results:
        if not r.ran:
            lines.append(f"  {_c('info', 'skip', color)}  {'':<13} {r.check}: {r.summary}")
        elif r.passed and not any(f.check == r.check and f.severity != "info" for f in rep.findings):
            lines.append(f"  {_c('ok', 'PASS', color)}  {'':<13} {r.check}: {r.summary}")
    c = rep.counts()
    verdict = _c("ok", "PASS", color) if rep.passed else _c("error", "FAIL", color)
    lines += ["", f"  {verdict}  {c['error']} errors, {c['warn']} warnings  ({rep.seconds:.1f} s)"]
    return "\n".join(lines)


def write(rep: Report, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    j = os.path.join(out_dir, "report.json")
    with open(j, "w") as fh:
        json.dump(rep.to_dict(), fh, indent=2)
    h = os.path.join(out_dir, "report.html")
    with open(h, "w") as fh:
        fh.write(_html(rep))
    return {"json": j, "html": h}


def _thumb(rep: Report, f, prof) -> str:
    t = f.start if f.start is not None else 0.0
    if f.start is not None and f.end is not None and f.end - f.start > 0.2:
        t = (f.start + f.end) / 2
    try:
        img = Image.fromarray(media.frame_at(rep.video, t))
    except media.MediaError:
        return ""
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    if prof.has_ui_zones and f.check in ("safe_zone", "text_clipped"):
        x0, y0, x1, y1 = prof.safe_rect(W, H)
        for r in ((0, 0, W, y0), (0, y1, W, H), (0, y0, x0, y1), (x1, y0, W, y1)):
            d.rectangle(r, fill=(255, 60, 60, 55))
        d.rectangle((x0, y0, x1, y1), outline=(80, 220, 120, 200), width=max(2, W // 400))
    if f.box:
        pad = max(4, W // 200)
        x0, y0, x1, y1 = f.box
        d.rectangle((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W - 1), min(y1 + pad, H - 1)),
                    outline=(255, 40, 40, 255), width=max(6, W // 120))
    img.thumbnail((560, 400))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _html(rep: Report) -> str:
    meta = media.probe(rep.video)
    prof = profiles.load(rep.profile, meta)
    c = rep.counts()
    rows = []
    for f in sorted(rep.findings, key=lambda f: (["error", "warn", "info"].index(f.severity),
                                                f.start if f.start is not None else -1)):
        img = _thumb(rep, f, prof) if f.severity != "info" and f.check in _VISUAL else ""
        rows.append(f"""<div class="f {f.severity}">
  <div class="meta"><span class="tag">{_TAG[f.severity]}</span><span class="t">{f.when()}</span><span class="chk">{f.check}</span></div>
  <p>{html.escape(f.message)}</p>{f'<img src="{img}" alt="frame at {f.when()}">' if img else ''}
</div>""")
    def state(r):
        if not r.ran:
            return "skip"
        sev = {f.severity for f in rep.findings if f.check == r.check or f.check.startswith(r.check.split("_")[0])}
        return "bad" if (not r.passed or "error" in sev) else ("warn" if "warn" in sev else "ok")
    checks = "".join(f"<li class='{state(r)}'><b>{r.check}</b> {html.escape(r.summary)}</li>" for r in rep.results)
    verdict = "PASS" if rep.passed else "FAIL"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>prewatch: {html.escape(os.path.basename(rep.video))} {verdict}</title>
<style>
:root{{--bg:#0f1115;--fg:#e8e8ea;--mut:#8b8f98;--err:#ff5a5a;--warn:#ffb020;--ok:#3ecf7a;--card:#171a21}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;margin:0;padding:32px;max-width:1100px}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:var(--mut);margin-bottom:20px}}
.v{{display:inline-block;font-weight:700;padding:2px 10px;border-radius:6px;margin-right:8px}}
.v.PASS{{background:var(--ok);color:#06210f}} .v.FAIL{{background:var(--err);color:#2a0505}}
ul{{list-style:none;padding:0;columns:2;margin:0 0 24px}} li{{padding:2px 0;color:var(--mut)}} li b{{color:var(--fg);margin-right:6px}}
li.ok b::before{{content:"\\2713 ";color:var(--ok)}} li.bad b::before{{content:"\\2717 ";color:var(--err)}} li.skip b::before{{content:"\\2013 "}} li.warn b::before{{content:"! ";color:var(--warn)}}
.grid{{display:grid;align-items:start;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}
.f{{background:var(--card);border-radius:10px;padding:12px 14px;border-left:4px solid var(--mut)}}
.f.error{{border-color:var(--err)}} .f.warn{{border-color:var(--warn)}}
.f .meta{{display:flex;gap:10px;font-size:13px;color:var(--mut)}} .f .tag{{font-weight:700}}
.f.error .tag{{color:var(--err)}} .f.warn .tag{{color:var(--warn)}} .f p{{margin:6px 0 8px}}
.f img{{max-width:100%;max-height:400px;border-radius:6px;display:block;margin:0 auto}} footer{{color:var(--mut);font-size:13px;margin-top:28px}}
</style>
<h1><span class="v {verdict}">{verdict}</span>{html.escape(os.path.basename(rep.video))}</h1>
<div class="sub">{meta.width}x{meta.height} &middot; {meta.fps:g} fps &middot; {meta.duration:.1f} s &middot; profile <b>{prof.label}</b>
&middot; {c['error']} errors, {c['warn']} warnings, {c['info']} notes &middot; checked in {rep.seconds:.1f} s</div>
<ul>{checks}</ul>
<div class="grid">{''.join(rows) or '<p>No findings.</p>'}</div>
<footer>prewatch, open-source video QC. Platform UI zones are approximate ({html.escape(prof.confidence)});
red shading marks where the {html.escape(prof.label)} UI can cover the picture.</footer>
</html>"""


__all__ = ["terminal", "write", "tc"]
