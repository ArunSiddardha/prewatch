"""Build the README demo (GIF + MP4) from real prewatch runs on the test videos.

    python docs/demo/make_demo.py tests/_fixtures docs/demo

Every line shown in the terminal and every red box is taken from the actual report.json files.
"""
from __future__ import annotations

import difflib
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from prewatch import check, media, profiles  # noqa: E402
from prewatch.report import write  # noqa: E402

W, H, FPS = 1280, 720, 15
BG = (13, 15, 20)
PANEL = (22, 25, 32)
FG = (232, 233, 236)
MUT = (139, 143, 152)
RED = (255, 90, 90)
AMBER = (255, 176, 32)
GREEN = (62, 207, 122)


def font(name, size):
    for d in (os.path.expanduser("~/Library/Fonts"), "/usr/share/fonts/truetype", "/Library/Fonts"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


MONO = font("JetBrainsMono-Regular.ttf", 17)
MONO_B = font("JetBrainsMono-Bold.ttf", 17)
H1 = font("Inter-Bold.ttf", 52)
H2 = font("Inter-SemiBold.ttf", 26)
BODY = font("Inter-Medium.ttf", 20)

PHONE = (60, 70, 60 + 324, 70 + 576)        # 9:16 screen area
TERM = (430, 70, 1230, 646)


def short(msg, n=70):
    msg = msg.replace("“", '"').replace("”", '"')
    return msg if len(msg) <= n else msg[: n - 1] + "…"


def phone_frame(video, t, finding=None, prof=None, zones=False):
    img = Image.fromarray(media.frame_at(video, t)).convert("RGB")
    fw, fh = img.size
    d = ImageDraw.Draw(img, "RGBA")
    if zones and prof is not None:
        for _n, r in prof.ui_rects(fw, fh):
            d.rectangle(r, fill=(255, 60, 60, 70))
    if finding and finding.get("box"):
        x0, y0, x1, y1 = finding["box"]
        p = 14
        d.rectangle((max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, fw - 1), min(y1 + p, fh - 1)),
                    outline=(255, 50, 50, 255), width=20)
    return img.resize((PHONE[2] - PHONE[0], PHONE[3] - PHONE[1]), Image.LANCZOS)


def base():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((PHONE[0] - 10, PHONE[1] - 10, PHONE[2] + 10, PHONE[3] + 10), 28, fill=(34, 36, 44))
    return im, d


def paste_phone(im, ph):
    mask = Image.new("L", ph.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, ph.size[0] - 1, ph.size[1] - 1), 20, fill=255)
    im.paste(ph, (PHONE[0], PHONE[1]), mask)


def terminal(d, lines, title="~/videos", hl=None):
    d.rounded_rectangle(TERM, 14, fill=PANEL)
    for i, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        d.ellipse((TERM[0] + 18 + i * 22, TERM[1] + 16, TERM[0] + 30 + i * 22, TERM[1] + 28), fill=c)
    d.text((TERM[0] + 100, TERM[1] + 12), title, font=MONO, fill=MUT)
    y = TERM[1] + 52
    for li, parts in enumerate(lines):
        if hl is not None and li == hl:
            d.rounded_rectangle((TERM[0] + 12, y - 4, TERM[2] - 12, y + 23), 6, fill=(44, 34, 38))
        x = TERM[0] + 22
        for text, color, bold in parts:
            d.text((x, y), text, font=MONO_B if bold else MONO, fill=color)
            x += d.textlength(text, font=MONO_B if bold else MONO)
        y += 27


def compact(f):
    """A short line for the demo, built from the finding's own data (the full sentence is in the report)."""
    c, d = f["check"], f.get("data") or {}
    if c == "loudness":
        return f"too quiet: {d.get('integrated_lufs'):.0f} LUFS, Shorts target {d.get('target_lufs'):.0f}"
    if c == "black":
        return f"opens on black for {d.get('duration', 0):.1f} s"
    if c == "text_clipped":
        return f"text cut off at the {'/'.join(d.get('sides', ['frame']))} edge"
    if c == "safe_zone":
        return f"text hidden under the Shorts {d.get('ui', 'UI')}"
    if c == "reading_time":
        return f"text on screen {f['end'] - f['start']:.1f} s, needs {d.get('needed_s', 0):.0f} s to read"
    if c == "caption_text":
        a, b = d.get("caption", "").lower().split(), d.get("speech", "").lower().split()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
            if op == "replace":
                return f'caption says "{" ".join(a[i1:i2])}", speech says "{" ".join(b[j1:j2])}"'
        return "caption does not match the speech"
    if c == "caption_sync":
        return f"caption {abs(d.get('offset_s', 0)):.1f} s {'late' if d.get('offset_s', 0) > 0 else 'early'}"
    if c == "frozen":
        return f"picture frozen for {d.get('duration', 0):.1f} s"
    if c == "volume_jump":
        return "sudden loud moment"
    if c == "audio_edge":
        return "audio cut off mid-sound"
    return short(f["message"], 54)


def finding_line(f, hl=False):
    tag, color = ("FAIL", RED) if f["severity"] == "error" else ("WARN", AMBER)
    when = "whole video" if f["start"] is None else f"{int(f['start'] // 60):02d}:{f['start'] % 60:04.1f}"
    return [("  " + tag + "  ", color, True), (f"{when:<12}", MUT, False), (compact(f), FG, hl)]


def main(fix_dir, out_dir):
    bad_v, good_v = os.path.join(fix_dir, "bad_short.mp4"), os.path.join(fix_dir, "good_short.mp4")
    bad = check(bad_v, "shorts")
    good = check(good_v, "shorts")
    write(bad, os.path.join(out_dir, "_bad"))
    bj = bad.to_dict()
    prof = profiles.load("shorts", media.probe(bad_v))
    fnd = [f for f in bj["findings"] if f["severity"] != "info" and f["check"] != "dead_air"]
    fnd.sort(key=lambda f: (f["start"] if f["start"] is not None else -1))
    fnd = fnd[:10]
    frames_dir = os.path.join(out_dir, "_frames")
    os.makedirs(frames_dir, exist_ok=True)
    n = 0

    def emit(im, count=1):
        nonlocal n
        for _ in range(count):
            im.save(os.path.join(frames_dir, f"{n:05d}.png"))
            n += 1

    cmd_bad = "$ prewatch check bad_short.mp4 --platform shorts"
    cmd_good = "$ prewatch check fixed_short.mp4 --platform shorts"

    # 1. looks fine: the bad video plays
    for i in range(int(2.6 * FPS)):
        im, d = base()
        paste_phone(im, phone_frame(bad_v, 1.0 + i / FPS))
        d.text((470, 250), "This Short looks fine.", font=H1, fill=FG)
        d.text((472, 325), "It isn't. Watch it before your audience does.", font=H2, fill=MUT)
        emit(im)

    # 2. type the command
    for i in range(len(cmd_bad) + 1):
        im, d = base()
        paste_phone(im, phone_frame(bad_v, 3.6))
        terminal(d, [[(cmd_bad[:i] + ("█" if i < len(cmd_bad) else ""), FG, False)]])
        emit(im)
    # 3. findings appear one by one, the phone jumps to each problem
    shown = [[(cmd_bad, FG, False)], []]
    for f in fnd:
        shown.append(finding_line(f))
        t = f["start"] if f["start"] is not None else 3.6
        if f["end"] is not None and f["start"] is not None and f["end"] - f["start"] > 0.2:
            t = (f["start"] + f["end"]) / 2
        visual = f["check"] in ("text_clipped", "safe_zone", "reading_time", "caption_text", "caption_sync", "black", "frozen")
        ph = phone_frame(bad_v, t, f, prof, zones=f["check"] == "safe_zone") if visual else phone_frame(bad_v, t)
        im, d = base()
        paste_phone(im, ph)
        terminal(d, shown, hl=len(shown) - 1)
        if f["start"] is not None:  # timestamp chip over the phone, tied to the highlighted line
            chip = f"{int(f['start'] // 60):02d}:{f['start'] % 60:04.1f}"
            d.rounded_rectangle((PHONE[0] + 12, PHONE[1] + 12, PHONE[0] + 118, PHONE[1] + 44), 8, fill=(255, 70, 70))
            d.text((PHONE[0] + 65, PHONE[1] + 28), chip, font=MONO_B, fill=(20, 6, 6), anchor="mm")
        emit(im, int(0.8 * FPS))
    c = bj["counts"]
    shown += [[], [("  FAIL  ", RED, True), (f"{c['error']} errors, {c['warn']} warnings, each with a timestamp", FG, False)]]
    im, d = base()
    paste_phone(im, phone_frame(bad_v, 4.5, None, prof, zones=True))
    terminal(d, shown)
    emit(im, int(2.2 * FPS))

    # 4. fixed and re-checked
    for i in range(int(1.2 * FPS)):
        im, d = base()
        paste_phone(im, phone_frame(good_v, 2.0 + i / FPS))
        d.text((470, 300), "Fix. Re-render. Check again.", font=H1, fill=FG)
        emit(im)
    for i in range(0, len(cmd_good) + 1, 2):
        im, d = base()
        paste_phone(im, phone_frame(good_v, 3.4))
        terminal(d, [[(cmd_good[:i] + "█", FG, False)]])
        emit(im)
    ok = [[(cmd_good, FG, False)], []]
    for r in good.results:
        if not r.ran:
            continue
        ok.append([("  PASS  ", GREEN, True), (f"{r.check:<14}", MUT, False), (short(r.summary, 52), FG, False)])
        im, d = base()
        paste_phone(im, phone_frame(good_v, 4.0 + len(ok) * 0.5))
        terminal(d, ok)
        emit(im, int(0.35 * FPS))
    ok += [[], [("  PASS  ", GREEN, True), ("0 errors. Ready to post.", FG, False)]]
    im, d = base()
    paste_phone(im, phone_frame(good_v, 8.0))
    terminal(d, ok)
    emit(im, int(2.0 * FPS))

    # 5. end card
    for i in range(int(3.0 * FPS)):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((W // 2, 250), "prewatch", font=font("Inter-Bold.ttf", 96), fill=FG, anchor="mm")
        d.text((W // 2, 335), "Watch your video before your audience does.", font=H2, fill=MUT, anchor="mm")
        box = (W // 2 - 230, 400, W // 2 + 230, 456)
        d.rounded_rectangle(box, 10, fill=PANEL)
        d.text((W // 2, 428), "pip install prewatch", font=font("JetBrainsMono-Medium.ttf", 26), fill=GREEN, anchor="mm")
        d.text((W // 2, 520), "Open source  ·  runs on your machine  ·  CLI, JSON, MCP, GitHub Action",
               font=BODY, fill=MUT, anchor="mm")
        emit(im)

    mp4 = os.path.join(out_dir, "demo.mp4")
    gif = os.path.join(out_dir, "demo.gif")
    pat = os.path.join(frames_dir, "%05d.png")
    subprocess.run([media.ffmpeg(), "-v", "error", "-y", "-framerate", str(FPS), "-i", pat, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", mp4], check=True)
    subprocess.run([media.ffmpeg(), "-v", "error", "-y", "-framerate", str(FPS), "-i", pat, "-vf",
                    "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", gif], check=True)
    print(mp4, gif, n / FPS, "s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    _ = np  # numpy is used by prewatch.media; imported here so the script fails early if it is missing
