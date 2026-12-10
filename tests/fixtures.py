"""Build test videos with planted mistakes, so every check has a ground truth.

    python tests/fixtures.py OUT_DIR

bad_short.mp4 (1080x1920, 14 s) has, on purpose:
  0.0-0.6 s  black opening
  2.0-6.0 s  "SUBSCRIBE NOW" running off the right edge
  2.0-9.0 s  "Link in bio for the full guide" under the bottom UI
  3.0-3.6 s  a 10-word line flashed for 0.6 s
  7.0-9.5 s  frozen picture
  captions   one wrong word ("rest" for "test"), one caption 1 s late
  sound      speech about 10 LU too quiet, a loud beep at 11 s, audio cut mid-tone at the end
good_short.mp4 is the same picture without the mistakes, for false-positive checks.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
]

SPEECH = [  # (start, text spoken, caption shown, caption start, caption end)
    (1.0, "Welcome back to the channel.", "Welcome back to the channel.", 1.0, 3.0),
    (4.0, "Today we test the video checker.", "Today we rest the video checker.", 4.0, 6.5),
    (8.0, "Every mistake gets a timestamp.", "Every mistake gets a timestamp.", 9.0, 11.0),
]


def font() -> str:
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return f
    raise SystemExit("no bold TTF font found; edit FONT_CANDIDATES")


def _ffmpeg() -> str:
    """An ffmpeg with drawtext (libfreetype). Homebrew's default build lacks it; ffmpeg-full has it."""
    for c in (os.environ.get("FIXTURE_FFMPEG"), "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg", shutil.which("ffmpeg")):
        if c and os.path.exists(c):
            r = subprocess.run([c, "-hide_banner", "-filters"], capture_output=True, text=True)
            if " drawtext " in r.stdout:
                return c
    raise SystemExit("need an ffmpeg built with drawtext (libfreetype); set FIXTURE_FFMPEG")


FFMPEG = None


def ff(*args):
    global FFMPEG
    FFMPEG = FFMPEG or _ffmpeg()
    subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)


def tts(text: str, out: str):
    """Speech: macOS `say`, else espeak-ng."""
    if shutil.which("say"):
        aiff = out + ".aiff"
        subprocess.run(["say", "-o", aiff, text], check=True)
        ff("-i", aiff, "-ar", "48000", "-ac", "1", out)
        os.remove(aiff)
    elif shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", "-w", out, text], check=True)
    else:
        raise SystemExit("need macOS `say` or espeak-ng for speech")


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’")


def draw(text, x, y, size, t0, t1, box=False):
    b = ":box=1:boxcolor=black@0.55:boxborderw=18" if box else ""
    return (f"drawtext=fontfile='{font()}':text='{esc(text)}':x={x}:y={y}:fontsize={size}:fontcolor=white"
            f":borderw=4:bordercolor=black{b}:enable='between(t,{t0},{t1})'")


def build(out_dir: str, bad: bool):
    os.makedirs(out_dir, exist_ok=True)
    D, W, H = 14.0, 1080, 1920
    name = "bad_short" if bad else "good_short"
    work = os.path.join(out_dir, "_work")
    os.makedirs(work, exist_ok=True)

    # --- speech track
    parts = []
    for i, (t, said, *_) in enumerate(SPEECH):
        p = os.path.join(work, f"s{i}.wav")
        tts(said, p)
        parts.append((t, p))
    inputs, mix = [], []
    for i, (t, p) in enumerate(parts):
        inputs += ["-i", p]
        mix.append(f"[{i}]adelay={int(t * 1000)}|{int(t * 1000)}[d{i}]")
    n = len(parts)
    vol = 0.12 if bad else 1.0
    amix = ";".join(mix) + ";" + "".join(f"[d{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0,volume={vol}"
    if bad:  # a loud beep at 11 s, and a tone that runs to the very last sample
        amix += f",apad=whole_dur={D}[sp];sine=f=1000:d=0.3,volume=2,adelay=11000|11000,apad=whole_dur={D}[bp];" \
                f"sine=f=220:d=1.5,volume=0.8,adelay={int((D - 1.5) * 1000)}|{int((D - 1.5) * 1000)},apad=whole_dur={D}[tl];" \
                "[sp][bp][tl]amix=inputs=3:normalize=0[a]"
    else:  # a quiet music-like bed under the voice, as real videos have, and a clean fade-out
        amix += f",apad=whole_dur={D}[sp];anoisesrc=c=pink:a=0.02:d={D}:r=48000[bed];" \
                f"[sp][bed]amix=inputs=2:normalize=0,afade=t=out:st={D - 0.3}:d=0.3[a]"
    speech = os.path.join(work, f"{name}.wav")
    ff(*inputs, "-filter_complex", amix, "-map", "[a]", "-t", str(D), "-ar", "48000", "-ac", "2", speech)
    if not bad:
        ff("-i", speech, "-af", "loudnorm=I=-14:TP=-1.5", "-ar", "48000", speech + ".n.wav")
        os.replace(speech + ".n.wav", speech)

    # --- picture: moving background, optional black open and freeze
    v = [f"color=c=0x1b2a4a:s={W}x{H}:d={D}:r=30[bg]",
         f"testsrc2=s=600x600:d={D}:r=30[ts]",
         "[bg][ts]overlay=x=(W-w)/2+200*sin(t):y=380[base]"]
    chain = "[base]"
    texts = [draw("Watch before you post", "(w-text_w)/2", 220, 72, 0, D)]   # inside the safe area
    if bad:
        texts += [draw("SUBSCRIBE NOW", "w-text_w+140", 900, 96, 2, 6),
                  draw("Link in bio for the full guide", "(w-text_w)/2", 1720, 56, 2, 9),
                  draw("These ten tips will change how you edit videos forever", "(w-text_w)/2", 760, 40, 3, 3.6)]
    for (_t, _s, cap, c0, c1) in SPEECH:
        shown = cap if bad else _s
        if not bad:
            c0 = _t
            c1 = _t + 2.4
        texts.append(draw(shown, "(w-text_w)/2", 1180, 54, c0, c1, box=True))
    v.append(chain + ",".join(texts) + "[txt]")
    last = "[txt]"
    if bad:
        v.append(f"{last}split=3[p0][p1][p2];"
                 "[p0]trim=0:7,setpts=PTS-STARTPTS[a0];"
                 "[p1]trim=7:7.04,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=2.5[a1];"
                 "[p2]trim=9.5:14,setpts=PTS-STARTPTS[a2];"
                 "[a0][a1][a2]concat=n=3:v=1:a=0,"
                 "drawbox=enable='lt(t,0.6)':c=black:t=fill[v]")
    else:
        v.append(f"{last}null[v]")
    out = os.path.join(out_dir, f"{name}.mp4")
    ff("-i", speech, "-filter_complex", ";".join(v), "-map", "[v]", "-map", "0:a", "-t", str(D),
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "192k", out)

    # caption files: the bad one carries the same mistakes as the burned-in captions
    srt = os.path.join(out_dir, f"{name}.srt")
    with open(srt, "w") as fh:
        for i, (t, said, cap, c0, c1) in enumerate(SPEECH, 1):
            text, a, b = (cap, c0, c1) if bad else (said, t, t + 2.4)
            fh.write(f"{i}\n{_srt(a)} --> {_srt(b)}\n{text}\n\n")
    shutil.rmtree(work)
    return out


def _srt(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fixtures")
    for bad in (True, False):
        print(build(d, bad))
