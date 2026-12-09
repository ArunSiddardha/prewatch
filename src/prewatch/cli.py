"""prewatch command line.

    prewatch check video.mp4                      # auto profile: vertical or youtube
    prewatch check video.mp4 --platform shorts --captions video.srt
    prewatch check video.mp4 --json               # machine-readable on stdout
Exit code: 0 pass, 1 errors found (or warnings with --strict), 2 could not run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser

from . import __version__, media, profiles
from .report import terminal, write
from .run import ALL, check


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="prewatch", description="Open-source video QC: watch your video before your audience does.")
    ap.add_argument("--version", action="version", version=f"prewatch {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    c = sub.add_parser("check", help="check a rendered video")
    c.add_argument("video")
    c.add_argument("-p", "--platform", default="auto", choices=["auto", *profiles.names()],
                   help="platform profile (UI zones, loudness target). auto = vertical for 9:16, youtube otherwise")
    c.add_argument("--captions", help="SRT or VTT file to check against the speech (default: read burned-in captions)")
    c.add_argument("--language", help="spoken language code for the speech check, e.g. en, hi (default: detect)")
    c.add_argument("--whisper-model", default="small", help="faster-whisper model size (tiny, base, small, medium, large-v3)")
    c.add_argument("--only", help=f"comma list of checks to run: {','.join(ALL)}")
    c.add_argument("--skip", help="comma list of checks to skip")
    c.add_argument("-o", "--out", help="folder for report.json and report.html (default: <video>-prewatch/)")
    c.add_argument("--json", action="store_true", help="print the JSON report to stdout instead of text")
    c.add_argument("--open", action="store_true", help="open the HTML report when done")
    c.add_argument("--strict", action="store_true", help="fail on warnings too")
    c.add_argument("--info", action="store_true", help="also print info-level notes")

    sub.add_parser("profiles", help="list platform profiles")

    a = ap.parse_args(argv)
    if a.cmd == "profiles":
        for n in profiles.names():
            print(n)
        return 0
    if a.cmd != "check":
        ap.print_help()
        return 2

    opts = {"captions": a.captions, "language": a.language, "whisper_model": a.whisper_model}
    split = (lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None)
    try:
        rep = check(a.video, a.platform, only=split(a.only), skip=split(a.skip), **opts)
    except (media.MediaError, ValueError) as e:
        print(f"prewatch: {e}", file=sys.stderr)
        return 2

    out = a.out or os.path.splitext(a.video)[0] + "-prewatch"
    paths = write(rep, out)
    if a.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(terminal(rep, show_info=a.info))
        print(f"\n  report: {paths['html']}")
    if a.open:
        webbrowser.open("file://" + os.path.abspath(paths["html"]))
    failed = not rep.passed or (a.strict and rep.counts()["warn"] > 0)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
