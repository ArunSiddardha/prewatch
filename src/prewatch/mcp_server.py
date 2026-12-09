"""prewatch as an MCP server, so an agent can check a video before it publishes it.

    prewatch-mcp                        # stdio; add it to Claude Code, Claude Desktop, Cursor, ...

Claude Code:  claude mcp add prewatch -- prewatch-mcp
"""
from __future__ import annotations

import os
from typing import Optional

from . import __version__, profiles
from .report import write
from .run import ALL, check

INSTRUCTIONS = (
    "prewatch checks a rendered video file for mistakes a viewer would notice: black or frozen picture, "
    "loudness off the platform target, sudden loud moments, audio cut mid-word, text cut off at the frame edge, "
    "text under the Shorts/Reels/TikTok buttons, text shown too briefly to read, and captions that are late or "
    "say the wrong words. Call check_video before publishing a video. A result with passed=false has at least "
    "one error; fix those, re-render and check again. Warnings are worth a look but may be intentional."
)


def _server():
    try:  # MCP Python SDK 2.x
        from mcp.server.mcpserver import MCPServer
        return MCPServer("prewatch", version=__version__, instructions=INSTRUCTIONS)
    except ImportError:  # 1.x
        from mcp.server.fastmcp import FastMCP
        return FastMCP("prewatch", instructions=INSTRUCTIONS)


def check_video(path: str, platform: str = "auto", captions: Optional[str] = None,
                language: Optional[str] = None, checks: Optional[list[str]] = None) -> dict:
    """Check a rendered video for viewer-visible mistakes.

    Args:
        path: absolute path to the video file.
        platform: one of auto, shorts, reels, tiktok, vertical, youtube. auto picks vertical for 9:16, youtube otherwise.
        captions: optional SRT or VTT file to check against the speech. Without it, captions burned into the picture are read.
        language: spoken language code such as en or hi (default: detect).
        checks: optional subset of picture, sound, text, captions.
    """
    path = os.path.abspath(os.path.expanduser(path))
    rep = check(path, platform, only=checks or None, captions=captions, language=language)
    out_dir = os.path.splitext(path)[0] + "-prewatch"
    paths = write(rep, out_dir)
    return {
        "passed": rep.passed,
        "counts": rep.counts(),
        "profile": rep.profile,
        "duration_s": round(rep.meta["duration"], 2),
        "findings": [
            {"severity": f.severity, "when": f.when(), "start_s": f.start, "end_s": f.end, "check": f.check,
             "message": f.message, "box": f.box}
            for f in sorted(rep.findings, key=lambda f: (f.start if f.start is not None else -1))
            if f.severity != "info"
        ],
        "skipped": [f"{r.check}: {r.summary}" for r in rep.results if not r.ran],
        "report_html": paths["html"],
        "report_json": paths["json"],
    }


def list_profiles() -> dict:
    """List the platform profiles prewatch knows, with their loudness targets."""
    from .media import Meta
    dummy = Meta("", 0, 1080, 1920, 30, "", False, None, None, None)
    out = {}
    for n in profiles.names():
        p = profiles.load(n, dummy)
        out[n] = {"label": p.label, "loudness_target_lufs": p.loudness["target"], "ui_zones": [z["name"] for z in p.ui]}
    return out


def main():
    srv = _server()
    srv.tool()(check_video)
    srv.tool()(list_profiles)
    srv.run("stdio")


__all__ = ["check_video", "list_profiles", "main", "ALL"]

if __name__ == "__main__":
    main()
