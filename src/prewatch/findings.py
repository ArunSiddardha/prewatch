"""The shape every check returns: a finding with a time, a reason and evidence a person can verify."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SEVERITIES = ("error", "warn", "info")


def tc(t: Optional[float]) -> str:
    """Seconds to mm:ss.s, the format used in every report."""
    if t is None:
        return "--:--.-"
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


@dataclass
class Finding:
    check: str                      # e.g. "black", "loudness", "text_clipped"
    severity: str                   # error | warn | info
    message: str                    # one line, plain language
    start: Optional[float] = None   # seconds
    end: Optional[float] = None
    box: Optional[list] = None      # [x0, y0, x1, y1] in source pixels, for visual findings
    confidence: float = 1.0
    data: dict = field(default_factory=dict)
    thumb: Optional[str] = None     # path to an evidence image, filled in by the report

    def __post_init__(self):
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")

    def when(self) -> str:
        if self.start is None:
            return "whole video"
        if self.end is None or abs(self.end - self.start) < 0.05:
            return tc(self.start)
        return f"{tc(self.start)}-{tc(self.end)}"


@dataclass
class CheckResult:
    check: str
    passed: bool
    summary: str
    ran: bool = True                # False when skipped (missing extra, no audio, ...)
    measured: dict = field(default_factory=dict)


@dataclass
class Report:
    video: str
    profile: str
    meta: dict
    findings: list = field(default_factory=list)
    results: list = field(default_factory=list)
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def counts(self) -> dict:
        c = {s: 0 for s in SEVERITIES}
        for f in self.findings:
            c[f.severity] += 1
        return c

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": "prewatch",
            "video": self.video,
            "profile": self.profile,
            "passed": self.passed,
            "counts": self.counts(),
            "meta": self.meta,
            "checks": [asdict(r) for r in self.results],
            "findings": [asdict(f) for f in sorted(self.findings, key=_order)],
            "seconds": round(self.seconds, 2),
        }


def _order(f: Finding):
    return (SEVERITIES.index(f.severity), f.start if f.start is not None else -1)
