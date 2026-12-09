"""Platform profiles: UI margins, loudness targets, hook length. Data lives in zones/profiles.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from typing import Optional

from .media import Meta


@dataclass
class Profile:
    name: str
    label: str
    ui: list                      # [{"name", "rect": [x0, y0, x1, y1] as fractions}]
    loudness: dict
    hook_seconds: float
    confidence: str
    edge_margin: float

    def ui_rects(self, w: int, h: int) -> list[tuple[str, tuple[float, float, float, float]]]:
        return [(z["name"], (z["rect"][0] * w, z["rect"][1] * h, z["rect"][2] * w, z["rect"][3] * h)) for z in self.ui]

    @property
    def has_ui_zones(self) -> bool:
        return bool(self.ui)


def _data() -> dict:
    return json.loads(resources.files("prewatch").joinpath("zones/profiles.json").read_text())


def names() -> list[str]:
    return list(_data()["profiles"])


def load(name: Optional[str], meta: Meta) -> Profile:
    d = _data()
    if not name or name == "auto":
        ratio = meta.height / max(meta.width, 1)
        # Only true 9:16 (or taller) video is played full-screen under platform buttons.
        name = "vertical" if ratio >= 1.7 else ("feed" if ratio >= 0.95 else "youtube")
    if name not in d["profiles"]:
        raise ValueError(f"unknown profile {name!r}; choose from {', '.join(d['profiles'])}")
    p = d["profiles"][name]
    return Profile(name=name, label=p["label"], ui=p["ui"], loudness=p["loudness"],
                   hook_seconds=p["hook_seconds"], confidence=p["confidence"], edge_margin=d["edge_margin"])
