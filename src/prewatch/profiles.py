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
    ui_margins: dict
    loudness: dict
    hook_seconds: float
    confidence: str
    edge_margin: float

    def safe_rect(self, w: int, h: int) -> tuple[int, int, int, int]:
        m = self.ui_margins
        return (round(w * m["left"]), round(h * m["top"]), round(w * (1 - m["right"])), round(h * (1 - m["bottom"])))

    @property
    def has_ui_zones(self) -> bool:
        return any(v > 0 for v in self.ui_margins.values())


def _data() -> dict:
    return json.loads(resources.files("prewatch").joinpath("zones/profiles.json").read_text())


def names() -> list[str]:
    return list(_data()["profiles"])


def load(name: Optional[str], meta: Meta) -> Profile:
    d = _data()
    if not name or name == "auto":
        name = "vertical" if meta.vertical else "youtube"
    if name not in d["profiles"]:
        raise ValueError(f"unknown profile {name!r}; choose from {', '.join(d['profiles'])}")
    p = d["profiles"][name]
    return Profile(name=name, label=p["label"], ui_margins=p["ui_margins"], loudness=p["loudness"],
                   hook_seconds=p["hook_seconds"], confidence=p["confidence"], edge_margin=d["edge_margin"])
