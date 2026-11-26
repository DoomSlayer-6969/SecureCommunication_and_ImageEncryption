"""Config loading, hashing, RNG and run records."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
RESULTS = ROOT / "results"


def load(path: str | Path = DEFAULT_CONFIG, overrides: dict | None = None) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def get_path(cfg: dict, dotted: str) -> Any:
    node = cfg
    for key in dotted.split("."):
        node = node[key]
    return node


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Return a copy of cfg with {"a.b.c": value} overrides applied."""
    out = copy.deepcopy(cfg)
    for dotted, val in overrides.items():
        keys = dotted.split(".")
        node = out
        for k in keys[:-1]:
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"override path {dotted!r} not in config")
        node[keys[-1]] = val
    return out


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=float).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def make_rng(cfg: dict, offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(int(cfg["seed"]) + offset)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "no-git"


@dataclass
class Run:
    name: str
    cfg: dict
    t_start: float = field(default_factory=time.perf_counter)
    results: dict = field(default_factory=dict)

    @classmethod
    def start(cls, name: str, cfg: dict) -> "Run":
        return cls(name=name, cfg=cfg)

    def finish(self, out_dir: str | Path = RESULTS / "runs") -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        rec = {
            "name": self.name,
            "config_hash": config_hash(self.cfg),
            "seed": self.cfg["seed"],
            "git_commit": git_commit(),
            "wall_time_s": time.perf_counter() - self.t_start,
            "timestamp_utc": stamp,
            "results": self.results,
        }
        path = out_dir / f"{self.name}_{stamp}.json"
        path.write_text(json.dumps(rec, indent=2, default=float))
        return path
