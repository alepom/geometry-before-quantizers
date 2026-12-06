"""Percorsi del progetto e lettura dei registry YAML."""
from __future__ import annotations

import itertools
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = Path(os.environ.get("GEOQ_DATA", ROOT / "data"))
CACHE = Path(os.environ.get("GEOQ_CACHE", ROOT / "cache"))
RESULTS = Path(os.environ.get("GEOQ_RESULTS", ROOT / "results"))
SEARCH_TECH = Path(os.environ.get("GEOQ_SEARCH_TECH", "/home/alepom/progetti/search-tech-2026"))


def _load(name: str) -> dict:
    with open(CONFIGS / name) as f:
        return yaml.safe_load(f)


def models() -> dict:
    return _load("models.yaml")


def model_cfg(key: str) -> dict:
    m = models()
    if key not in m:
        raise KeyError(f"modello '{key}' non presente in configs/models.yaml")
    return {"key": key, **m[key]}


def datasets() -> dict:
    return _load("datasets.yaml")


def dataset_cfg(key: str) -> dict:
    d = datasets()
    if key not in d:
        raise KeyError(f"dataset '{key}' non presente in configs/datasets.yaml")
    return {"key": key, **d[key]}


def grid(name: str = "methods") -> tuple[dict, list[dict]]:
    """Restituisce (impostazioni globali, lista di spec dei metodi espansa)."""
    g = _load("grid.yaml")
    specs = g[name]
    settings = {k: v for k, v in g.items() if not isinstance(v, list) or k == "rescore_ks"}
    return settings, expand(specs)


def expand(specs: list[dict]) -> list[dict]:
    out = []
    for s in specs:
        keys = list(s)
        vals = [v if isinstance(v, list) else [v] for v in s.values()]
        for combo in itertools.product(*vals):
            out.append(dict(zip(keys, combo)))
    return out


def run_id(spec: dict) -> str:
    """Identificativo leggibile e stabile di una configurazione di metodo."""
    parts = [spec["method"], f"b{spec['bits']:g}"]
    for k in sorted(spec):
        if k in ("method", "bits"):
            continue
        v = spec[k]
        if isinstance(v, bool):
            if v:
                parts.append(k)
        else:
            parts.append(f"{k}-{v}")
    return "_".join(parts)
