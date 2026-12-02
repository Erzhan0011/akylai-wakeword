from __future__ import annotations

from pathlib import Path

import yaml

from akylai.config import REPO_ROOT

DEFAULT = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(Path(DEFAULT).read_text(encoding="utf-8"))
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return cfg


def _merge(a: dict, b: dict) -> None:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
