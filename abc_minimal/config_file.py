"""Load sim-eval settings from a YAML (or JSON) file.

    uv run eval_policy.py --config configs/eval_openpi.yaml
    uv run eval_policy.py --config configs/eval_openpi.yaml --num-worlds 2   # flags still win

Every key overrides one field of :class:`SimEvalConfig`; a nested mapping
overrides a nested config such as ``openpi:``. Keys are checked against the
dataclass, so a typo raises instead of silently doing nothing. JSON is a subset
of YAML, so ``.json`` files load the same way.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml

from abc_minimal.config import SimEvalConfig

CONFIG_FLAG = "--config"


def _as_tuple(value: Any) -> Any:
    """YAML only has lists; mirror them onto the tuple fields the dataclasses use."""
    if isinstance(value, list):
        return tuple(_as_tuple(item) for item in value)
    return value


def _apply(config: Any, table: dict[str, Any], source: Path, path: str = "") -> Any:
    known = {f.name for f in dataclasses.fields(config)}
    updates: dict[str, Any] = {}
    for key, value in table.items():
        if key not in known:
            raise ValueError(
                f"unknown key {path}{key!r} in {source}. "
                f"Valid keys here: {', '.join(sorted(known))}"
            )
        current = getattr(config, key)
        if dataclasses.is_dataclass(current) and not isinstance(current, type):
            if not isinstance(value, dict):
                raise ValueError(f"{path}{key!r} in {source} is a section; give it a mapping")
            updates[key] = _apply(current, value, source, f"{path}{key}.")
        elif isinstance(current, tuple):
            updates[key] = _as_tuple(value)
        else:
            updates[key] = value
    return dataclasses.replace(config, **updates)


def load_eval_config(path: str | Path) -> SimEvalConfig:
    """A SimEvalConfig with the file's values over the dataclass defaults."""
    path = Path(path).expanduser()
    table = yaml.safe_load(path.read_text()) or {}
    if not isinstance(table, dict):
        raise ValueError(f"{path} must be a mapping of SimEvalConfig fields")
    table.setdefault("checkpoint", "")
    return _apply(SimEvalConfig(checkpoint=""), table, path)


def pop_config_flag(argv: list[str]) -> tuple[str | None, list[str]]:
    """Split ``--config FILE`` (or ``--config=FILE``) out of argv for tyro."""
    rest, config = [], None
    it = iter(argv)
    for arg in it:
        if arg == CONFIG_FLAG:
            config = next(it, None)
            if config is None:
                raise SystemExit(f"{CONFIG_FLAG} needs a file path")
        elif arg.startswith(CONFIG_FLAG + "="):
            config = arg.split("=", 1)[1]
        else:
            rest.append(arg)
    return config, rest
