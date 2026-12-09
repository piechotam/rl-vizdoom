"""Override fields of nested config dataclasses from TOML files and CLI strings.

``TrainConfig`` holds ``dqn`` (``DQNConfig``) and ``reward`` (``RewardConfig``).
A TOML file mirrors that nesting::

    total_frames = 5_000_000
    [dqn]
    gamma = 0.995
    [reward]
    alive = 0.001

and ``--set`` takes dotted keys: ``dqn.gamma=0.995 reward.alive=0.001``.
Values are converted to the type of the field's current value; unknown keys
raise ``KeyError`` so a typo never silently does nothing.
"""

from __future__ import annotations

import dataclasses
import tomllib
import typing
from pathlib import Path
from typing import Any


def parse_value(text: str, current: Any) -> Any:
    """Convert ``text`` to the type of ``current``."""
    if text.lower() in ("none", "null"):
        return None
    if isinstance(current, bool):
        if text.lower() in ("true", "1", "yes"):
            return True
        if text.lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"not a boolean: {text!r}")
    if isinstance(current, int):
        return int(float(text)) if "e" in text.lower() else int(text)
    if isinstance(current, float):
        return float(text)
    if isinstance(current, Path):
        return Path(text)
    if current is None:
        # optional field without a value: keep numbers as numbers
        for cast in (int, float):
            try:
                return cast(text)
            except ValueError:
                pass
    return text


def parse_set(items: list[str]) -> dict[str, Any]:
    """``["dqn.gamma=0.99", ...]`` -> nested dict of raw strings."""
    nested: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {item!r}")
        *parents, leaf = key.strip().split(".")
        node = nested
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value.strip()
    return nested


def load_toml(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def apply_overrides(config: Any, overrides: dict[str, Any], prefix: str = "") -> Any:
    """Return a copy of the dataclass ``config`` with ``overrides`` applied.

    Nested dicts update nested dataclasses. String values are parsed to the
    field's type (``--set``); TOML values are used as they are, with ints
    promoted to floats for float fields.
    """
    names = {f.name for f in dataclasses.fields(config)}
    hints = typing.get_type_hints(type(config))
    changes: dict[str, Any] = {}
    for key, value in overrides.items():
        if key not in names:
            raise KeyError(f"unknown config key: {prefix}{key}")
        current = getattr(config, key)
        if dataclasses.is_dataclass(current) and not isinstance(current, type):
            if not isinstance(value, dict):
                raise ValueError(f"{prefix}{key} is a section, not a value")
            changes[key] = apply_overrides(current, value, prefix=f"{prefix}{key}.")
        elif isinstance(value, dict):
            raise ValueError(f"{prefix}{key} is a value, not a section")
        elif _is_path(hints.get(key)) and isinstance(value, str | Path):
            # also for ``Path | None`` fields that are currently None
            changes[key] = (
                None if str(value).lower() in ("none", "null") else Path(value)
            )
        elif isinstance(value, str):
            changes[key] = parse_value(value, current)
        elif isinstance(current, float) and isinstance(value, int):
            changes[key] = float(value)
        else:
            changes[key] = value
    return dataclasses.replace(config, **changes)


def _is_path(annotation: Any) -> bool:
    """``Path`` or an optional/union type containing it."""
    return annotation is Path or Path in typing.get_args(annotation)
