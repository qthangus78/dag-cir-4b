"""Keep the YAML used by a run independent of the checkout at export time."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


def load_traced_config(path: str | Path, *, root: Path = Path(".")) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse and fingerprint the same bytes, retaining the original logical path."""
    raw = (root / path).read_bytes()
    cfg = yaml.safe_load(raw)
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError(f"Expected a nonempty YAML mapping in {path}")
    return cfg, {
        "config_path": str(path),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "config_yaml": raw.decode("utf-8"),
    }


def has_config_trace(trace: dict[str, Any]) -> bool:
    path = trace.get("config_path")
    digest = trace.get("config_sha256")
    if not isinstance(path, str) or not path.strip() or not isinstance(digest, str) or len(digest) != 64:
        return False
    if any(c not in "0123456789abcdef" for c in digest):
        return False
    # Earlier exports stored only the path and digest.
    if "config_yaml" not in trace:
        return True
    raw = trace["config_yaml"]
    return isinstance(raw, str) and hashlib.sha256(raw.encode("utf-8")).hexdigest() == digest
