"""Common metadata and cells for the CIRR Kaggle notebook builders."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
BOOTSTRAP = """from pathlib import Path
import sys
import tempfile

code_path = Path(tempfile.mkdtemp(prefix="cs419-cirr-top8-"))
sys.path.insert(0, str(code_path))

def write_module(filename, source):
    destination = code_path / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source, encoding="utf-8")
"""

def notebook_document(entries: list[tuple[str, str, str]]) -> dict:
    cells = []
    for kind, name, source in entries:
        cell = {"cell_type": kind, "id": name, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
