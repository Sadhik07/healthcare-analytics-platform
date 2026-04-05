from __future__ import annotations
from pathlib import Path
import json

def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)

def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))

def load_json(path: Path) -> dict:
    return json.loads(path.read_text())
