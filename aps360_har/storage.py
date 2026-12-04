import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(destination: Path):
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, delete=False) as file:
        pending = Path(file.name)
    try:
        yield pending
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path: Path, value: dict | list) -> None:
    with atomic_path(path) as pending:
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
