"""Paths, JSON files, and runs that can stop and resume."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
NUMBER_LIST = re.compile(r"\[\n\s*((?:-?[\d.]+(?:e-?\d+)?|null)(?:,\n\s*(?:-?[\d.]+(?:e-?\d+)?|null))*)\n\s*\]")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(jsonl(rows), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    """Indented, with every list of numbers on one line."""
    text = NUMBER_LIST.sub(lambda found: "[" + " ".join(found[1].split()) + "]", json.dumps(data, indent=2, ensure_ascii=False))
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_id(*parts) -> str:
    """A stable id from its parts; family subsets, cross-validation folds and record ids all come from such hashes."""
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:24]


def hash_rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def hash_order(ids, seed: int) -> list[str]:
    """A fixed pseudo-random order, the same for every model and every subset."""
    return sorted(ids, key=lambda value: hash_rank(seed, value))


def settings_hash(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def source_hashes() -> dict:
    files = [*sorted((ROOT / "anchoring").rglob("*.py")), *sorted(CONFIGS.glob("*.json"))]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def file_hashes(folder: Path, names: tuple[str, ...]) -> dict:
    return {name: sha256(folder / name) for name in names}


def is_complete(folder: Path) -> bool:
    path = folder / "summary.json"
    return path.exists() and read_json(path).get("status") == "complete"


def save_once(path: Path, rows: list[dict]) -> None:
    """Save records, or check that a resumed run rebuilt exactly the saved ones."""
    if path.exists() and path.read_text(encoding="utf-8") != jsonl(rows):
        raise ValueError(f"Rebuilt {path.name} differs from the saved file; use a new output folder")
    write_jsonl(path, rows)


def start_or_resume(path: Path, run_config: dict) -> None:
    """Save the run configuration, or check a resumed run against it: settings, code, data and batch size must be unchanged."""
    if not path.exists():
        write_json(path, run_config)
        return
    previous = read_json(path)
    changed = [key for key, value in run_config.items() if previous.get(key) != value]
    if changed:
        raise SystemExit(f"Cannot resume, this changed since the run started: {', '.join(changed)}; use a new output folder")


class Progress:
    """Prints progress and keeps the latest line in progress.json."""

    def __init__(self, folder: Path):
        self.folder, self.start = folder, time.monotonic()

    def __call__(self, state: str, phase: str = "", done: int = 0, total: int = 0, error: str | None = None):
        info = {"status": state, "phase": phase, "completed": done, "total": total,
                "elapsed_seconds_this_session": round(time.monotonic() - self.start, 1), "error": error}
        write_json(self.folder / "progress.json", info)
        print(json.dumps(info), flush=True)


def by_length(pair: tuple[str, dict]) -> tuple:
    return len(pair[1]["user_text"]) + len(pair[1]["prefix"]), pair[0]


def resumable(path: Path, items: list[tuple[str, dict]], predict_batch, phase: str, progress: Progress, batch_size: int = 1, order=by_length) -> dict[str, dict]:
    """Append one JSON line per finished key; skip keys already saved."""
    saved = {row["key"]: row for row in read_jsonl(path)} if path.exists() else {}
    if not set(saved) <= {key for key, _ in items}:
        raise ValueError(f"{path.name} contains unexpected keys")
    pending = [(key, item) for key, item in items if key not in saved]
    if batch_size > 1:
        # Similar lengths share a batch, so little of it is padding.
        pending.sort(key=order)
    with path.open("a", encoding="utf-8") as stream:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            before = len(saved)
            for (key, item), result in zip(chunk, predict_batch([item for _, item in chunk]), strict=True):
                row = {"key": key, **item["meta"], **result}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                saved[key] = row
            stream.flush()
            if before // 12 != len(saved) // 12:
                progress("running", phase, len(saved), len(items))
    progress("running", phase, len(saved), len(items))
    return saved
