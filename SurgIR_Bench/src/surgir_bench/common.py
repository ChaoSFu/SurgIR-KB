"""Shared helpers: project-relative paths, JSON/JSONL I/O, hashing, config loading, provenance.

No absolute machine paths live in code: every path comes from YAML config, an environment variable or
a CLI flag. Relative paths are resolved against the SurgIR_Bench project directory (BENCH_ROOT).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

BENCH_ROOT = Path(__file__).resolve().parents[2]          # .../SurgIR_Bench

# environment variables that override config paths (server-friendly)
ENV_OVERRIDES = {
    "dataset_root": "SURGIR_DATASET_ROOT",
    "benchmark_root": "SURGIR_BENCHMARK_ROOT",
    "model_path": "SURGIR_MODEL_PATH",
    "output_dir": "SURGIR_OUTPUT_DIR",
    "cache_dir": "SURGIR_CACHE_DIR",
    "knowledge_base_root": "SURGIR_KB_ROOT",
}


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def resolve_path(p: str | os.PathLike | None, base: Path = BENCH_ROOT) -> Path | None:
    """Expand ~ and $VARS; relative paths are relative to `base` (default: SurgIR_Bench/)."""
    if p is None or str(p).strip() == "":
        return None
    q = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return q if q.is_absolute() else (base / q)


def rel_to_bench(p: Path) -> str:
    """Human-readable path for logs/reports: relative to SurgIR_Bench when possible."""
    try:
        return Path(p).resolve().relative_to(BENCH_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------------------- JSON / JSONL
def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    """Atomic write (temp file + rename) so a crash never leaves a half-written JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def dumps_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def read_jsonl(path: Path, tolerant: bool = False) -> list[dict]:
    """Read JSONL. tolerant=True skips a truncated / corrupt line (e.g. a crash during an append)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if not tolerant:
                    raise ValueError(f"{path}:{n}: invalid JSON line")
    return out


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(dumps_line(r) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, row: dict) -> None:
    """Incremental write: one line per finished sample, flushed and fsynced immediately."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(dumps_line(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ----------------------------------------------------------------------------------------- hashing
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def stable_hash(obj: Any) -> str:
    """Hash of a JSON-serialisable object, independent of dict key order."""
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


# ----------------------------------------------------------------------------------------- config
def load_yaml(path: Path) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ----------------------------------------------------------------------------------------- provenance
def git_info(repo_dir: Path = BENCH_ROOT) -> dict:
    def run(*args):
        try:
            r = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain")
    return {"commit_sha": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status),
            "dirty_files": None if not status else [ln[3:] for ln in status.splitlines()][:50]}


def package_versions(names: Iterable[str]) -> dict:
    from importlib import metadata
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def python_env() -> dict:
    """Which interpreter environment is running, without recording its path: kind (venv | conda | system), the
    environment's folder / conda name, and a short hash of sys.prefix that tells two environments apart."""
    conda = os.environ.get("CONDA_DEFAULT_ENV") if os.environ.get("CONDA_PREFIX") == sys.prefix else None
    kind = "venv" if sys.prefix != sys.base_prefix else ("conda" if conda else "system")
    return {"kind": kind, "name": conda or Path(sys.prefix).name, "prefix_hash": sha256_text(sys.prefix)[:12]}


def runtime_info() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "hostname_hash": sha256_text(platform.node())[:12],
            "python_env": python_env(),
            "packages": package_versions(["torch", "transformers", "accelerate", "pillow", "numpy", "requests", "pyyaml",
                                          "matplotlib", "qwen-vl-utils", "flash-attn"])}
