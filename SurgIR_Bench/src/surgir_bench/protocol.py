"""Gate for the held-out test split: test data may only be used under a committed, approved, unmodified protocol file.

verify(path) checks that the protocol file (e.g. docs/test_v2_confirmation_plan.md)
  * is tracked by git and identical to the committed version (no uncommitted edits),
  * carries the approval marker,
and returns {path, sha256, commit} for the outputs. Every confirmation script and the runner call it before they accept
a test split, so the plan that was approved is the one that was run.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .common import BENCH_ROOT, resolve_path, sha256_file

APPROVED_MARKER = "状态：**已批准**"


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def verify(path: str | Path) -> dict:
    top = _git("rev-parse", "--show-toplevel", cwd=BENCH_ROOT)
    if top.returncode:
        raise SystemExit("the protocol check needs a git checkout")
    repo = Path(top.stdout.strip())
    p = resolve_path(str(path))                       # relative to SurgIR_Bench, or (as manifests record it) to the repository
    if not p.is_file() and (repo / str(path)).is_file():
        p = repo / str(path)
    if not p.is_file():
        raise SystemExit(f"protocol file not found: {path}")
    if APPROVED_MARKER not in p.read_text(encoding="utf-8"):
        raise SystemExit(f"{path} is not an approved protocol (missing the approval marker)")
    rel = str(p.resolve().relative_to(repo.resolve()))
    if _git("ls-files", "--error-unmatch", rel, cwd=repo).returncode:
        raise SystemExit(f"{rel} is not committed: commit the approved protocol before using a test split")
    if _git("diff", "--quiet", "HEAD", "--", rel, cwd=repo).returncode:
        raise SystemExit(f"{rel} differs from the committed version: the approved protocol must not be edited")
    commit = _git("log", "-1", "--format=%H", "--", rel, cwd=repo).stdout.strip()
    return {"path": rel, "sha256": sha256_file(p), "commit": commit}


def is_test(split_name: str | None, path: str | Path | None = None) -> bool:
    return str(split_name or "").startswith("test") or (path is not None and Path(path).name.startswith("test"))


def require(split_name: str | None, path, protocol: str | None) -> dict | None:
    """None for a dev split; for a test split the verified protocol (or a refusal without one)."""
    if not is_test(split_name, path):
        return verify(protocol) if protocol else None
    if not protocol:
        raise SystemExit(f"{split_name or path} is a test split: it can only be used with --protocol <approved, committed plan>")
    return verify(protocol)


def check_recorded(recorded: dict | None, what: str) -> dict:
    """A frozen non-dev input must carry the protocol it was made under, and that protocol must still verify unchanged."""
    if not recorded or not recorded.get("path"):
        raise SystemExit(f"{what} is not from a dev split and records no approved protocol")
    v = verify(recorded["path"])
    if v["sha256"] != recorded.get("sha256"):
        raise SystemExit(f"{what} was made under another version of {recorded['path']}")
    return v
