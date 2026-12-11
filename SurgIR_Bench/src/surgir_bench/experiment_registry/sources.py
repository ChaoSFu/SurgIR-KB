"""Read-only access to every checkout of the repository through logical locations, plus the source manifest.

Logical locations never contain an absolute path, so registry outputs can be committed:

    main:SurgIR_Bench/reports/benchmark_phase1_results.json        the main checkout (its current branch)
    wt:phase10b1-domain-localization:SurgIR_Bench/reports/x.json   a worktree under .claude/worktrees/<name>
    git:<commit-or-branch>:SurgIR_Bench/docs/x.md                  a git object (git show), for files of other branches

Nothing here writes into any checkout. Every file that is read is hashed and recorded in the manifest.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any


def _git(cwd: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return None
    return out.stdout.decode("utf-8", "replace")


def _git_bytes(cwd: Path, *args: str) -> bytes | None:
    try:
        out = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return None
    return out.stdout


@dataclass
class SourceEntry:
    location: str
    kind: str
    checkout: str | None = None
    checkout_branch: str | None = None
    tracked: bool | None = None
    last_commit: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    status: str = "REFERENCED"          # PARSED | REFERENCED | MISSING | UNREADABLE | SKIPPED_RUNNING | DISCOVERED_UNPARSED | REPORT_ONLY
    used_by: set = field(default_factory=set)
    notes: list = field(default_factory=list)
    change_status: str | None = None    # NEW | UNCHANGED | CHANGED | MISSING_NOW (vs the previous manifest)

    def as_dict(self) -> dict[str, Any]:
        return {
            "location": self.location, "kind": self.kind, "checkout": self.checkout,
            "checkout_branch": self.checkout_branch, "tracked": self.tracked, "last_commit": self.last_commit,
            "sha256": self.sha256, "size_bytes": self.size_bytes, "status": self.status,
            "used_by": sorted(self.used_by), "notes": sorted(set(self.notes)), "change_status": self.change_status,
        }


class Locator:
    """Resolves logical locations and keeps the manifest of every source touched by the build."""

    def __init__(self, repo_root: Path | None = None):
        here = Path(__file__).resolve()
        start = repo_root or here.parents[4]
        common = _git(start, "rev-parse", "--path-format=absolute", "--git-common-dir")
        if common is None:
            raise RuntimeError(f"not inside a git repository: {start}")
        self.main_root = Path(common.strip()).parent
        self.self_root = Path((_git(start, "rev-parse", "--show-toplevel") or str(start)).strip())
        self.worktrees: dict[str, Path] = {}
        self.worktree_branch: dict[str, str | None] = {}
        self.worktree_head: dict[str, str | None] = {}
        porcelain = _git(self.main_root, "worktree", "list", "--porcelain") or ""
        cur: dict[str, str] = {}
        for line in porcelain.splitlines() + [""]:
            if not line.strip():
                if cur.get("worktree"):
                    p = Path(cur["worktree"])
                    name = "main" if p == self.main_root else p.name
                    self.worktrees[name] = p
                    self.worktree_branch[name] = (cur.get("branch") or "").replace("refs/heads/", "") or None
                    self.worktree_head[name] = cur.get("HEAD")
                cur = {}
                continue
            k, _, v = line.partition(" ")
            cur[k] = v
        self.entries: dict[str, SourceEntry] = {}

    # ------------------------------------------------------------------ resolution
    def checkout_of(self, loc: str) -> tuple[str, str]:
        kind, _, rest = loc.partition(":")
        if kind == "main":
            return "main", rest
        if kind == "wt":
            name, _, rel = rest.partition(":")
            return name, rel
        if kind == "git":
            ref, _, rel = rest.partition(":")
            return f"git:{ref}", rel
        raise ValueError(f"bad logical location {loc!r}")

    def path(self, loc: str) -> Path | None:
        co, rel = self.checkout_of(loc)
        if co.startswith("git:"):
            return None
        root = self.worktrees.get(co)
        return None if root is None else root / rel

    def exists(self, loc: str) -> bool:
        co, rel = self.checkout_of(loc)
        if co.startswith("git:"):
            return _git(self.main_root, "cat-file", "-e", f"{co[4:]}:{rel}") is not None
        p = self.path(loc)
        return bool(p and p.exists())

    @lru_cache(maxsize=None)
    def read_bytes(self, loc: str) -> bytes | None:
        co, rel = self.checkout_of(loc)
        if co.startswith("git:"):
            return _git_bytes(self.main_root, "show", f"{co[4:]}:{rel}")
        p = self.path(loc)
        if p is None or not p.is_file():
            return None
        return p.read_bytes()

    def text(self, loc: str) -> str | None:
        b = self.read_bytes(loc)
        return None if b is None else b.decode("utf-8", "replace")

    @lru_cache(maxsize=None)
    def _json(self, loc: str) -> Any:
        b = self.read_bytes(loc)
        return None if b is None else json.loads(b)

    def json(self, loc: str, used_by: str | None = None, status: str = "PARSED") -> Any:
        ent = self.register(loc, used_by=used_by, status=status)
        try:
            return self._json(loc)
        except (ValueError, UnicodeDecodeError) as exc:
            ent.status = "UNREADABLE"
            ent.notes.append(f"json error: {exc}")
            return None

    @lru_cache(maxsize=None)
    def sha256(self, loc: str) -> str | None:
        b = self.read_bytes(loc)
        return None if b is None else hashlib.sha256(b).hexdigest()

    @lru_cache(maxsize=None)
    def last_commit(self, loc: str) -> tuple[bool | None, str | None]:
        co, rel = self.checkout_of(loc)
        if co.startswith("git:"):
            out = _git(self.main_root, "log", "-1", "--format=%H", co[4:], "--", rel)
            return True, (out or "").strip() or None
        root = self.worktrees.get(co)
        if root is None:
            return None, None
        tracked = _git(root, "ls-files", "--error-unmatch", rel) is not None
        if not tracked:
            return False, None
        out = _git(root, "log", "-1", "--format=%H", "--", rel)
        return True, (out or "").strip() or None

    # ------------------------------------------------------------------ manifest
    def register(self, loc: str, used_by: str | None = None, status: str = "REFERENCED", note: str | None = None) -> SourceEntry:
        ent = self.entries.get(loc)
        if ent is None:
            co, rel = self.checkout_of(loc)
            kind = rel.rsplit(".", 1)[-1].lower() if "." in rel.rsplit("/", 1)[-1] else "dir"
            ent = SourceEntry(location=loc, kind=kind, checkout=co,
                              checkout_branch=(co[4:] if co.startswith("git:") else self.worktree_branch.get(co)))
            if self.exists(loc):
                p = self.path(loc)
                if p is not None and p.is_dir():
                    ent.kind = "dir"
                    ent.tracked, ent.last_commit = None, None
                else:
                    ent.sha256 = self.sha256(loc)
                    b = self.read_bytes(loc)
                    ent.size_bytes = None if b is None else len(b)
                    ent.tracked, ent.last_commit = self.last_commit(loc)
            else:
                ent.status = "MISSING"
            self.entries[loc] = ent
        if used_by:
            ent.used_by.add(used_by)
        if note:
            ent.notes.append(note)
        if ent.status != "MISSING":
            rank = {"REFERENCED": 0, "REPORT_ONLY": 1, "DISCOVERED_UNPARSED": 1, "SKIPPED_RUNNING": 2, "PARSED": 3,
                    "UNREADABLE": 4}
            if rank.get(status, 0) > rank.get(ent.status, 0):
                ent.status = status
        return ent

    def ref(self, loc: str, key: str | None = None, used_by: str | None = None, status: str = "PARSED") -> dict[str, Any]:
        ent = self.register(loc, used_by=used_by, status=status)
        return {"source_file": loc, "key": key, "sha256": ent.sha256, "commit": ent.last_commit,
                "tracked": ent.tracked}

    def manifest(self) -> list[dict[str, Any]]:
        return [self.entries[k].as_dict() for k in sorted(self.entries)]

    def checkouts(self) -> list[dict[str, Any]]:
        out = []
        for name in sorted(self.worktrees):
            out.append({"checkout": name, "branch": self.worktree_branch.get(name), "head": self.worktree_head.get(name),
                        "location": "main" if name == "main" else f".claude/worktrees/{name}"})
        return out
