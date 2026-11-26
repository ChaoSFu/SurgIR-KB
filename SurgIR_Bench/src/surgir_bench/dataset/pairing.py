"""Scan UFG-SIC tray folders and pair topCam / sideView images.

Pairing rule (exact, never positional):
  within the SAME tray directory and the SAME class folder, `<pair_id>_topCam.<ext>` is paired with
  `<pair_id>_sideView.<ext>`; pair_id is the file-name prefix left after removing the view suffix.
  * no pairing across class folders or trays, no pairing by sort position or by class name;
  * a pair_id with a missing view, or with more than one file for a view (duplicate prefix), is
    recorded as an issue and excluded from the dual-view benchmark;
  * files that do not follow the naming convention are recorded as unexpected and never used.

Sample IDs are derived from (tray directory, class folder, pair_id) - stable across machines and scan
orders, unique even though many class folders contain the same pair number (e.g. `09`).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

VIEWS = ("topCam", "sideView")                 # fixed order: Image 1 = top view, Image 2 = side view
IMAGE_EXTS = (".png", ".jpg", ".jpeg")
_NAME_RE = re.compile(r"^(?P<pid>.+)_(?P<view>topCam|sideView)(?P<ext>\.[A-Za-z0-9]+)$")

# tray directory -> short tray key and the surgical tray name used in reports
TRAYS = {
    "eye_tray_images_fgvc12": ("eye", "Eye Vitrectomy"),
    "major_tray_images_fgvc12": ("major", "Major Laparotomy"),
    "minor_tray_images_fgvc12": ("minor", "Minor Laparotomy"),
}


def sample_id_for(tray_dir: str, folder: str, pair_id: str) -> str:
    """Stable, unique, path-derived ID; the hash hides the label (IDs are never sent to models anyway)."""
    tray = TRAYS.get(tray_dir, (tray_dir, tray_dir))[0]
    h = hashlib.sha256(f"UFG-SIC|{tray_dir}|{folder}".encode("utf-8")).hexdigest()[:8]
    return f"ufg_{tray}_{h}_{pair_id}"


@dataclass
class FolderScan:
    tray_dir: str
    folder: str
    files: dict[str, dict[str, list[str]]] = field(default_factory=dict)   # view -> pair_id -> [rel paths]
    unexpected: list[dict] = field(default_factory=list)
    missing_view_dirs: list[str] = field(default_factory=list)


@dataclass
class Pair:
    sample_id: str
    tray_dir: str
    tray: str
    folder: str
    pair_id: str
    images: list[dict]                       # [{"view": "topCam", "path": rel}, {"view": "sideView", "path": rel}]


def scan_tray(dataset_root: Path, tray_dir: str) -> list[FolderScan]:
    root = dataset_root / tray_dir
    scans = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        fs = FolderScan(tray_dir=tray_dir, folder=cdir.name, files={v: {} for v in VIEWS})
        for entry in sorted(cdir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_file():
                fs.unexpected.append({"path": f"{tray_dir}/{cdir.name}/{entry.name}", "reason": "file directly in class folder"})
            elif entry.name not in VIEWS:
                fs.unexpected.append({"path": f"{tray_dir}/{cdir.name}/{entry.name}", "reason": "unexpected sub-directory"})
        for view in VIEWS:
            vdir = cdir / view
            if not vdir.is_dir():
                fs.missing_view_dirs.append(view)
                continue
            for f in sorted(vdir.iterdir()):
                if f.name.startswith("."):
                    continue
                rel = f"{tray_dir}/{cdir.name}/{view}/{f.name}"
                if not f.is_file():
                    fs.unexpected.append({"path": rel, "reason": "nested directory"})
                    continue
                m = _NAME_RE.match(f.name)
                if not m or m.group("ext").lower() not in IMAGE_EXTS:
                    fs.unexpected.append({"path": rel, "reason": "name does not match <id>_<view>.<png|jpg>"})
                    continue
                if m.group("view") != view:
                    fs.unexpected.append({"path": rel, "reason": f"view suffix '{m.group('view')}' inside {view}/"})
                    continue
                fs.files[view].setdefault(m.group("pid"), []).append(rel)
        scans.append(fs)
    return scans


def pair_folder(fs: FolderScan) -> tuple[list[Pair], list[dict]]:
    """Exact prefix matching inside one class folder. Returns (pairs, issues)."""
    pairs, issues = [], []
    tray = TRAYS.get(fs.tray_dir, (fs.tray_dir, fs.tray_dir))[0]
    ids = sorted(set(fs.files["topCam"]) | set(fs.files["sideView"]))
    for pid in ids:
        top, side = fs.files["topCam"].get(pid, []), fs.files["sideView"].get(pid, [])
        base = {"tray_dir": fs.tray_dir, "folder": fs.folder, "pair_id": pid}
        if len(top) > 1 or len(side) > 1:
            issues.append({**base, "issue": "duplicate_prefix", "topCam": top, "sideView": side})
        elif not top or not side:
            issues.append({**base, "issue": "missing_view", "missing": "topCam" if not top else "sideView",
                           "present": (top or side)})
        else:
            pairs.append(Pair(sample_id=sample_id_for(fs.tray_dir, fs.folder, pid), tray_dir=fs.tray_dir, tray=tray,
                              folder=fs.folder, pair_id=pid,
                              images=[{"view": "topCam", "path": top[0]}, {"view": "sideView", "path": side[0]}]))
    return pairs, issues
