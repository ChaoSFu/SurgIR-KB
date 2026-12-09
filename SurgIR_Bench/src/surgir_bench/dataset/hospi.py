"""HOSPI-Tools DSLR (Zenodo 5895068, CC BY 4.0) adapter: file inventory, path parsing, label-free sample ids,
image hashing and duplicate search (external validation, phase 0).

The dataset is a folder tree speciality / pack / [set /] tool, with the images directly in the tool folder. The folder
names are raw hospital-management labels, not verified classes: they are parsed here and mapped to the SurgIR
taxonomy only by scripts/build_hospi_taxonomy.py through the reviewed mapping table.

Ground-truth isolation: a sample id is a hash of the relative image path, so it carries no class name. The inference
manifest (inference_rows) holds only the sample id, the image path and non-label image metadata. The image path itself
contains the class name: inference code opens the file at that path and never parses it.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

VERSION = "hospi_inventory_v1"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SYSTEM_FILES = {".DS_Store", ".directory", "Thumbs.db", "desktop.ini"}
DOMAINS = {"General_Surgery": "General Surgery", "Orthopaedics": "Orthopaedics"}
HASH_SIZE = 8                                     # 64-bit perceptual hashes
SAMPLE_PREFIX = "hospi-"
_SEQ = re.compile(r"^(?P<prefix>.*?)(?P<seq>\d+)$")


def sample_id(rel_path: str) -> str:
    """Opaque id from the relative image path (no class name in it)."""
    return SAMPLE_PREFIX + hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16]


def parse_path(rel_path: str) -> dict:
    """speciality / pack / set / raw label of one image path relative to the dataset root.

    Levels below the speciality: the first is the pack (a system or tray group), a further level above the image folder
    is the set (a case or module). The raw label is the folder that holds the image (a tool folder, or a pack folder
    for images stored above the tool folders); raw_label_path is its full relative path, the unit of one capture folder."""
    parts = rel_path.split("/")
    folders, name = parts[:-1], parts[-1]
    stem = name.rsplit(".", 1)[0]
    m = _SEQ.match(stem)
    return {"speciality": folders[0] if folders else None,
            "pack": folders[1] if len(folders) >= 2 else None,
            "set": "/".join(folders[2:-1]) if len(folders) >= 4 else None,
            "raw_label": folders[-1] if folders else None,
            "raw_label_path": "/".join(folders),
            "depth": len(folders),
            "file_name": name,
            "file_prefix": m.group("prefix") if m else stem,
            "file_seq": int(m.group("seq")) if m else None}


def scan_tree(root: Path) -> tuple[list[dict], list[str], list[str]]:
    """Every directory (with its direct images, sub-directories and other files), every image path and every
    non-image file, all relative to root and sorted."""
    root = Path(root)
    dirs, images, others = [], [], []
    for d in sorted([root, *[p for p in root.rglob("*") if p.is_dir()]]):
        rel = d.relative_to(root).as_posix() if d != root else ""
        kids = sorted(d.iterdir())
        imgs = [k for k in kids if k.is_file() and k.suffix.lower() in IMAGE_EXTS]
        oth = [k for k in kids if k.is_file() and k.suffix.lower() not in IMAGE_EXTS]
        subs = [k for k in kids if k.is_dir()]
        dirs.append({"path": rel, "depth": 0 if not rel else rel.count("/") + 1, "n_images": len(imgs), "n_subdirs": len(subs),
                     "other_files": [k.name for k in oth], "leaf": not subs, "empty": not imgs and not subs and not oth})
        images += [k.relative_to(root).as_posix() for k in imgs]
        others += [k.relative_to(root).as_posix() for k in oth]
    return dirs, sorted(images), sorted(others)


def image_record(path: Path) -> dict:
    """sha256, file size, format, size, EXIF orientation, full-decode check and 64-bit pHash / dHash of one file.
    The hashes are taken on the decoded image with its EXIF orientation applied (what a viewer and the encoders see)."""
    from PIL import Image, ImageOps
    import imagehash
    data = Path(path).read_bytes()
    out = {"image_sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "format": None, "mode": None, "width": None,
           "height": None, "exif_orientation": None, "valid": False, "error": None, "phash": None, "dhash": None}
    try:
        import io
        with Image.open(io.BytesIO(data)) as im:
            out.update(format=im.format, mode=im.mode, width=im.width, height=im.height)
            try:
                out["exif_orientation"] = im.getexif().get(0x0112)
            except Exception:                                   # noqa: BLE001 - a broken EXIF block is not a broken image
                out["exif_orientation"] = None
            im.load()                                           # full decode: truncated or corrupt files fail here
            im = ImageOps.exif_transpose(im).convert("RGB")
            out["phash"] = str(imagehash.phash(im, hash_size=HASH_SIZE))
            out["dhash"] = str(imagehash.dhash(im, hash_size=HASH_SIZE))
            out["valid"] = True
    except Exception as e:                                      # noqa: BLE001 - every failure is recorded, none is fatal
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def record_task(args: tuple[str, str]) -> tuple[str, dict]:
    """(dataset root, relative path) -> (relative path, image_record); a top-level function so worker pools can pickle it."""
    root, rel = args
    return rel, image_record(Path(root) / rel)


def hex_to_u64(hashes: list[str | None]) -> np.ndarray:
    return np.array([int(h, 16) if h else 0 for h in hashes], dtype=np.uint64)


def near_pairs(a: np.ndarray, b: np.ndarray | None, max_dist: int, chunk: int = 512) -> list[tuple[int, int, int]]:
    """(i, j, Hamming distance) of every pair with distance <= max_dist between 64-bit hashes a[i] and b[j]; with b None,
    the pairs i < j within a."""
    same = b is None
    b = a if same else b
    out = []
    for s in range(0, len(a), chunk):
        x = a[s:s + chunk, None] ^ b[None, :]
        d = np.bitwise_count(x)
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii.tolist(), jj.tolist()):
            gi = s + i
            if not same or gi < j:
                out.append((gi, j, int(d[i, j])))
    return out


def groups(n: int, pairs) -> list[int]:
    """Union-find component index of each of n items joined by pairs (i, j, ...)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in pairs:
        ra, rb = find(p[0]), find(p[1])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(n)]


def component_ids(keys: list[str], comp: list[int], prefix: str) -> list[str | None]:
    """Stable group id per item for components with more than one member (None for singletons): the id is built
    from the smallest key of the component."""
    members = defaultdict(list)
    for k, c in zip(keys, comp):
        members[c].append(k)
    name = {c: prefix + hashlib.sha256(min(ks).encode()).hexdigest()[:12] for c, ks in members.items() if len(ks) > 1}
    return [name.get(c) for c in comp]


INFERENCE_FIELDS = ("sample_id", "image_path", "query_view_count", "width", "height", "image_sha256")


def inference_rows(rows: list[dict]) -> list[dict]:
    """The label-free manifest read by the retrieval runner: no raw label, canonical type, family, group or split."""
    return [{"sample_id": r["sample_id"], "image_path": r["image_path"], "query_view_count": 1, "width": r["width"],
             "height": r["height"], "image_sha256": r["image_sha256"]} for r in rows]
