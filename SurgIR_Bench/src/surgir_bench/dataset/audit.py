"""Image integrity and duplicate audit for the benchmark images.

* corrupt: the file cannot be fully decoded by Pillow (verify + load);
* exact duplicates: identical SHA-256 of the file bytes;
* near duplicates: 4096-bit difference hash (dHash on a 65x64 grey thumbnail) Hamming distance <=
  threshold (default 200 bits, ~5%). A coarse 64-bit dHash is NOT used: on these uniform tray
  backgrounds with thin instruments it flags thousands of different-class images as near-identical.
  Near duplicates *within* one class folder are expected (same instrument, fixed cameras) and are only
  counted; near duplicates *across* class folders / trays are listed for review.
Duplicates are reported, never silently removed (the benchmark keeps each tray's own records).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..common import sha256_file


DHASH_SIZE = 64          # 64 x 64 = 4096 bits


def dhash(im, size: int = DHASH_SIZE) -> str:
    g = np.asarray(im.convert("L").resize((size + 1, size), resample=2), dtype=np.int16)   # 2 = BILINEAR
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def check_image(path: str, decode: bool = True) -> dict:
    """Hash (+ optionally fully decode) one image. Runs in worker processes."""
    from PIL import Image
    rec = {"path": path, "sha256": sha256_file(Path(path)), "ok": True, "error": None,
           "width": None, "height": None, "mode": None, "format": None, "dhash": None, "has_metadata": None}
    if not decode:
        return rec
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            rec.update(width=im.width, height=im.height, mode=im.mode, format=im.format,
                       has_metadata=bool({k for k in im.info if k not in ("dpi", "gamma", "srgb", "transparency")}))
            rec["dhash"] = dhash(im)
    except Exception as e:  # noqa: BLE001 - any decoder error means the file is unusable
        rec.update(ok=False, error=f"{type(e).__name__}: {e}")
    return rec


def check_images(dataset_root: Path, rel_paths: list[str], decode: bool = True, workers: int = 8) -> dict[str, dict]:
    abs_paths = [str(dataset_root / p) for p in rel_paths]
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rel, rec in zip(rel_paths, ex.map(check_image, abs_paths, [decode] * len(abs_paths), chunksize=16)):
            rec["path"] = rel
            out[rel] = rec
    return out


def _class_of(rel: str) -> tuple[str, str]:
    parts = rel.split("/")
    return parts[0], parts[1]          # (tray_dir, folder)


def find_duplicates(images: dict[str, dict], near_threshold: int = 200) -> dict:
    by_sha = defaultdict(list)
    for rel, r in images.items():
        by_sha[r["sha256"]].append(rel)
    exact_groups = [sorted(v) for v in by_sha.values() if len(v) > 1]
    exact_cross = [g for g in exact_groups if len({_class_of(p) for p in g}) > 1]

    rels = [r for r in sorted(images) if images[r].get("dhash")]
    near_pairs_cross, n_within = [], 0
    if rels:
        bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(images[r]["dhash"]), dtype=np.uint8)) for r in rels])
        for i in range(len(rels) - 1):
            d = np.count_nonzero(bits[i + 1:] != bits[i], axis=1)
            for j in np.nonzero(d <= near_threshold)[0]:
                a, b = rels[i], rels[i + 1 + int(j)]
                if images[a]["sha256"] == images[b]["sha256"]:
                    continue                                        # already an exact duplicate
                if _class_of(a) == _class_of(b):
                    n_within += 1
                else:
                    near_pairs_cross.append({"a": a, "b": b, "hamming": int(d[j])})
    return {"dhash_bits": DHASH_SIZE * DHASH_SIZE, "exact_duplicate_groups": exact_groups, "exact_duplicate_groups_cross_folder": exact_cross,
            "n_images_in_exact_groups": sum(len(g) for g in exact_groups),
            "near_duplicate_threshold": near_threshold, "near_duplicate_pairs_within_folder": n_within,
            "near_duplicate_pairs_cross_folder": near_pairs_cross}
