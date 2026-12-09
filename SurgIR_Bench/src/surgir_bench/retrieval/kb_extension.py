"""Frozen R2 / R12b / R13 / R14 assets over KB v1 + the G3 extension overlay (knowledge/kb_v1_extended_g3).

The base comes from frozen_r14.load_assets unchanged (373 FineG references, frozen SigLIP2 reference and text caches).
The extension adds its own references (rotated 0/90/180/270 with the same rule), DINOv2 vectors and R13 type texts,
all built by the same frozen encoders and templates. Nothing of the base is recomputed; the loader refuses an extension
whose recorded base (FineG KB v1 content hash and file hashes) differs from the base it is given, and it checks that no
extension type id is a base type id. Rankings computed with the returned assets cover the expanded type space; the
scoring functions (views.r12b_scores / r13_scores / r14_rows, RRF k = 60) are the frozen ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common import read_json, read_jsonl, resolve_path, sha256_file
from . import frozen_r14 as F
from .views import type_text_matrix

EXTENSION = "knowledge/kb_v1_extended_g3"


def load_extension(ext_root: Path) -> dict:
    ext_root = Path(ext_root)
    man = read_json(ext_root / "kb_extension_manifest.json")
    checks = read_json(ext_root / "kb_extension_checksums.json")
    for rel, h in checks.items():
        if sha256_file(ext_root / rel) != h:
            raise SystemExit(f"extension file changed after the build: {rel}")
    e = ext_root / "extension"
    reps = read_jsonl(e / "representatives.jsonl")
    texts = read_jsonl(e / "siglip2" / "type_texts.jsonl")
    return {"manifest": man, "reps": reps, "G": np.load(e / "vectors.npy"), "R": np.load(e / "siglip2" / "refs_x_angles.npz")["V"],
            "E": np.load(e / "siglip2" / "type_texts.npz")["V"], "flat": [(t["type_id"], t["text"]) for t in texts],
            "cards": read_jsonl(e / "type_cards.jsonl"), "names": read_jsonl(e / "name_dictionary.jsonl"), "root": ext_root}


def merge(A: dict, X: dict) -> dict:
    """Base assets A (frozen_r14.load_assets) + extension X -> assets over the union of the type spaces."""
    base = X["manifest"]["base"]["fineg_kb_v1"]
    if A["identity"]["fineg_kb"]["content_hash"] != base["content_hash"]:
        raise SystemExit("the extension was built on another FineG KB v1 base")
    if X["manifest"]["encoders"]["angles"] != A["angles"]:
        raise SystemExit("extension reference rotations differ from the frozen R12b angles")
    ext_types = sorted({r["type_id"] for r in X["reps"]})
    if set(ext_types) & set(A["types"]):
        raise SystemExit("an extension type id collides with a base type id")
    if sorted(X["manifest"]["formal_types"]) != ext_types or sorted({t for t, _ in X["flat"]}) != ext_types:
        raise SystemExit("extension references, texts and formal types disagree")
    if X["R"].shape[0] != len(X["reps"]) * len(A["angles"]) or X["G"].shape[0] != len(X["reps"]):
        raise SystemExit("extension feature shapes do not match its references")
    types = sorted(set(A["types"]) | set(ext_types))
    Tx = type_text_matrix(X["E"], X["flat"], ext_types)
    trow = {t: A["T0"][i] for i, t in enumerate(A["types"])} | {t: Tx[i] for i, t in enumerate(ext_types)}
    out = dict(A)
    out.update(types=types, ref_types=A["ref_types"] + [r["type_id"] for r in X["reps"]], R=np.concatenate([A["R"], X["R"]]),
               G=np.concatenate([A["G"], X["G"]]), T0=np.stack([trow[t] for t in types]), ext_types=ext_types, base_types=list(A["types"]))
    out["identity"] = {**A["identity"], "extension": {"version": X["manifest"]["version"], "content_hash": X["manifest"]["content_hash"],
                                                      "n_types": len(ext_types), "n_refs": len(X["reps"]), "status": X["manifest"]["status"]},
                       "type_space": len(types)}
    return out


def load_assets_extended(kb_root: Path, ext_root: str | Path = EXTENSION, own_cache: Path | None = None) -> dict:
    A = F.load_assets(kb_root, own_cache=own_cache)
    return merge(A, load_extension(resolve_path(str(ext_root))))
