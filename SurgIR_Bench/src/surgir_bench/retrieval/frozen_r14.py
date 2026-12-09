"""Frozen retrieval assets of R2 / R12b / R13 / R14 for new query sets (HOSPI external validation, phases 1-2).

Everything query-independent is read from the frozen caches and files, never rebuilt:
  * the FineG KB v1 representatives (373 images of the 94 KB types) and their DINOv2 vectors (R2 gallery);
  * SigLIP2 (configs/retrieval_stage3.yaml) features of the 373 references at 0 / 90 / 180 / 270 degrees (stage-3 cache);
  * SigLIP2 features of the R13 type texts (KB v1 type cards + name dictionary, type_text rules), mean per type.
Cache keys follow scripts/retrieval_mg.py Cache: stable_hash(key)[:16] of the same key objects, so the frozen files are
found exactly where the dev / confirmation runs left them. A missing reference or text cache is an error.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_text, stable_hash, write_json
from . import stage2, type_text
from .views import type_text_matrix
from .visual import load_fineg_kb

STAGE3_CONFIG = "configs/retrieval_stage3.yaml"
FROZEN_CACHES = ("retrieval/diag_dev_v2/_cache/stage3", "retrieval/mg_dev_v2/_cache", "retrieval/p2text_dev_v2/_cache",
                 "retrieval/confirm_test_v2/_cache")
CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"
FINEG_KB = "knowledge/fineg_kb_v1"
SIGLIP2_TEXT_PREPROCESS = "lowercase"          # encoders.SigLIP2Encoder.TEXT_PREPROCESS (frozen)


class FeatureCache:
    """Read-first feature cache with the key scheme of scripts/retrieval_mg.py (own directory first, then read-only ones)."""

    def __init__(self, own: Path | None, readonly: list[Path]):
        self.dir = own
        if own is not None:
            own.mkdir(parents=True, exist_ok=True)
        self.readonly = [d for d in readonly if d.is_dir()]

    @staticmethod
    def key(key_obj) -> str:
        return stable_hash(key_obj)[:16]

    def find(self, name: str, key_obj) -> tuple[np.ndarray, dict] | None:
        k = self.key(key_obj)
        for d in [*([self.dir] if self.dir else []), *self.readonly]:
            if (d / f"{name}_{k}.npz").exists():
                return np.load(d / f"{name}_{k}.npz")["V"], {**read_json(d / f"{name}_{k}.json"), "cache_hit": rel_to_bench(d), "key": k}
        return None

    def get(self, name: str, key_obj, build=None) -> tuple[np.ndarray, dict]:
        hit = self.find(name, key_obj)
        if hit is not None:
            return hit
        if build is None or self.dir is None:
            raise SystemExit(f"frozen feature cache {name}_{self.key(key_obj)} not found in {[rel_to_bench(d) for d in self.readonly]}")
        t0 = time.perf_counter()
        V, meta = build()
        meta = {**meta, "encode_s": round(time.perf_counter() - t0, 2), "shape": list(V.shape)}
        k = self.key(key_obj)
        np.savez(self.dir / f"{name}_{k}.npz", V=V)
        write_json(self.dir / f"{name}_{k}.json", meta)
        return V, {**meta, "cache_hit": None, "key": k}


def siglip2_config(path: str = STAGE3_CONFIG) -> tuple[dict, list[int], dict]:
    cfg = load_yaml(resolve_path(path))
    sig = cfg["encoders"]["siglip2"]
    return sig, list(cfg["rotation"]["angles"]), {"encoder": "siglip2", "cfg": sig}


def load_assets(kb_root: Path, own_cache: Path | None = None, encoder_config: str = STAGE3_CONFIG, fineg_kb: str = FINEG_KB,
                caches: tuple[str, ...] = FROZEN_CACHES) -> dict:
    """All query-independent inputs of R2 / R12b / R13 / R14 (no model is loaded)."""
    fkb = load_fineg_kb(resolve_path(fineg_kb))
    refs = fkb.reps
    ref_types = [r["type_id"] for r in refs]
    types = sorted(set(ref_types))
    sig, angles, enc_key = siglip2_config(encoder_config)
    cache = FeatureCache(own_cache, [resolve_path(c) for c in caches])
    R, rinfo = cache.get("siglip2_refs", {**enc_key, "refs": sha256_text("\n".join(r["image_id"] for r in refs)), "angles": angles,
                                           "v": stage2.ROT_VERSION})
    cards, names = read_jsonl(Path(kb_root) / CARDS), read_jsonl(Path(kb_root) / NAMES)
    texts, _ = type_text.build(cards, names, types)
    flat = [(t, x["text"]) for t in types for x in texts.get(t, [])]
    E0, tinfo = cache.get("siglip2_texts", {**enc_key, "texts": sha256_text("\n".join(f"{t}\t{s}" for t, s in flat)), "v": type_text.TEXT_VERSION,
                                             "text_preprocess": SIGLIP2_TEXT_PREPROCESS})
    if R.shape[0] != len(refs) * len(angles):
        raise SystemExit(f"reference features {R.shape} do not match {len(refs)} references x {len(angles)} angles")
    return {"fkb": fkb, "types": types, "ref_types": ref_types, "angles": angles, "R": R, "T0": type_text_matrix(E0, flat, types),
            "G": fkb.vectors, "siglip2_cfg": sig, "enc_key": enc_key, "cache": cache,
            "identity": {"fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"], "n_refs": len(refs),
                                      "n_types": len(types)},
                         "dinov2_encoder": fkb.manifest["encoder"], "siglip2": sig, "angles": angles, "rotation_version": stage2.ROT_VERSION,
                         "type_text_version": type_text.TEXT_VERSION, "n_type_texts": len(flat),
                         "reference_features": {k: rinfo.get(k) for k in ("cache_hit", "key", "shape")},
                         "type_text_features": {k: tinfo.get(k) for k in ("cache_hit", "key", "shape")}}}
