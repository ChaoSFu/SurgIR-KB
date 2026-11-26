"""FAISS indices over the DINOv2 vectors + visual confusable-type discovery.

Indices: exact inner-product search (IndexFlatIP) on L2-normalised vectors (= cosine). The KB is small
(thousands of views), so exact search is used; switch to IVF/HNSW only if it grows by orders of magnitude.

Visual confusables (candidate generation only - never knowledge by itself):
  * per modality (photo / illustration, to avoid ranking by rendering style), one centroid per canonical
    type from its whole-instrument views (views linked to >1 type and pHash near-duplicates of views of
    another type are excluded);
  * for each type, the most similar other types (top-k) whose cosine stands out from that type's
    similarity distribution (z >= min_z) become candidate pairs for discriminative mining.
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from ..common.core import Config, read_jsonl, utc_now, write_json, write_jsonl
from .embed import l2n, out_dir, vision_config

log = logging.getLogger("surgir_kb.vision")


def build_indices(cfg: Config) -> dict:
    import faiss
    vcfg = vision_config()
    od = out_dir(vcfg)
    stats = {}
    for name in ("global", "part"):
        vf = od / f"{name}_vectors.npy"
        if not vf.exists():
            continue
        vecs = np.load(vf).astype("float32")
        index = faiss.IndexFlatIP(vecs.shape[1])
        if len(vecs):
            index.add(vecs)
        faiss.write_index(index, str(od / f"{name}.faiss"))
        stats[name] = {"ntotal": int(index.ntotal), "dim": int(vecs.shape[1])}
    return stats


def search(name: str, query: np.ndarray, k: int = 10) -> list[list[tuple[int, float]]]:
    """Exact cosine search. Uses the FAISS index; if torch is already loaded in this process, an exact
    NumPy inner product over the same L2-normalised vectors is used instead (identical ranking to
    IndexFlatIP) - torch and faiss ship separate OpenMP runtimes that abort when loaded together on macOS."""
    import sys
    od = out_dir(vision_config())
    q = np.asarray(query, dtype="float32")
    q = q.reshape(1, -1) if q.ndim == 1 else q
    if "torch" in sys.modules:
        vecs = np.load(od / f"{name}_vectors.npy")
        S = q @ vecs.T
        I = np.argsort(-S, axis=1)[:, :k]
        return [[(int(i), float(S[r, i])) for i in I[r]] for r in range(len(q))]
    import faiss
    index = faiss.read_index(str(od / f"{name}.faiss"))
    D, I = index.search(q, k)
    return [[(int(i), float(d)) for i, d in zip(ii, dd) if i >= 0] for ii, dd in zip(I, D)]


def load_rows(name: str) -> list[dict]:
    return read_jsonl(out_dir(vision_config()) / f"{name}_rows.jsonl")


def visual_confusables(cfg: Config) -> dict:
    vcfg = vision_config()
    ccfg = vcfg["confusables"]
    od = out_dir(vcfg)
    vecs = np.load(od / "global_vectors.npy")
    rows = load_rows("global")
    view_type = {r["image_id"]: (r["type_ids"][0] if len(r["type_ids"]) == 1 else None) for r in rows}
    by = defaultdict(list)          # (modality, type) -> row indices
    for i, r in enumerate(rows):
        if len(r["type_ids"]) != 1:
            continue                # shared across types / unmapped
        t = r["type_ids"][0]
        if any(view_type.get(n) not in (None, t) for n in r.get("near_duplicate_of") or []):
            continue                # near-duplicate of another type's view: not independent evidence
        by[(r["modality"], t)].append(i)
    pairs: dict[tuple[str, str], dict] = {}
    stats = defaultdict(int)
    for modality in ("photo", "illustration"):
        types = sorted(t for (m, t), idx in by.items() if m == modality and len(idx) >= int(ccfg["min_images_per_type"]))
        if len(types) < 3:
            continue
        C = l2n(np.stack([vecs[by[(modality, t)]].mean(axis=0) for t in types]))
        S = C @ C.T
        stats[f"types_{modality}"] = len(types)
        for a_i, a in enumerate(types):
            sims = np.delete(S[a_i], a_i)
            mu, sd = float(sims.mean()), float(sims.std() or 1e-6)
            order = [j for j in np.argsort(-S[a_i]) if j != a_i][: int(ccfg["top_k_per_type"])]
            for j in order:
                z = (float(S[a_i, j]) - mu) / sd
                if z < float(ccfg["min_z"]) or float(S[a_i, j]) < float(ccfg.get("min_cosine", 0.0)):
                    continue
                b = types[j]
                key = tuple(sorted((a, b)))
                cur = pairs.get(key)
                rec = {"type_a": key[0], "type_b": key[1], "cosine": round(float(S[a_i, j]), 4), "z": round(z, 2),
                       "modality": modality, "n_views_a": len(by[(modality, key[0])]), "n_views_b": len(by[(modality, key[1])]),
                       "proposed_by": a}
                if cur is None or rec["z"] > cur["z"]:
                    pairs[key] = rec
    out = sorted(pairs.values(), key=lambda r: (-r["z"], r["type_a"]))
    for r in out:
        r.update(method=f"dinov2 centroid cosine ({vcfg['model_id']}@{str(vcfg.get('revision'))[:8]}, {vcfg['feature']})",
                 status="candidate_only", created_at=utc_now())
    write_jsonl(od / "visual_confusables.jsonl", out)
    stats["pairs"] = len(out)
    return dict(stats)


def run_vision(cfg: Config, action: str) -> dict:
    res = {}
    if action in ("embed", "all"):
        from .embed import run_embed
        res["embed"] = run_embed(cfg)
        if action == "all":
            # build the FAISS side in a fresh process (torch + faiss OpenMP runtimes must not share a process)
            import json as _json
            import subprocess
            import sys
            for step in ("index", "confusables"):
                out = subprocess.run([sys.executable, "-m", "surgir_kb", "--log-level", "WARNING", "vision", step],
                                     capture_output=True, text=True, check=True).stdout
                res.update(_json.loads(out[out.index("{"):]))
            return res
    if action in ("index", "all"):
        res["index"] = build_indices(cfg)
    if action in ("confusables", "all"):
        res["confusables"] = visual_confusables(cfg)
    return res
