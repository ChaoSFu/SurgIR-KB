"""E4 global recall: candidate instrument types from the FineG knowledge database (inference side, no labels).

Per query: cosine similarity of the top and side query vectors with every representative image (frozen DINOv2,
same vectors as E3), aggregated to canonical KB types (type score = best representative of the type). Keeps the
per-view type rankings, the fused ranking and the margins; ties are broken by type id (stable).
  fusion "mean": type score = max over its representatives of (s_top + s_side) / 2   (identical to E3 / FineG retrieval)
  fusion "rank": reciprocal-rank fusion of the per-view type rankings, 1/(rrf_k + r_top) + 1/(rrf_k + r_side)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common import sha256_file

CANDIDATE_FUSIONS = ("mean", "rank")


def load_query_vectors(path: Path, fineg_manifest: dict, questions_sha256: str) -> tuple[dict[str, np.ndarray], dict[str, int], dict]:
    """The validated query-vector cache written by scripts/retrieve_fineg.py (retrieval/<id>/query_vectors.npz)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"query vectors not found: {path} (run scripts/retrieve_fineg.py, or copy retrieval/<id>/query_vectors.npz)")
    z = np.load(path, allow_pickle=False)
    if str(z["questions_sha256"]) != questions_sha256:
        raise RuntimeError("query vectors were computed for a different benchmark version (questions_sha256 mismatch)")
    if str(z["encoder"]) != json.dumps(fineg_manifest["encoder"], sort_keys=True):
        raise RuntimeError("query vectors were computed with a different encoder than the FineG knowledge database")
    ids = [str(x) for x in z["sample_ids"]]
    qv = {"topCam": z["topCam"].astype(np.float32), "sideView": z["sideView"].astype(np.float32)}
    return qv, {s: i for i, s in enumerate(ids)}, {"path": str(path), "sha256": sha256_file(path), "n": len(ids)}


def _order(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda t: (-scores[t], t))


def rank_types(q_top: np.ndarray, q_side: np.ndarray, vectors: np.ndarray, rep_types: list[str], fusion: str = "mean",
               rrf_k: int = 60) -> dict:
    if fusion not in CANDIDATE_FUSIONS:
        raise ValueError(f"ad_vrag.fusion must be one of {CANDIDATE_FUSIONS}")
    s_top, s_side = vectors @ q_top, vectors @ q_side
    s_img = (s_top + s_side) / 2.0
    best = {"top": {}, "side": {}, "mean": {}}
    best_img: dict[str, int] = {}
    for j, t in enumerate(rep_types):
        for name, s in (("top", s_top), ("side", s_side), ("mean", s_img)):
            if t not in best[name] or s[j] > best[name][t]:
                best[name][t] = float(s[j])
        if t not in best_img or s_img[j] > s_img[best_img[t]] or (s_img[j] == s_img[best_img[t]] and j < best_img[t]):
            best_img[t] = j
    order_top, order_side, order_mean = _order(best["top"]), _order(best["side"]), _order(best["mean"])
    if fusion == "mean":
        fused, fused_scores = order_mean, best["mean"]
    else:
        r_top = {t: i + 1 for i, t in enumerate(order_top)}
        r_side = {t: i + 1 for i, t in enumerate(order_side)}
        fused_scores = {t: 1.0 / (rrf_k + r_top[t]) + 1.0 / (rrf_k + r_side[t]) for t in best["mean"]}
        fused = sorted(fused_scores, key=lambda t: (-fused_scores[t], -best["mean"][t], t))
    cos = best["mean"]
    return {
        "fusion": fusion,
        "fused": [{"rank": i + 1, "type_id": t, "score": round(fused_scores[t], 6), "cosine": round(cos[t], 6), "rep_index": best_img[t]}
                  for i, t in enumerate(fused)],
        "top": [{"rank": i + 1, "type_id": t, "score": round(best["top"][t], 6)} for i, t in enumerate(order_top)],
        "side": [{"rank": i + 1, "type_id": t, "score": round(best["side"][t], 6)} for i, t in enumerate(order_side)],
        "margin": round(fused_scores[fused[0]] - fused_scores[fused[1]], 6) if len(fused) > 1 else None,
        "cosine_margin": round(cos[fused[0]] - cos[fused[1]], 6) if len(fused) > 1 else None,
        "view_top1": {"top": order_top[0], "side": order_side[0]},
    }
