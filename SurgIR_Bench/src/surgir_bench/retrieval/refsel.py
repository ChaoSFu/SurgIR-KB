"""Query-conditioned reference selection (multimodal retrieval study, phase 3, D1). No GT, no new encoder.

For one query and one candidate type, every FineG representative of that type is scored with the frozen R12b SigLIP2
features of the same reference image:
  topCam_similarity    max over the 4 lossless rotations of the reference (R12b's rotation-aware top-view channel)
  sideView_similarity  the unrotated reference (as R12b's side-view channel)
  reference_score      mean(topCam_similarity, sideView_similarity) - both on the SAME reference id
The reference with the highest reference_score is chosen; ties go to the lower rank_in_type, then the image id.
(R12b itself scores a type by its best top-view reference and its best side-view reference, which may differ.)
"""
from __future__ import annotations

import numpy as np

REFSEL_VERSION = "refsel_v1"


def reference_scores(S_rot: np.ndarray, S_side: np.ndarray, angles: list[int]) -> dict[str, np.ndarray]:
    """S_rot [queries, refs, angles] (top view against rotated references), S_side [queries, refs] (side view against the
    unrotated references) -> per query and reference: top, side, matched rotation (degrees), score."""
    a = np.argmax(S_rot, axis=2)
    top = np.take_along_axis(S_rot, a[..., None], axis=2)[..., 0]
    return {"top": top, "side": S_side, "rotation": np.asarray(angles)[a], "score": (top + S_side) / 2.0}


def select(scores: dict[str, np.ndarray], i: int, refs: list[dict], cols: list[int]) -> dict:
    """Best reference among columns `cols` (one type's representatives) for query i; fixed tie-break."""
    best = sorted(cols, key=lambda k: (-float(scores["score"][i, k]), int(refs[k]["rank_in_type"]), refs[k]["image_id"]))[0]
    r = refs[best]
    return {"reference_image_id": r["image_id"], "file": r["file"], "sha256": r["sha256"], "rank_in_type": r["rank_in_type"],
            "product_ids": r.get("product_ids") or [], "source_ids": sorted({p.split(":", 1)[0] for p in r.get("product_ids") or []}),
            "source_type": r.get("source_type"), "image_type": r.get("modality"),
            "topCam_similarity": round(float(scores["top"][i, best]), 6), "sideView_similarity": round(float(scores["side"][i, best]), 6),
            "matched_rotation": int(scores["rotation"][i, best]), "reference_score": round(float(scores["score"][i, best]), 6),
            "n_references_of_type": len(cols)}


def select_all(scores: dict[str, np.ndarray], refs: list[dict], types: list[str]) -> list[dict[str, dict]]:
    """-> per query {type_id: selection (+ the fixed rank-0 reference id and whether the choice differs)}."""
    by_type: dict[str, list[int]] = {}
    for k, r in enumerate(refs):
        by_type.setdefault(r["type_id"], []).append(k)
    fixed = {t: min(cols, key=lambda k: (int(refs[k]["rank_in_type"]), refs[k]["image_id"])) for t, cols in by_type.items()}
    out = []
    for i in range(scores["score"].shape[0]):
        row = {}
        for t in types:
            cols = by_type.get(t)
            if not cols:
                row[t] = {"fallback": "no FineG reference of this type"}
                continue
            s = select(scores, i, refs, cols)
            s["fixed_reference_image_id"] = refs[fixed[t]]["image_id"]
            s["differs_from_fixed"] = s["reference_image_id"] != s["fixed_reference_image_id"]
            row[t] = s
        out.append(row)
    return out
