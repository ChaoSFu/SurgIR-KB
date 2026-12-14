#!/usr/bin/env python3
"""Phase 10B.9 Stage A: reference provenance trace, rule-based check items and duplicate detection (no model inference).

  python scripts/phase10b9_reference_audit.py          # -> reports/phase10b9_reference_audit.json (local)

Check items are prompts for the human review, never verdicts (protocol section 2.2). Near duplicates: 64-bit dHash under the
0/90/180/270 rotations (min Hamming <= 6) or cached SigLIP2 reference features (max cosine over the rotations >= 0.97).
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import resolve_path, utc_now  # noqa: E402


def name_rule_matches(names: list[str]) -> list[str]:
    """All KB v1 types whose naming rule (match / require / exclude) accepts any of the product names (KB maps to the first)."""
    kb_src = resolve_path("..") / "src"
    if str(kb_src) not in sys.path:
        sys.path.insert(0, str(kb_src))
    from surgir_kb.normalization import names as N
    tax = N.taxonomy()
    hits = []
    for nm in names:
        t = N.normalize_name(nm or "")
        for ty in tax["types"]:
            if t and N._match_type(ty, t) and f"type:{ty['id']}" not in hits:
                hits.append(f"type:{ty['id']}")
    return hits


def flags_for(r: dict, c: dict, eval_merged: set[str], rule_hits: list[str], cross_dup: bool) -> list[str]:
    s = c["stage_a"]
    f = []
    if len(rule_hits) > 1:
        f.append("multi_type_name_match")
    if r["type_id"] in s["generic_types"]:
        f.append("generic_type_mapping")
    if any((p.get("mapping_confidence") not in ("high", None)) or (p.get("matched_on") not in ("name", None)) for p in r["products"]):
        f.append("mapping_low_confidence")
    if r["kb_image_role"] not in s["global_roles"]:
        f.append("kb_role_not_global")
    if (r["source_type"] or "").startswith("official_pdf"):
        f.append("pdf_embedded")
    if len(r["products"]) > 1:
        f.append("shared_by_multiple_skus")
    w, h = r["size"]
    if max(w, h) / max(1, min(w, h)) >= s["extreme_aspect"]:
        f.append("extreme_aspect")
    if min(w, h) < s["low_resolution_short_side"]:
        f.append("low_resolution")
    if r["type_id"] in eval_merged:
        f.append("merged_eval_type")
    if cross_dup:
        f.append("cross_type_duplicate")
    return f


def main() -> int:
    from PIL import Image
    c = K.cfg()
    refs = K.references(c)
    tax = K.taxonomy()
    ev, l1 = tax["eval_type"], tax["type_l1"]
    merged = {t for t in ev if str(ev.get(t, t)).startswith("merged:")}
    # ---- image facts and hashes
    H, pix = [], []
    for r in refs:
        im = Image.open(K.ref_path(r))
        if list(im.size) != r["size"]:
            raise SystemExit(f"{r['rid']}: file size {im.size} differs from the 10B.6 manifest {r['size']}")
        r["mode"] = im.mode
        rgb = im.convert("RGB")
        H.append(K.dhash_rotations(rgb, c["stage_a"]["near_duplicate"]["dhash_bits"]))
        pix.append(rgb)
    # ---- cached SigLIP2 reference features (R12b: 373 x 4 rotations), no inference
    from surgir_bench.retrieval import frozen_r14 as F
    A = F.load_assets(resolve_path(".."), own_cache=None)
    if A["ref_types"] != [r["type_id"] for r in refs]:
        raise SystemExit("R12b reference order differs from the FineG representatives")
    R = np.asarray(A["R"]).reshape(len(refs), len(A["angles"]), -1)
    M = np.max(np.einsum("akd,bd->abk", R, R[:, 0, :]), axis=2)
    M = np.maximum(M, M.T)
    nd = c["stage_a"]["near_duplicate"]
    dc = c["stage_a"]["duplicate_confirmation"]
    pairs = []
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            hd = min(K.min_rot_hamming(H[i], H[j]), K.min_rot_hamming(H[j], H[i]))
            cos = float(M[i, j])
            same_sha = refs[i]["sha256"] == refs[j]["sha256"]
            if not (same_sha or hd <= nd["max_hamming"] or cos >= nd["siglip2_cosine"]):
                continue
            exact = same_sha or (pix[i].size == pix[j].size and np.array_equal(np.asarray(pix[i]), np.asarray(pix[j])))
            ti, tj = refs[i]["type_id"], refs[j]["type_id"]
            ac = K.aspect_change(refs[i]["size"], refs[j]["size"])
            pc = K.pixel_corr(pix[i], pix[j], dc["pixel_size"])
            tier = ("exact" if exact else "near_identical" if (ac <= dc["max_aspect_ratio_change"] and pc >= dc["near_identical_corr"])
                    else "possible_same_source" if (ac <= dc["max_aspect_ratio_change"] and pc >= dc["possible_same_source_corr"])
                    else "similar_appearance" if cos >= nd["siglip2_cosine"] else "hash_only")
            pairs.append({"a": refs[i]["rid"], "b": refs[j]["rid"], "type_a": ti, "type_b": tj, "same_type": ti == tj,
                          "same_eval_type": ev.get(ti, ti) == ev.get(tj, tj), "exact": bool(exact), "dhash_min_hamming": hd,
                          "siglip2_max_cosine": round(cos, 4), "by_dhash": hd <= nd["max_hamming"], "by_siglip2": cos >= nd["siglip2_cosine"],
                          "aspect_change": round(ac, 4), "pixel_corr": round(pc, 4), "tier": tier})
    CONFIRMED = ("exact", "near_identical", "possible_same_source")
    cross = {p[k] for p in pairs if not p["same_type"] and p["tier"] in CONFIRMED for k in ("a", "b")}
    # ---- rule matches, flags
    for r in refs:
        hits = name_rule_matches([p["original_name"] for p in r["products"]])
        r["name_rule_types"] = hits
        r["eval_type"] = ev.get(r["type_id"], r["type_id"])
        r["family"] = l1.get(r["eval_type"])
        r["aspect"] = round(max(r["size"]) / max(1, min(r["size"])), 3)
        r["flags"] = flags_for(r, c, merged, hits, r["rid"] in cross)
        r["duplicates"] = [{"other": p["b"] if p["a"] == r["rid"] else p["a"],
                            **{k: p[k] for k in ("same_type", "exact", "tier", "pixel_corr", "dhash_min_hamming", "siglip2_max_cosine")}}
                           for p in pairs if r["rid"] in (p["a"], p["b"]) and p["tier"] in CONFIRMED]
        r["similar_appearance"] = sorted((p["b"] if p["a"] == r["rid"] else p["a"]) for p in pairs
                                         if r["rid"] in (p["a"], p["b"]) and p["tier"] == "similar_appearance")
    by_type = collections.defaultdict(list)
    for r in refs:
        by_type[r["type_id"]].append(r)
    flag_counts = collections.Counter(f for r in refs for f in r["flags"])
    pri = c["stage_a"]["priority_types"]
    out = {"stage": "p10b9_reference_audit", "created_at": utc_now(), "n_references": len(refs), "n_types": len(by_type),
           "ground_truth_read": False, "retrieval_results_read": False,
           "near_duplicate_rule": nd, "duplicate_confirmation": dc, "duplicate_pairs": [p for p in pairs if p["tier"] != "hash_only"],
           "summary": {"flag_counts": dict(flag_counts),
                       "source_type": dict(collections.Counter(r["source_type"] for r in refs)),
                       "modality": dict(collections.Counter(r["modality"] for r in refs)),
                       "kb_image_role": dict(collections.Counter(r["kb_image_role"] for r in refs)),
                       "kb_role_review_status": dict(collections.Counter(r["kb_role_review_status"] for r in refs)),
                       "mapping_confidence": dict(collections.Counter(p["mapping_confidence"] for r in refs for p in r["products"])),
                       "mapping_status": dict(collections.Counter(p["mapping_status"] for r in refs for p in r["products"])),
                       "refs_per_type": dict(collections.Counter(len(v) for v in by_type.values())),
                       "aspect": K.summary([r["aspect"] for r in refs]), "short_side": K.summary([min(r["size"]) for r in refs]),
                       "candidate_pairs_frozen_rule": len(pairs), "candidates_by_dhash": sum(p["by_dhash"] for p in pairs),
                       "candidates_by_siglip2": sum(p["by_siglip2"] for p in pairs),
                       "tiers": {t: {"pairs": sum(p["tier"] == t for p in pairs), "cross_type": sum(p["tier"] == t and not p["same_type"] for p in pairs),
                                     "cross_eval_type": sum(p["tier"] == t and not p["same_eval_type"] for p in pairs)}
                                 for t in ("exact", "near_identical", "possible_same_source", "similar_appearance", "hash_only")}},
           "priority_types": {t: {"n": len(by_type[t]), "rids": [r["rid"] for r in by_type[t]],
                                  "flag_counts": dict(collections.Counter(f for r in by_type[t] for f in r["flags"]))} for t in pri},
           "references": refs}
    K.write(resolve_path("reports/phase10b9_reference_audit.json"), out)
    print(len(refs), "references;", len(pairs), "candidate pairs;", out["summary"]["tiers"], ";", len(cross), "refs in confirmed cross-type pairs")
    print(dict(flag_counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
