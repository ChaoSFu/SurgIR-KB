#!/usr/bin/env python3
"""Phase 11A.1 section 5: composition of the P03 / P05 pilot items and the expected Phase 11B inference cost (no inference).

  python scripts/phase11a1_composition.py
  -> reports/phase11a1_pilot_items_local.json (local: per item, reads the answer key and the class folders)
     ../reports/phase11a1_pilot_composition.json (committed: aggregates only, no item id -> class mapping)

Folders: benchmark/ground_truth.jsonl (tray / folder); major / minor folders whose images are byte-identical are merged into one
independent folder (benchmark/dataset_audit.json exact duplicate groups, as in Phase 10B.9). ROI availability: cached Qwen
working-end boxes of Phase 10B.6 (dev) / 10B.7 (test), matched by TopCam sha256.
"""
from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a1_common as C1  # noqa: E402
import phase11a_common as C  # noqa: E402
from surgir_bench.common import read_jsonl, sha256_file, utc_now  # noqa: E402


def folder_merge(audit: dict) -> dict:
    same = collections.defaultdict(set)
    for grp in audit["duplicates"]["exact_duplicate_groups"]:
        ks = {(p.split("/")[0].replace("_tray_images_fgvc12", ""), p.split("/")[1]) for p in grp}
        for k in ks:
            same[k] |= ks
    return same


def mcnemar_floor(n: int, alpha: float) -> dict:
    """Exact two-sided McNemar: for each number of discordant pairs d, the smallest b - c (b + c = d) with p <= alpha."""
    rows = []
    for d in range(1, n + 1):
        for c in range(d // 2, -1, -1):
            b = d - c
            if b <= c:
                continue
            p = min(1.0, 2 * sum(math.comb(d, k) for k in range(0, c + 1)) / 2 ** d)
            if p <= alpha:
                rows.append({"discordant": d, "b": b, "c": c, "p": round(p, 4), "net_pp": round(100 * (b - c) / n, 1)})
                break
    best = min(rows, key=lambda r: r["net_pp"]) if rows else None
    return {"n": n, "alpha": alpha, "floor_net_pp": best["net_pp"] if best else None, "floor_case": best,
            "table": [r for r in rows if r["discordant"] in (6, 8, 10, 12, 16, 20, 24, 28)]}


def roi_cache(c1: dict) -> dict:
    out = {}
    for split, d in c1["pilot"]["grounding_cache"].items():
        idx = {q["sha256"]: q["id"] for q in C.read_json(C.resolve_path(d) / "query_index.json")["images"]}
        rows = {r["id"]: r for r in C.read_json(C.resolve_path(d) / "pilot_parsed_a2.json")["rows"]}
        for sh, qid in idx.items():
            reg = ((rows.get(qid) or {}).get("parsed_p2") or {}).get("regions", {}).get("working_end") or {}
            ok = reg.get("status") == "OK" and reg.get("visibility") != "not_visible" and reg.get("bbox")
            out[sh] = {"split": split, "query_id": qid, "working_end_box": bool(ok)}
    return out


def cost(c1: dict, per_pair: dict, attrs: dict) -> dict:
    k = c1["pilot"]["cost"]
    n = sum(p["items"] for p in per_pair.values())
    o = c1["pilot"]["orders"]
    n_attr_all = {pid: len([a for a in v if a["role"] in ("primary", "exploratory")]) for pid, v in attrs.items()}
    n_attr_primary = {pid: len([a for a in v if a["role"] == "primary"]) for pid, v in attrs.items()}
    m07_hi = sum(per_pair[p]["items"] * n_attr_all[p] for p in per_pair)
    m07_lo = sum(per_pair[p]["items"] * n_attr_primary[p] for p in per_pair)
    rows = [("M01", "round1", "full image + candidate names", n * o, 1),
            ("M02", "round1", "full image + names + general (type-level, non-contrastive) definitions", n * o, 1),
            ("M03", "round1", "full image + names + approved contrastive knowledge", n * o, 1),
            ("M04", "round1", "full image, name-blind attribute observation (one call per item) + deterministic mapping", n, 1),
            ("M05", "round2", "full image + automatic ROI (cached Qwen working-end box) + names, no knowledge", n * o, 2),
            ("M06", "round2", "full image + automatic ROI + names + approved contrastive knowledge", n * o, 2),
            ("M07", "round2", "full image + automatic ROI, attribute verification (one call per approved attribute) + deterministic mapping", m07_hi, 2)]
    oracle = [("M05o", "oracle", "as M05 with the human Oracle ROI (diagnostic only)", n * o, 2),
              ("M06o", "oracle", "as M06 with the human Oracle ROI (diagnostic only)", n * o, 2),
              ("M07o", "oracle", "as M07 with the human Oracle ROI (diagnostic only)", m07_hi, 2)]

    def t(calls, imgs, s):
        return calls * s * (k["two_image_factor"] if imgs == 2 else 1.0)

    def table(rr):
        return [{"method": m, "round": r, "condition": d, "calls": n_, "images_per_call": im,
                 "minutes_low": round(t(n_, im, k["seconds_low"]) / 60, 1), "minutes_high": round(t(n_, im, k["seconds_high"]) / 60, 1)} for m, r, d, n_, im in rr]

    main, orc = table(rows), table(oracle)
    tot = lambda tb, f: round(sum(x[f] for x in tb), 1)  # noqa: E731
    return {"assumptions": {**k, "orders": o, "m07_calls_if_only_primary_approved": m07_lo, "m07_calls_if_all_proposed_approved": m07_hi,
                            "new_grounding_calls": 0},
            "main": main, "oracle": orc,
            "totals": {"main_calls": sum(x["calls"] for x in main), "main_minutes": [tot(main, "minutes_low"), tot(main, "minutes_high")],
                       "oracle_calls": sum(x["calls"] for x in orc), "oracle_minutes": [tot(orc, "minutes_low"), tot(orc, "minutes_high")],
                       "all_calls": sum(x["calls"] for x in main + orc),
                       "all_hours": [round((tot(main, "minutes_low") + tot(orc, "minutes_low")) / 60, 2), round((tot(main, "minutes_high") + tot(orc, "minutes_high")) / 60, 2)]}}


def main() -> int:
    c1 = C1.cfg1()
    c = C.load_yaml(C.resolve_path(c1["base_config"]))
    key_path = C.resolve_path(c["items"]["key"]["path"])
    K = C.read_json(key_path)["items"]
    gt = {g["sample_id"]: g for g in read_jsonl(C.resolve_path("benchmark/ground_truth.jsonl"))}
    same = folder_merge(C.read_json(C.resolve_path("benchmark/dataset_audit.json")))
    roi = roi_cache(c1)
    pt = C.pair_types(c)
    kb = {x["pair_id"]: x for x in C.read_jsonl(C.resolve_path(c1["outputs"]["kb_public"]))}
    local, per_pair, attrs = [], {}, {}
    for pid in c1["pilot"]["pairs"]:
        cands = {pt[pid]["eval_a"], pt[pid]["eval_b"]}
        ids = sorted(i for i, k in K.items() if set(k["candidates"].values()) == cands)
        cls = collections.defaultdict(lambda: {"items": 0, "splits": collections.Counter(), "kinds": collections.Counter(), "raw_folders": set(),
                                               "independent_folders": collections.Counter(), "folder_names": set()})
        for iid in ids:
            k = K[iid]
            g = gt[k["sample_id"]]
            raw = (g["tray"], g["folder"])
            ind = "/".join(min(same.get(raw, {raw})))
            r = cls[k["gt_eval_type"]]
            r["items"] += 1
            r["splits"][k["split"]] += 1
            r["kinds"][k["kind"]] += 1
            r["raw_folders"].add("/".join(raw))
            r["independent_folders"][ind] += 1
            r["folder_names"].add(g["folder"])
            local.append({"item": iid, "pair": pid, "gt_eval_type": k["gt_eval_type"], "answer": k["answer"], "split": k["split"], "kind": k["kind"],
                          "sample_id": k["sample_id"], "raw_folder": "/".join(raw), "independent_folder": ind, "top_sha256": k["top_sha256"],
                          "roi_cache": roi.get(k["top_sha256"])})
        dev_f = {x["independent_folder"] for x in local if x["pair"] == pid and x["split"] == "dev"}
        test_items = [x for x in local if x["pair"] == pid and x["split"] == "test"]
        per_pair[pid] = {
            "candidates": sorted(cands), "items": len(ids), "unique_query_images": len({K[i]["top_sha256"] for i in ids}),
            "unique_samples": len({K[i]["sample_id"] for i in ids}), "splits": dict(collections.Counter(K[i]["split"] for i in ids)),
            "kinds": dict(collections.Counter(K[i]["kind"] for i in ids)), "answer_position": dict(collections.Counter(K[i]["answer"] for i in ids)),
            "test_items_whose_folder_also_has_dev_items": sum(1 for x in test_items if x["independent_folder"] in dev_f),
            "roi_cache_working_end_box": sum(1 for x in local if x["pair"] == pid and (x["roi_cache"] or {}).get("working_end_box")),
            "per_class": {t: {"items": r["items"], "splits": dict(r["splits"]), "kinds": dict(r["kinds"]), "raw_folders": len(r["raw_folders"]),
                              "independent_folders": len(r["independent_folders"]), "items_per_independent_folder": sorted(r["independent_folders"].values(), reverse=True),
                              "folder_names": sorted(r["folder_names"])} for t, r in sorted(cls.items())}}
        attrs[pid] = [{"id": a["attribute_id"], "role": a["proposed_role"], "deferred": a["deferred"], "status": a["review_status"]}
                      for a in kb[pid]["discriminative_attributes"]]
    n = sum(p["items"] for p in per_pair.values())
    pub = {"schema": "phase11a1-pilot-composition/v1", "created_at": utc_now(), "inference": "none", "answer_key_read": True,
           "note": "aggregates only; the per-item list (item id, class, folder) stays local",
           "inputs": {"answer_key_sha256": sha256_file(key_path), "kb_version_hash": next(iter(kb.values()))["knowledge_version_hash"]},
           "pairs": per_pair, "total_items": n, "attributes": attrs,
           "power": {"all": mcnemar_floor(n, c1["pilot"]["alpha"]), **{pid: mcnemar_floor(p["items"], c1["pilot"]["alpha"]) for pid, p in per_pair.items()}},
           "cost": cost(c1, per_pair, attrs)}
    C.write(C.resolve_path(c1["outputs"]["composition_local"]), {"created_at": utc_now(), "contains_answer_key": True, "items": local})
    C.write(C.resolve_path(c1["outputs"]["composition_public"]), pub)
    for pid, p in per_pair.items():
        print(pid, p["items"], "items", p["unique_query_images"], "images", p["splits"], {t: (r["items"], r["independent_folders"], r["items_per_independent_folder"]) for t, r in p["per_class"].items()})
    print("power floor", pub["power"]["all"]["floor_net_pp"], "pp; calls", pub["cost"]["totals"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
