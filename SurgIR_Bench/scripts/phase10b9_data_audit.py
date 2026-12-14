#!/usr/bin/env python3
"""Phase 10B.9 Stage E: metric-learning data feasibility (no training, no model inference).

  python scripts/phase10b9_data_audit.py      # -> reports/phase10b9_data_audit.json (local)

The benchmark has no instrument-instance id. Reported: class folders (tray) per evaluation type, captures per folder, major / minor
tray duplicates, dev_v2 / test_v2 sharing of class folders and capture indices, exact and near duplicates across the splits (dHash on
TopCam and side view; cached SigLIP2 TopCam features), within-folder vs between-folder TopCam similarity of the same type, and the
naming structure of the raw `major/` image set. "One class folder = one physical instrument" stays a hypothesis.
"""
from __future__ import annotations

import ast
import collections
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, read_jsonl, resolve_path, utc_now  # noqa: E402

RAW_PAT = re.compile(r"^(.+?)_(\d+)_(\d+)_(\d+)\.(jpg|png)$")


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main() -> int:
    from PIL import Image
    c = K.cfg()
    I = c["inputs"]
    gt = {g["sample_id"]: g for g in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path("benchmark/questions.jsonl"))}
    audit = read_json(K.checked(I["dataset_audit"]))
    tax = K.taxonomy()
    RUN7 = __import__("run_phase10b7")
    P8 = {s: read_json(K.checked(I["phase10b8"][s]))["per_record"] for s in ("dev", "test")}
    split_ids = {s: RUN7.Ctx(K.args_ns(), s).ids for s in ("dev", "test")}
    data_root = resolve_path("FGVC12_CVPR2025_Datasets")
    # ---- records -> folder, capture index, eval type
    rec = {}
    for s, ids in split_ids.items():
        for sid in ids:
            g = gt[sid]
            imgs = {x["view"]: x for x in qs[sid]["images"]}
            cap = int(re.match(r"(\d+)_", Path(imgs["topCam"]["path"]).name).group(1))
            rec[sid] = {"split": s, "tray": g["tray"], "folder": g["folder"], "class_id": g["class_id"], "capture": cap,
                        "eval_type": P8[s][sid]["gt"], "top": imgs["topCam"], "side": imgs["sideView"], "duplicate_group": g.get("duplicate_group")}
    # ---- folder identity across trays: folders whose images are byte-identical (major / minor duplicates)
    exact_groups = audit["duplicates"]["exact_duplicate_groups"]
    same = collections.defaultdict(set)
    for grp in exact_groups:
        ks = {(p.split("/")[0].replace("_tray_images_fgvc12", ""), p.split("/")[1]) for p in grp}
        for k in ks:
            same[k] |= ks
    def folder_key(r):  # noqa: E306
        k = (r["tray"], r["folder"])
        return min(same.get(k, {k}))
    per_type = collections.defaultdict(lambda: {"folders": set(), "folder_keys": set(), "dev_images": set(), "test_images": set(), "classes": set()})
    for sid, r in rec.items():
        t = per_type[r["eval_type"]]
        t["folders"].add(f"{r['tray']}/{r['folder']}")
        t["folder_keys"].add("/".join(folder_key(r)))
        t["classes"].add(r["class_id"])
        t[f"{r['split']}_images"].add(r["top"]["sha256"])
    fk_split = collections.defaultdict(lambda: {"dev": set(), "test": set()})
    for sid, r in rec.items():
        fk_split["/".join(folder_key(r))][r["split"]].add(r["capture"])
    shared = [k for k, v in fk_split.items() if v["dev"] and v["test"]]
    cap_overlap = [k for k, v in fk_split.items() if v["dev"] & v["test"]]
    types_tab = {}
    for e, t in sorted(per_type.items()):
        fks = sorted(t["folder_keys"])
        types_tab[e] = {"family": tax["type_l1"].get(e), "folders_raw": sorted(t["folders"]), "independent_folders": len(fks),
                        "folders_in_both_splits": sum(1 for k in fks if k in shared), "dev_images": len(t["dev_images"]), "test_images": len(t["test_images"]),
                        "classes": sorted(t["classes"])}
    # ---- duplicates across the splits (TopCam / side view dHash; TopCam SigLIP2 cached features)
    dh = {}
    for sid, r in rec.items():
        for v in ("top", "side"):
            sha = r[v]["sha256"]
            if sha not in dh:
                dh[sha] = K.dhash(Image.open(data_root / r[v]["path"]).convert("RGB"))
    nd = c["stage_e"]["near_duplicate"]
    cross = {}
    for v in ("top", "side"):
        dv = {rec[s][v]["sha256"] for s in split_ids["dev"]}
        tv = {rec[s][v]["sha256"] for s in split_ids["test"]}
        exact = dv & tv
        near = [(a, b, K.hamming(dh[a], dh[b])) for a in tv for b in dv if a != b and K.hamming(dh[a], dh[b]) <= nd["dhash_max_hamming"]]
        cross[v] = {"dev_unique": len(dv), "test_unique": len(tv), "exact_shared": len(exact), "near_pairs_dhash": len(near),
                    "test_images_with_near_dev": len({a for a, _, _ in near})}
    feats = {}
    for s in ("dev", "test"):
        z = np.load(resolve_path(I["frozen_10b7"][s]["dir"]) / "query_features.npz")
        feats[s] = (z["raw"], [str(x) for x in z["sha"]])
    Dv, Ds = feats["dev"]
    Tv, Ts = feats["test"]
    Mx = Tv @ Dv.T
    best = Mx.max(axis=1)
    cross["top"]["siglip2_max_cos_test_to_dev"] = K.summary(best.tolist())
    cross["top"]["test_images_siglip2_ge_thr"] = int((best >= nd["siglip2_cosine"]).sum())
    cross["top"]["test_images_siglip2_ge_thr_excluding_exact"] = int(sum(1 for i, x in enumerate(best) if x >= nd["siglip2_cosine"] and Ts[i] not in set(Ds)))
    # ---- within-folder vs between-folder similarity (TopCam, same evaluation type; all records of both splits)
    sha_vec = {sh: v for (V, S) in feats.values() for sh, v in zip(S, V)}
    by_folder = collections.defaultdict(set)
    for r in rec.values():
        by_folder[("/".join(folder_key(r)), r["eval_type"])].add(r["top"]["sha256"])
    within, between = [], []
    keys = list(by_folder)
    for i, ka in enumerate(keys):
        A = np.stack([sha_vec[x] for x in by_folder[ka]])
        if len(A) > 1:
            m = A @ A.T
            within += m[np.triu_indices(len(A), 1)].tolist()
        for kb in keys[i + 1:]:
            if kb[1] == ka[1]:
                B = np.stack([sha_vec[x] for x in by_folder[kb]])
                between += (A @ B.T).flatten().tolist()
    # ---- raw `major/` set: SKU_a_b_c naming, mapping to class folders
    mp = (data_root / "major_class_name_mapping.json").read_text()
    labels = ast.literal_eval(mp[mp.index("{"):mp.rindex("}") + 1])
    raw_dir = data_root / "major"
    sku = collections.defaultdict(list)
    for f in sorted(p.name for p in raw_dir.iterdir()):
        m = RAW_PAT.match(f)
        if m:
            sku[m.group(1)].append((int(m.group(2)), int(m.group(3)), int(m.group(4))))
    folder_norm = {norm_name(f): f for f in {r["folder"] for r in rec.values() if r["tray"] == "major"}}
    sku_map = {}
    for k, v in sku.items():
        lab = labels.get(k)
        sku_map[k] = {"label": lab, "folder": folder_norm.get(norm_name(lab or "")), "images": len(v),
                      "a_values": sorted({x[0] for x in v}), "b_values": sorted({x[1] for x in v}),
                      "per_a": dict(collections.Counter(x[0] for x in v)), "per_b": dict(collections.Counter(x[1] for x in v))}
    with Image.open(next(raw_dir.iterdir())) as im0:
        raw_size = list(im0.size)
    out = {"stage": "p10b9_data_audit", "created_at": utc_now(), "training": False, "model_forward_passes": 0,
           "dataset": {"class_folders": audit["totals"]["class_folders"], "images": audit["totals"]["images"], "pairs": audit["totals"]["valid_pairs"],
                       "image_size": audit["image_dimensions"], "exact_duplicate_groups": len(exact_groups),
                       "captures_per_folder": dict(collections.Counter(f["valid_pairs"] for f in audit["per_folder"]))},
           "splits": {s: {"records": len(ids), "unique_topcam": len({rec[x]["top"]["sha256"] for x in ids}),
                          "folders": len({"/".join(folder_key(rec[x])) for x in ids}),
                          "eval_types": len({rec[x]["eval_type"] for x in ids})} for s, ids in split_ids.items()},
           "folder_sharing": {"folders_total": len(fk_split), "folders_in_both_splits": len(shared),
                              "folders_same_capture_index_in_both": len(cap_overlap),
                              "captures_per_folder_dev": K.summary([len(v["dev"]) for v in fk_split.values() if v["dev"]]),
                              "captures_per_folder_test": K.summary([len(v["test"]) for v in fk_split.values() if v["test"]])},
           "cross_split_duplicates": cross,
           "similarity_same_type": {"within_folder": K.summary(within), "between_folders": K.summary(between),
                                    "n_within": len(within), "n_between": len(between)},
           "per_eval_type": types_tab,
           "raw_major_set": {"images": sum(len(v) for v in sku.values()), "skus": len(sku), "image_size": raw_size,
                             "skus_mapped_to_benchmark_folder": sum(1 for v in sku_map.values() if v["folder"]),
                             "a_values_per_sku": dict(collections.Counter(len(v["a_values"]) for v in sku_map.values())),
                             "b_values_per_sku": dict(collections.Counter(len(v["b_values"]) for v in sku_map.values())), "per_sku": sku_map}}
    K.write(resolve_path("reports/phase10b9_data_audit.json"), out)
    print("folders", len(fk_split), "in both splits", len(shared), "same capture index", len(cap_overlap))
    print("cross-split", {v: {k: x for k, x in cross[v].items() if not isinstance(x, dict)} for v in cross})
    print("similarity within", out["similarity_same_type"]["within_folder"].get("median"), "between", out["similarity_same_type"]["between_folders"].get("median"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
