#!/usr/bin/env python3
"""Phase 10B.8 hierarchical discrimination bottleneck analysis (docs/phase10b8_protocol.md). RETROSPECTIVE DIAGNOSTIC: reuses the
frozen Phase 10B.7 rankings / class scores, the GT, the taxonomy, cached Phase 8 text embeddings and the KB (read only). No model
inference, no Qwen call, no training, no fusion-weight search; TopCam-only; dev_v2 and test_v2 reported separately.

  python scripts/phase10b8_analysis.py --split dev|test     # -> reports/phase10b8_{split}.json (local)
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402

CONFIG = "configs/phase10b8.yaml"
FINE = {"blade_edge", "jaw_surface", "serration_extent", "serration_pattern", "teeth_pattern", "teeth_size", "tip_profile", "tip_width",
        "toothed", "tying_platform", "tungsten_carbide_inserts"}          # local working-end detail (Phase 8 micro / fine attributes)
LABELS = ("taxonomy_or_annotation_ambiguity", "knowledge_missing", "references_insufficient", "image_information_possibly_insufficient",
          "visual_representation_not_separating", "fusion_ranking_error", "uncertain")


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def w(a: float, b: float) -> float:
    return 1.0 if a > b else (0.5 if a == b else 0.0)


def family_top(ranking: list[str], family, fam, scope: set | None = None) -> str | None:
    """First type of `ranking` (optionally inside `scope`) whose family is `family`."""
    return next((t for t in ranking if (scope is None or t in scope) and fam(t) == family), None)


def probe_top(ranking: list[str], family, fam) -> str:
    """Hierarchical probe: the first type of `ranking` in the predicted family; no filter when the family is unknown."""
    if family is None:
        return ranking[0]
    return family_top(ranking, family, fam) or ranking[0]


def within_family(score: dict, gt_types: set, same: list, cross: list) -> dict:
    """GT (max over its KB types) vs same-family and cross-family negatives; rank among GT types + same-family negatives by the
    frozen order rule (score, then type id)."""
    gs = max(score[t] for t in gt_types)
    out = {"win_same": float(np.mean([w(gs, score[t]) for t in same])) if same else None,
           "win_cross": float(np.mean([w(gs, score[t]) for t in cross])) if cross else None}
    if same:
        top = max(score[t] for t in same)
        out["win_strongest_same"] = w(gs, top)
        out["margin_strongest_same"] = gs - top
    cand = sorted(list(gt_types) + list(same), key=lambda t: (-score[t], t))
    r = next(i + 1 for i, t in enumerate(cand) if t in gt_types)
    out.update(rank=r, rr=1.0 / r, top1=r == 1, top3=r <= 3, top5=r <= 5, n_same=len(same))
    return out


def classify_pair(f: dict) -> list[str]:
    """Rule-based failure labels of a confusion pair (protocol section 7); several labels may apply."""
    lab = []
    if f["merged_type_involved"]:
        lab.append("taxonomy_or_annotation_ambiguity")
    if not f["differing_attributes"] and not f["card_different_attributes"]:
        lab.append("knowledge_missing")
    if f["min_refs"] <= 1 or f["min_photos"] == 0:
        lab.append("references_insufficient")
    obs = [a for a in f["differing_attributes"] if a not in FINE]
    if f["differing_attributes"] and not obs:
        lab.append("image_information_possibly_insufficient")
    vis = [f["branch_win"].get(b) for b in ("raw_i2i", "qwen_i2i_both")]
    if obs and "references_insufficient" not in lab and all(v is not None and v < 0.5 for v in vis):
        lab.append("visual_representation_not_separating")
    singles = [v for b, v in f["branch_win"].items() if b not in ("f_t02", "r14") and v is not None]
    if f["f_t02_errors"] > 0 and any(v >= 0.5 for v in singles):
        lab.append("fusion_ranking_error")
    return lab or ["uncertain"]


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--kb-root", default="..")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(CONFIG))
    fz = cfg["frozen_10b7"][a.split]
    d7 = resolve_path(fz["dir"])
    for k in ("rank_manifest", "type_scores", "query_features"):
        if not sha256_file(d7 / f"{k}.{'json' if k == 'rank_manifest' else 'npz'}").startswith(fz[k]):
            raise SystemExit(f"frozen 10B.7 {k} changed")
    for k, v in cfg["knowledge"].items():
        if not sha256_file(resolve_path(v["path"])).startswith(v["sha256"]):
            raise SystemExit(f"knowledge input {k} changed")
    RUN7 = __import__("run_phase10b7")
    c = RUN7.Ctx(a, a.split)                         # split list, assets (types, references), unique TopCam images
    types, ids = c.types, c.ids
    rm = read_json(d7 / "rank_manifest.json")
    rk = {}
    for n, h in rm["rankings"].items():
        if sha256_file(d7 / "rankings" / f"{n}.jsonl") != h:
            raise SystemExit(f"10B.7 ranking {n} changed")
        rk[n] = {r["sample_id"]: r["ranking"] for r in read_jsonl(d7 / "rankings" / f"{n}.jsonl")}
    Z = np.load(d7 / "type_scores.npz")
    QF = np.load(d7 / "query_features.npz")
    r2u = QF["r2u"]
    # ---- GT and taxonomy
    bench = resolve_path(a.benchmark_root)
    if a.split == "dev":
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != read_json(bench / "dev_v2_ground_truth.manifest.json")["sha256"]:
            raise SystemExit("dev GT does not match its manifest")
    else:
        p = bench / "ground_truth.jsonl"
        if sha256_file(p) != read_json(bench / "benchmark_manifest.json")["files"]["ground_truth.jsonl"]["sha256"]:
            raise SystemExit("ground_truth.jsonl differs from the benchmark manifest")
    want = set(ids)
    gt = {r["sample_id"]: r for r in read_jsonl(p) if r["sample_id"] in want}
    tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
    ev = tax["eval_type"]
    E = lambda t: ev.get(t, t)  # noqa: E731
    fam = lambda t: tax["type_l1"].get(E(t))  # noqa: E731
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    PS = {n: EV.per_sample(rk[n], ids, gtl, tax) for n in rk}
    clusters = defaultdict(list)
    for i, s in enumerate(ids):
        clusters[int(r2u[i])].append(s)
    dclusters = defaultdict(list)
    for s in ids:
        dclusters[cluster_key(gt[s], "duplicate_group")].append(s)
    first = [v[0] for v in clusters.values()]
    nres, seed = int(cfg["evaluation"]["n_resamples"]), int(cfg["evaluation"]["seed"])
    EA = __import__("eval_phase10b6_trackA")
    boot = lambda x, y, cl=None: EA.cluster_bootstrap(x, y, cl or clusters, nres, seed)  # noqa: E731
    res = {"created_at": utc_now(), "split": a.split, "retrospective_diagnostic": True, "n_records": len(ids), "n_unique_topcam_images": len(clusters)}
    # ---- Stage 0
    T, Etxt = c.texts()
    from surgir_bench.knowledge_utilization import scoring as S
    Qraw = QF["raw"]
    txt = {arm: S.text_scores([Qraw], Etxt, types, {"agg": "mean_embedding", "texts": T[arm]}) for arm in ("T02", "T06", "T07")}
    nofam = sorted(t for t in types if fam(t) is None)
    st0 = {"rankings_same_records": all(list(rk[n]) == ids for n in rk) and all(set(v) == set(types) and len(v) == len(types) for n in rk for v in rk[n].values()),
           "type_scores_types_equal": Z["types"].tolist() == types,
           "pred_L1_is_family_of_pred_L2": all(PS[n][s]["pred_L1"] == tax["type_l1"].get(PS[n][s]["pred"]) for n in rk for s in ids),
           "gt_L1_consistent": all(gtl[s]["L1"] == tax["type_l1"].get(gtl[s]["type"]) for s in ids),
           "every_gt_type_in_candidates": all(any(E(t) == gtl[s]["type"] for t in types) for s in ids),
           "scores_finite": all(bool(np.isfinite(Z[k]).all()) for k in ("A00", "A01", "A03", "A04", "R13", "T02", "K00")),
           "T02_recomputed_equals_10B7": float(np.abs(txt["T02"] - Z["T02"]).max()) <= 1e-5,
           "references": len(c.ref_types), "refs_per_type_min_max": [min(Counter(c.ref_types).values()), max(Counter(c.ref_types).values())],
           "types_without_family": nofam, "merged_eval_types": [m["eval_type"] for m in tax["merged_eval_types"]],
           "records_per_unique_image": dict(Counter(len(v) for v in clusters.values())), "duplicate_groups": len(dclusters),
           "eval_types_in_gt": len({gtl[s]["type"] for s in ids}), "families_in_gt": dict(Counter(gtl[s]["L1"] for s in first))}
    res["stage0"] = st0
    # ---- D01 family oracle
    f7 = {s: rk["C07"][s][:10] for s in ids}
    d01 = {}
    for n in cfg["methods_d01"]:
        cor = {s: PS[n][s]["correct"] for s in ids}
        l1 = {s: PS[n][s]["l1_correct"] for s in ids}
        fc = {s: E(family_top(rk[n][s], gtl[s]["L1"], fam) or "") == gtl[s]["type"] for s in ids}
        row = {"L1": round(float(np.mean(list(l1.values()))), 4), "L2": round(float(np.mean(list(cor.values()))), 4),
               "family_conditioned_L2": round(float(np.mean(list(fc.values()))), 4), "cross_family_errors": sum(not l1[s] for s in ids),
               "same_family_errors": sum(l1[s] and not cor[s] for s in ids),
               "L2_given_L1_correct": round(float(np.mean([cor[s] for s in ids if l1[s]])), 4) if any(l1.values()) else None,
               "oracle_gain": boot({s: float(fc[s]) for s in ids}, {s: float(cor[s]) for s in ids})}
        if n in cfg["candidate_scope_methods"]:
            fs = {s: E(family_top(rk[n][s], gtl[s]["L1"], fam, set(f7[s])) or "") == gtl[s]["type"] for s in ids}
            row["family_conditioned_L2_within_F-T02_top10"] = round(float(np.mean(list(fs.values()))), 4)
            row["gt_family_absent_from_F-T02_top10"] = sum(family_top(f7[s], gtl[s]["L1"], fam) is None for s in ids)
        perf = {}
        for F_ in sorted({gtl[s]["L1"] for s in ids}):
            sel = [s for s in ids if gtl[s]["L1"] == F_]
            perf[F_] = {"support": len(sel), "L2": round(float(np.mean([cor[s] for s in sel])), 4), "family_conditioned_L2": round(float(np.mean([fc[s] for s in sel])), 4),
                        "L1": round(float(np.mean([l1[s] for s in sel])), 4), "n_types_in_family": sum(fam(t) == F_ for t in types)}
        row["per_family"] = perf
        d01[n] = row
    res["d01"] = d01
    # ---- D02 intra-family discrimination
    def score_of(b: str, s: str, i: int) -> dict:
        spec = cfg["branches_d02"][b]
        if "rank" in spec:
            r = rk[spec["rank"]][s]
            return {t: -k for k, t in enumerate(r)}
        v = Z[spec["score"]][r2u[i]] if "score" in spec else txt[spec["text_arm"]][r2u[i]]
        return dict(zip(types, v.tolist()))
    branches = list(cfg["branches_d02"])
    per = {b: {} for b in branches}
    for i, s in enumerate(ids):
        g, F_ = gtl[s]["type"], gtl[s]["L1"]
        G = {t for t in types if E(t) == g}
        same = [t for t in types if fam(t) == F_ and E(t) != g]
        cross = [t for t in types if fam(t) != F_]
        top10 = set(f7[s])
        for b in branches:
            sc = score_of(b, s, i)
            x = within_family(sc, G, same, cross)
            G10, same10 = G & top10, [t for t in same if t in top10]
            x10 = within_family(sc, G10, same10, [t for t in top10 if fam(t) != F_]) if G10 and same10 else None
            per[b][s] = {"all": x, "top10": x10}
    agg = lambda b, scope, k: [per[b][s][scope][k] for s in ids if per[b][s][scope] is not None and per[b][s][scope].get(k) is not None]  # noqa: E731
    d02 = {"scope_note": "scope 3 (common evaluable candidates) equals scope 1: every branch scores all 94 types", "branches": {}}
    for b in branches:
        row = {}
        for scope in ("all", "top10"):
            row[scope] = {"n_records": len(agg(b, scope, "rank")), "win_same": round(float(np.mean(agg(b, scope, "win_same"))), 4),
                          "win_cross": round(float(np.mean(agg(b, scope, "win_cross"))), 4) if agg(b, scope, "win_cross") else None,
                          "win_strongest_same": round(float(np.mean(agg(b, scope, "win_strongest_same"))), 4),
                          "family_mrr": round(float(np.mean(agg(b, scope, "rr"))), 4),
                          **{f"top{k}": round(float(np.mean(agg(b, scope, f"top{k}"))), 4) for k in (1, 3, 5)}}
            if "rank" not in cfg["branches_d02"][b]:
                m = agg(b, scope, "margin_strongest_same")
                row[scope]["margin_median"] = round(float(np.median(m)), 5)
                row[scope]["margin_q25_q75"] = [round(float(np.percentile(m, 25)), 5), round(float(np.percentile(m, 75)), 5)]
        ok = [s for s in ids if per[b][s]["all"]["n_same"] > 0]
        row["top1_vs_f_t02_all"] = boot({s: float(per[b][s]["all"]["top1"]) for s in ok}, {s: float(per["f_t02"][s]["all"]["top1"]) for s in ok},
                                        {k: [s for s in v if s in set(ok)] for k, v in clusters.items() if any(s in set(ok) for s in v)})
        d02["branches"][b] = row
    ok = [s for s in ids if per["f_t02"][s]["all"]["n_same"] > 0]
    inter = {}
    for x_ in branches:
        for y_ in branches:
            if x_ < y_:
                A = {s for s in ok if per[x_][s]["all"]["top1"]}
                B = {s for s in ok if per[y_][s]["all"]["top1"]}
                inter[f"{x_}|{y_}"] = {"both": len(A & B), "only_first": len(A - B), "only_second": len(B - A), "neither": len(set(ok) - A - B)}
    d02["top1_intersections_all"] = inter
    d02["records_with_same_family_negatives"] = len(ok)
    d02["any_branch_top1_DIAGNOSTIC"] = round(float(np.mean([any(per[b][s]["all"]["top1"] for b in branches) for s in ok])), 4)
    res["d02"] = d02
    # ---- D03 family-level complementarity and the hierarchical probe
    l1f = {s: PS["C07"][s]["l1_correct"] for s in ids}
    l1c = {s: PS["C10"][s]["l1_correct"] for s in ids}
    pr = {s: E(probe_top(rk["C07"][s], fam(rk["C10"][s][0]), fam)) == gtl[s]["type"] for s in ids}
    c7 = {s: PS["C07"][s]["correct"] for s in ids}
    oracle7 = {s: E(family_top(rk["C07"][s], gtl[s]["L1"], fam) or "") == gtl[s]["type"] for s in ids}
    both = [s for s in ids if l1f[s] and l1c[s]]
    fixed = [s for s in ids if not l1f[s] and l1c[s]]
    d03 = {"l1_table": {"both_correct": len(both), "only_F-T02": sum(l1f[s] and not l1c[s] for s in ids), "only_C10": len(fixed),
                        "neither": sum(not l1f[s] and not l1c[s] for s in ids)},
           "L2_when_both_L1_correct": {"F-T02": round(float(np.mean([c7[s] for s in both])), 4), "C10": round(float(np.mean([PS["C10"][s]["correct"] for s in both])), 4), "n": len(both)},
           "C10_fixes_family": {"n": len(fixed), "C10_L2_correct": sum(PS["C10"][s]["correct"] for s in fixed),
                                "still_same_family_error": sum(not PS["C10"][s]["correct"] for s in fixed)},
           "probe": {"L2": round(float(np.mean(list(pr.values()))), 4), "F-T02_L2": round(float(np.mean(list(c7.values()))), 4),
                     "F-T02_gt_family_oracle_L2": round(float(np.mean(list(oracle7.values()))), 4),
                     "probe_minus_F-T02": boot({s: float(pr[s]) for s in ids}, {s: float(c7[s]) for s in ids}),
                     "probe_minus_F-T02_dup_group": boot({s: float(pr[s]) for s in ids}, {s: float(c7[s]) for s in ids}, dclusters),
                     "correct_excluded_by_wrong_family": sum(c7[s] and not pr[s] for s in ids),
                     "rescued": sum(pr[s] and not c7[s] for s in ids),
                     "c10_family_unknown": sum(fam(rk["C10"][s][0]) is None for s in ids)},
           "note": "exploratory probe on used data; not a confirmatory algorithm; no gate or threshold search"}
    res["d03"] = d03
    # ---- D04 candidate complementarity
    rkk = lambda n, s: PS[n][s]["rank"] or 999  # noqa: E731
    d04 = {}
    for k in (5, 10):
        inF = {s: rkk("C07", s) <= k for s in ids}
        inA = {s: rkk("C05", s) <= k for s in ids}
        un = [len(set(rk["C07"][s][:k]) | set(rk["C05"][s][:k])) for s in ids]
        d04[f"top{k}"] = {"F-T02_recall": round(float(np.mean(list(inF.values()))), 4), "A04_recall": round(float(np.mean(list(inA.values()))), 4),
                          "only_F-T02": sum(inF[s] and not inA[s] for s in ids), "only_A04": sum(inA[s] and not inF[s] for s in ids),
                          "union_recall": round(float(np.mean([inF[s] or inA[s] for s in ids])), 4), "union_mean_size": round(float(np.mean(un)), 2),
                          "added_by_union_records": sum(inA[s] and not inF[s] for s in ids),
                          "C10_recall": round(float(np.mean([rkk("C10", s) <= k for s in ids])), 4)}
    g10 = [s for s in ids if rkk("C07", s) <= 10]
    d04["gt_in_F-T02_top10_but_top1_wrong_share"] = round(float(np.mean([not c7[s] for s in g10])), 4)
    d04["gt_in_F-T02_top10_records"] = len(g10)
    sf = [sum(1 for t in f7[s] if fam(t) == gtl[s]["L1"] and E(t) != gtl[s]["type"]) for s in g10]
    d04["same_family_negatives_in_F-T02_top10"] = {"mean": round(float(np.mean(sf)), 2), "distribution": dict(Counter(sf))}
    d04["gt_family_types_in_F-T02_top10_mean"] = round(float(np.mean([sum(1 for t in f7[s] if fam(t) == gtl[s]["L1"]) for s in g10])), 2)
    res["d04"] = d04
    # ---- D05 confusions
    def conf(n):
        out = Counter()
        for s in ids:
            if not PS[n][s]["correct"]:
                out[(gtl[s]["type"], PS[n][s]["pred"])] += 1
        return out
    CF = {n: conf(n) for n in ("C02", "C05", "C07", "C10")}
    famE = lambda e: tax["type_l1"].get(e)  # noqa: E731
    d05 = {"methods": {}}
    for n, cnt in CF.items():
        same_ = sorted(((g, p_, v) for (g, p_), v in cnt.items() if famE(g) == famE(p_)), key=lambda z: -z[2])
        cross_ = sorted(((g, p_, v) for (g, p_), v in cnt.items() if famE(g) != famE(p_)), key=lambda z: -z[2])
        bidir = sorted({tuple(sorted((g, p_))): cnt[(g, p_)] + cnt[(p_, g)] for (g, p_) in cnt if (p_, g) in cnt}.items(), key=lambda z: -z[1])
        d05["methods"][n] = {"same_family_top": same_[:10], "cross_family_top": cross_[:10], "bidirectional": [[a_, b_, v] for (a_, b_), v in bidir[:8]],
                             "errors_same_family": sum(v for *_, v in same_), "errors_cross_family": sum(v for *_, v in cross_)}

    def delta(new, old, kind):
        out = Counter()
        for s in ids:
            if kind == "introduced" and PS[old][s]["correct"] and not PS[new][s]["correct"]:
                out[(gtl[s]["type"], PS[new][s]["pred"])] += 1
            if kind == "corrected" and not PS[old][s]["correct"] and PS[new][s]["correct"]:
                out[(gtl[s]["type"], PS[old][s]["pred"])] += 1
        return [[g, p_, v] for (g, p_), v in out.most_common(8)] + [["TOTAL", "", sum(out.values())]]
    d05["A04_vs_raw_I2I"] = {"introduced": delta("C05", "C02", "introduced"), "corrected": delta("C05", "C02", "corrected")}
    d05["A04_vs_F-T02"] = {"introduced": delta("C05", "C07", "introduced"), "corrected": delta("C05", "C07", "corrected")}
    comb = Counter()
    for n in cfg["observed_top_pairs"]["methods"]:
        comb.update(CF[n])
    observed = [list(k) for k, _ in comb.most_common(int(cfg["observed_top_pairs"]["per_split"]))]
    focus = [list(p_) for p_ in cfg["focus_pairs"]] + [p_ for p_ in observed if p_ not in [list(q) for q in cfg["focus_pairs"]]]
    # pair-level branch behaviour (GT queries of g; confuser score = max over the confuser's KB types)
    pairs = []
    for g, p_ in focus:
        Gq = [(i, s) for i, s in enumerate(ids) if gtl[s]["type"] == g]
        Gt, Pt = [t for t in types if E(t) == g], [t for t in types if E(t) == p_]
        bw = {}
        for b in branches:
            v = []
            for i, s in Gq:
                sc = score_of(b, s, i)
                v.append(w(max(sc[t] for t in Gt), max(sc[t] for t in Pt)))
            bw[b] = round(float(np.mean(v)), 4) if len(Gq) >= int(cfg["thresholds"]["min_pair_queries"]) else None
        pairs.append({"gt": g, "confuser": p_, "same_family": famE(g) == famE(p_), "gt_family": famE(g), "confuser_family": famE(p_),
                      "gt_queries": len(Gq), "unique_images": len({int(r2u[i]) for i, _ in Gq}),
                      "errors": {n: CF[n][(g, p_)] for n in CF}, "reverse_errors": {n: CF[n][(p_, g)] for n in CF},
                      "branch_win": bw, "gt_kb_types": Gt, "confuser_kb_types": Pt, "predefined": [g, p_] in [list(q) for q in cfg["focus_pairs"]]})
    d05["focus_pairs"] = pairs
    res["d05"] = d05
    res["per_record"] = {s: {"gt": gtl[s]["type"], "gt_L1": gtl[s]["L1"], "image": int(r2u[i]),
                             "rank": {n: PS[n][s]["rank"] for n in ("C02", "C05", "C07", "C10", "C11")},
                             "pred": {n: PS[n][s]["pred"] for n in ("C02", "C05", "C07", "C10", "C11")},
                             "C10_family": fam(rk["C10"][s][0]), "probe_correct": pr[s]} for i, s in enumerate(ids)}
    write_json(resolve_path(f"reports/phase10b8_{a.split}.json"), res)
    print(a.split, "stage0", {k: v for k, v in st0.items() if isinstance(v, bool)})
    print({n: (d01[n]["L2"], d01[n]["family_conditioned_L2"]) for n in d01})
    return 0


if __name__ == "__main__":
    sys.exit(main())
