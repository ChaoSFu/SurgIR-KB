#!/usr/bin/env python3
"""Phase 10B.5 Stage 1 evaluation side: the only Phase 10B.5 code that reads class GT (docs/phase10b5_protocol.md).

  python scripts/eval_phase10b5.py stage0   # evidence feasibility audit (coverage of GT / candidates by pilot references)
  python scripts/eval_phase10b5.py full     # pairwise GT-vs-other evaluation of V00-V07, primary comparisons, decision

Pairwise: GT type score > other -> 1, equal -> 0.5, lower -> 0; per unique TopCam image the mean over its pairs, then the
mean over images. Primary comparisons on the common subset C, clustered bootstrap over unique images (only when the
pre-registered minimum sample is met; otherwise descriptive counts only and the decision is INCONCLUSIVE).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

CONFIG = "configs/phase10b5.yaml"
ARMS = ("V00", "V01", "V02", "V03", "V04", "V05", "V06", "V07")
METRICS = {"gt_vs_other": lambda e: True, "same_family": lambda e: e["same_family"], "gt_vs_wrong_top1": lambda e: e["top1"]}


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def win(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return 1.0 if a > b else (0.5 if a == b else 0.0)


def pairs_for(head: list[str], g: str, ev: dict, fam, has_ref) -> tuple[str | None, list[dict]]:
    """GT representative = best-ranked Top-10 KB type of the GT evaluation type with a pilot reference; pairs with every
    other-evaluation-type Top-10 candidate that has a pilot reference."""
    e = lambda t: ev.get(t, t)  # noqa: E731
    gr = next((t for t in head if e(t) == g and has_ref(t)), None)
    if gr is None:
        return None, []
    top1_wrong = e(head[0]) != g
    out = [{"gt": gr, "other": t, "rank_gt": head.index(gr) + 1, "rank_other": head.index(t) + 1, "same_family": fam(t) == fam(gr),
            "top1": top1_wrong and t == head[0]} for t in head if e(t) != g and has_ref(t)]
    return gr, out


def agg(units: dict[str, list[dict]], m: str, pred=lambda e: True, need=()) -> dict:
    per, npairs = [], 0
    for _, ents in units.items():
        v = [x["w"][m] for x in ents if pred(x) and x["w"].get(m) is not None and all(x["w"].get(n) is not None for n in need)]
        if v:
            per.append(float(np.mean(v)))
            npairs += len(v)
    return {"win": round(float(np.mean(per)), 4) if per else None, "units": len(per), "pairs": npairs}


def compare(units: dict[str, list[dict]], a: str, b: str, n_res: int, seed: int, bootstrap: bool, pred=lambda e: True) -> dict:
    diffs, corr, corrupt, npairs = [], 0, 0, 0
    for _, ents in units.items():
        d = [(x["w"][a], x["w"][b]) for x in ents if pred(x) and x["w"].get(a) is not None and x["w"].get(b) is not None]
        if d:
            diffs.append(float(np.mean([p - q for p, q in d])))
            corr += sum(p == 1.0 and q == 0.0 for p, q in d)
            corrupt += sum(p == 0.0 and q == 1.0 for p, q in d)
            npairs += len(d)
    if not diffs:
        return {"evaluated": False, "units": 0, "pairs": 0}
    x = np.array(diffs)
    out = {"evaluated": True, "diff": round(float(x.mean()), 4), "units": len(x), "pairs": npairs, "corrected": corr, "corrupted": corrupt,
           "units_positive": int((x > 0).sum()), "units_negative": int((x < 0).sum()), "units_zero": int((x == 0).sum())}
    if bootstrap:
        rng = np.random.default_rng(seed)
        bs = x[rng.integers(0, len(x), size=(n_res, len(x)))].mean(1)
        out["ci95"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        out["p"] = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1.0 / n_res)
    return out


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, prev = {}, 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = round(prev, 6)
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    # average ranks for ties
    for arr, src in ((rx, np.array(x)), (ry, np.array(y))):
        for v in np.unique(src):
            m = src == v
            arr[m] = arr[m].mean()
    if rx.std() == 0 or ry.std() == 0:
        return None
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


# ---------------------------------------------------------------------------------------------------- context
class Ev:
    def __init__(self, a):
        self.cfg = load_yaml(resolve_path(CONFIG))
        for k, v in self.cfg["inputs"].items():
            if not sha256_file(resolve_path(v["path"])).startswith(v["sha256"]):
                raise SystemExit(f"frozen input {k} changed")
        self.out = resolve_path(self.cfg["out_dir"])
        self.B = read_json(self.out / "boxes.json")
        if self.B["ground_truth_read"] or self.B["inputs"] != {k: sha256_file(resolve_path(v["path"])) for k, v in self.cfg["inputs"].items()}:
            raise SystemExit("boxes.json is not the GT-free output of these inputs")
        bench = resolve_path(a.benchmark_root)
        sl = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(sl)
        self.rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(self.cfg["inputs"]["f_t02_ranking"]["path"]))}
        self.k = int(self.cfg["candidates"]["top_k"])
        gman = read_json(bench / "dev_v2_ground_truth.manifest.json")
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != gman["sha256"] or gman["sample_list_sha256"] != sha256_file(sl):
            raise SystemExit("dev GT does not match its manifest")
        gt = {r["sample_id"]: r for r in read_jsonl(p)}
        self.tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
        self.ev = self.tax["eval_type"]
        self.gtl = {s: U.gt_labels(gt[s], self.tax) for s in self.ids}
        self.fam = lambda t: self.tax["type_l1"].get(self.ev.get(t, t))  # noqa: E731
        self.Q = [x for x in self.B["images"] if x["kind"] == "query"]
        self.R = [x for x in self.B["images"] if x["kind"] == "reference"]
        box_arms = ("V00", "V01", "V02", "V03", "V04", "V05")
        self.n_refs = Counter(x["type_id"] for x in self.R)
        self.n_common = Counter(x["type_id"] for x in self.R if all(x["boxes"][m] is not None for m in box_arms))
        self.q_common = {q["id"]: all(q["boxes"][m] is not None for m in box_arms) for q in self.Q}

    def gt_of(self, q: dict) -> str:
        gs = {self.gtl[s]["type"] for s in q["records"]}
        if len(gs) != 1:
            raise SystemExit(f"{q['id']}: records of one TopCam image disagree on GT")
        return gs.pop()

    def universe(self) -> dict[str, dict]:
        out = {}
        for q in self.Q:
            head = self.rk[q["first_record"]][: self.k]
            g = self.gt_of(q)
            gr, U_ = pairs_for(head, g, self.ev, self.fam, lambda t: self.n_refs[t] > 0)
            common = self.q_common[q["id"]] and gr is not None and self.n_common[gr] > 0
            for e in U_:
                e["common"] = common and self.n_common[e["other"]] > 0
            out[q["id"]] = {"head": head, "gt": g, "gt_rep": gr, "gt_in_top10": any(self.ev.get(t, t) == g for t in head),
                            "gt_has_pilot_ref": any(self.n_refs[t] > 0 for t in self.n_refs if self.ev.get(t, t) == g),
                            "ranking_identical": all(self.rk[s][: self.k] == head for s in q["records"]), "pairs": U_}
        return out


# ---------------------------------------------------------------------------------------------------- stage 0
def stage0(a) -> int:
    E = Ev(a)
    from surgir_bench.retrieval import frozen_r14 as F
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    kb_refs = Counter(r["type_id"] for r in fkb.reps)
    by_type_ids = defaultdict(list)
    for r in fkb.reps:
        by_type_ids[r["type_id"]].append(r["image_id"])
    Uv = E.universe()
    mins = E.cfg["evaluation"]["min_sample"]

    def count(pred):
        imgs = [i for i, u in Uv.items() if any(pred(e) for e in u["pairs"])]
        return {"pairs": sum(pred(e) for u in Uv.values() for e in u["pairs"]), "unique_images": len(imgs)}

    res = {"created_at": utc_now(), "exploratory": True, "n_queries": len(E.Q), "n_references": len(E.R),
           "records_consistent": {"ranking": all(u["ranking_identical"] for u in Uv.values()), "gt": True},
           "queries_gt_has_pilot_reference": sum(u["gt_has_pilot_ref"] for u in Uv.values()),
           "queries_gt_in_top10": sum(u["gt_in_top10"] for u in Uv.values()),
           "queries_gt_in_top10_and_gt_rep_has_pilot_reference": sum(u["gt_rep"] is not None for u in Uv.values()),
           "queries_top1_correct": sum(E.ev.get(u["head"][0], u["head"][0]) == u["gt"] for u in Uv.values()),
           "U": count(lambda e: True), "C": count(lambda e: e["common"]),
           "U_same_family": count(lambda e: e["same_family"]), "C_same_family": count(lambda e: e["common"] and e["same_family"]),
           "U_wrong_top1": count(lambda e: e["top1"]), "C_wrong_top1": count(lambda e: e["common"] and e["top1"]),
           "references": {"pilot_kb_types": len(E.n_refs), "pilot_refs_per_type": dict(Counter(E.n_refs.values())),
                          "human_working_end_coverage": [sum(x["boxes"]["V05"] is not None for x in E.R), len(E.R)],
                          "qwen_working_end_coverage": [sum(x["boxes"]["V03"] is not None for x in E.R), len(E.R)],
                          "common_eligible_references": sum(E.n_common.values())},
           "candidate_types_top10_with_pilot_reference": [sum(E.n_refs[t] > 0 for u in Uv.values() for t in u["head"]), len(Uv) * E.k]}
    # references that would have to be localized (Qwen) and reviewed to make the pairs evaluable
    need_a, need_b = set(), set()
    for u in Uv.values():
        if not u["gt_in_top10"]:
            continue
        g = u["gt"]
        grank = next(t for t in u["head"] if E.ev.get(t, t) == g)
        wrong = next(t for t in u["head"] if E.ev.get(t, t) != g)
        need_a |= {t for t in (grank, wrong) if E.n_refs[t] == 0}
        need_b |= {t for t in u["head"] if E.n_refs[t] == 0}
    res["needed_references"] = {
        "a_gt_plus_best_ranked_wrong": {"kb_types": len(need_a), "reference_images": sum(kb_refs[t] for t in need_a),
                                        "max_evaluable_queries": res["queries_gt_in_top10"]},
        "b_full_top10": {"kb_types": len(need_b), "reference_images": sum(kb_refs[t] for t in need_b),
                         "max_evaluable_queries": res["queries_gt_in_top10"]},
        "note": "queries whose GT is outside the frozen Top-10 can never contribute a GT-vs-other pair",
        "image_ids_a": sorted(i for t in need_a for i in by_type_ids[t]), "image_ids_b": sorted(i for t in need_b for i in by_type_ids[t])}
    # descriptive, added after the Stage-0 counts: the smallest additions (greedy by number of new KB types) that reach the
    # pre-registered minimum; one reference per type is enough for the pair rules (most pilot types have exactly one)
    blocked = []
    for i, u in Uv.items():
        if not u["gt_in_top10"] or u["pairs"]:
            continue
        g = u["gt"]
        grank = next(t for t in u["head"] if E.ev.get(t, t) == g)
        need = set() if u["gt_rep"] else {grank}
        if not any(E.ev.get(t, t) != g and E.n_refs[t] > 0 for t in u["head"]):
            need |= {next(t for t in u["head"] if E.ev.get(t, t) != g)}
        blocked.append((i, need))
    have = res["C"]["unique_images"]
    chosen: set[str] = set()
    steps = []
    for i, need in sorted(blocked, key=lambda x: (len(x[1]), sum(kb_refs[t] for t in x[1]), x[0])):
        if have >= mins["primary_min_images"]:
            break
        chosen |= need
        have += 1
        steps.append(i)
    res["needed_references"]["c_smallest_to_reach_min"] = {
        "added_after_stage0_counts": True, "queries_unblocked": len(steps), "evaluable_images_after": have, "kb_types": len(chosen),
        "reference_images_all_of_type": sum(kb_refs[t] for t in chosen), "reference_images_one_per_type": len(chosen),
        "image_ids_one_per_type": sorted(by_type_ids[t][0] for t in chosen)}
    for key, ts in (("a_gt_plus_best_ranked_wrong", need_a), ("b_full_top10", need_b)):
        res["needed_references"][key]["reference_images_one_per_type"] = len(ts)
    res["min_sample"] = {"primary_min_images": mins["primary_min_images"], "subset_min_images": mins["subset_min_images"],
                         "primary_pass": res["C"]["unique_images"] >= mins["primary_min_images"],
                         "same_family_pass": res["C_same_family"]["unique_images"] >= mins["subset_min_images"],
                         "wrong_top1_pass": res["C_wrong_top1"]["unique_images"] >= mins["subset_min_images"],
                         "reachable_with_these_30_queries": res["queries_gt_in_top10"] >= mins["primary_min_images"]}
    res["stage0_decision"] = "PASS" if res["min_sample"]["primary_pass"] else "INCONCLUSIVE"
    res["per_query"] = {i: {k: u[k] for k in ("gt_in_top10", "gt_has_pilot_ref")} | {"gt_rep_rank": u["head"].index(u["gt_rep"]) + 1 if u["gt_rep"] else None,
                            "pairs_U": len(u["pairs"]), "pairs_C": sum(e["common"] for e in u["pairs"])} for i, u in Uv.items()}
    write_json(resolve_path("reports/phase10b5_stage0.json"), res)
    print(res["stage0_decision"], {k: res[k] for k in ("queries_gt_has_pilot_reference", "queries_gt_in_top10",
                                                     "queries_gt_in_top10_and_gt_rep_has_pilot_reference", "U", "C", "C_same_family", "C_wrong_top1")},
          res["needed_references"]["a_gt_plus_best_ranked_wrong"], res["needed_references"]["b_full_top10"]["kb_types"])
    return 0


# ---------------------------------------------------------------------------------------------------- full
def full(a) -> int:
    E = Ev(a)
    S = read_json(E.out / "scores.json")
    if S["ground_truth_read"] or S["boxes_sha256"] != sha256_file(E.out / "boxes.json") or S["features_sha256"] != sha256_file(E.out / "features.npz"):
        raise SystemExit("scores.json is not the GT-free output of these boxes / features")
    if not S["kb_v1_hash"]["unchanged"]:
        raise SystemExit("KB v1 changed during encoding")
    st0 = read_json(resolve_path("reports/phase10b5_stage0.json"))
    primary_ok = st0["min_sample"]["primary_pass"]
    sc = {q["id"]: q for q in S["queries"]}
    Uv = E.universe()
    LD = {r["id"]: r for r in read_json(resolve_path("reports/phase10b5_localization_diagnosis.json"))["rows"]}
    units_C, units_own = {}, {}
    for i, u in Uv.items():
        T = sc[i]["types"]
        if sc[i]["head"] != u["head"]:
            raise SystemExit(f"{i}: scored Top-10 differs from the frozen ranking")
        uc, uo = [], []
        for e in u["pairs"]:
            g, o = e["gt"], e["other"]
            base = {**e, "rank_win": 1.0 if e["rank_gt"] < e["rank_other"] else 0.0}
            if e["common"]:
                w = {m: win(T[g]["common"][m], T[o]["common"][m]) for m in ARMS}
                w["F-T02 rank"] = base["rank_win"]
                uc.append({**base, "w": w, "scores": {m: [T[g]["common"][m], T[o]["common"][m]] for m in ARMS}})
            w = {m: win(T[g]["own"][m], T[o]["own"][m]) for m in ARMS}
            w["F-T02 rank"] = base["rank_win"]
            uo.append({**base, "w": w})
        units_C[i], units_own[i] = uc, uo
    nres, seed = int(E.cfg["evaluation"]["n_resamples"]), int(E.cfg["evaluation"]["seed"])
    res = {"created_at": utc_now(), "exploratory": True, "stage0_decision": st0["stage0_decision"], "bootstrap": primary_ok,
           "U_pairs": sum(len(v) for v in units_own.values()), "C_pairs": sum(len(v) for v in units_C.values()),
           "C_units": sum(1 for v in units_C.values() if v)}
    res["common"] = {mn: {m: agg(units_C, m, mp) for m in ARMS + ("F-T02 rank",)} for mn, mp in METRICS.items()}
    res["own"] = {mn: {m: agg(units_own, m, mp) for m in ARMS + ("F-T02 rank",)} for mn, mp in METRICS.items()}
    res["coverage"] = {m: round(sum(x["w"][m] is not None for v in units_own.values() for x in v) / max(1, res["U_pairs"]), 4) for m in ARMS}
    prim = {}
    for c in E.cfg["evaluation"]["primary"]:
        x, y = c.split("-vs-")
        prim[c] = compare(units_C, x, y, nres, seed, primary_ok)
        prim[c]["same_family"] = compare(units_C, x, y, nres, seed, primary_ok and st0["min_sample"]["same_family_pass"], lambda e: e["same_family"])
        prim[c]["wrong_top1"] = compare(units_C, x, y, nres, seed, primary_ok and st0["min_sample"]["wrong_top1_pass"], lambda e: e["top1"])
    if primary_ok:
        hp = holm({k: v["p"] for k, v in prim.items() if v.get("evaluated")})
        for k in prim:
            prim[k]["holm_p"] = hp.get(k)
    res["primary"] = prim
    res["vs_f_t02_rank"] = {m: compare(units_C, m, "F-T02 rank", nres, seed, False) for m in ARMS}
    # localization quality and visibility vs discrimination gain (per unique image, common pairs; descriptive)
    rel = []
    for i, ents in units_C.items():
        if not ents:
            continue
        d = lambda x, y: float(np.mean([e["w"][x] - e["w"][y] for e in ents]))  # noqa: E731
        m = LD[i]["metrics"]["G03-P2"]["working_end"]
        rel.append({"id": i, "we_iou": m["iou"], "we_coverage": m["coverage"], "we_precision": m["precision"], "joint": LD[i]["joint"],
                    "key_structure_visible": LD[i]["key_structure_visible"], "V03-V05": d("V03", "V05"), "V06-V01": d("V06", "V01"),
                    "V07-V01": d("V07", "V01"), "V05-V04": d("V05", "V04"), "V02-V01": d("V02", "V01"), "n_pairs": len(ents)})

    def grp(pred):
        s = [r for r in rel if pred(r)]
        return {"n": len(s), **{k: (round(float(np.mean([r[k] for r in s])), 4) if s else None) for k in ("V03-V05", "V06-V01", "V07-V01", "V05-V04", "V02-V01")}}
    res["localization_vs_gain"] = {
        "spearman": {f"{x}~{y}": {"rho": spearman([r[x] for r in rel if r[x] is not None], [r[y] for r in rel if r[x] is not None]), "n": len(rel)}
                     for x in ("we_iou", "we_coverage", "we_precision") for y in ("V03-V05", "V06-V01")},
        "groups": {"we_iou_ge50": grp(lambda r: r["we_iou"] >= 0.5), "we_iou_lt50": grp(lambda r: r["we_iou"] < 0.5),
                   "joint_present": grp(lambda r: r["joint"] == "present"), "joint_not_applicable": grp(lambda r: r["joint"] == "not_applicable"),
                   "key_visible": grp(lambda r: r["key_structure_visible"] is True), "key_not_visible": grp(lambda r: r["key_structure_visible"] is False)},
        "rows": rel}
    # score scale of the frozen equal-weight combination: spread over the candidate types of each query (common scores)
    spread = defaultdict(list)
    for q in S["queries"]:
        for m in ("V01", "V03", "V05"):
            v = [t["common"][m] for t in q["types"].values() if t["common"][m] is not None and t["n_common_refs"] > 0]
            if len(v) >= 2:
                spread[m].append(float(np.std(v)))
    res["combination_scale"] = {m: {"median_sd_over_candidates": round(float(np.median(v)), 4), "queries": len(v)} for m, v in spread.items()}
    # decision (protocol section 6)
    eff = lambda c: bool(primary_ok and prim[c].get("evaluated") and prim[c]["diff"] > 0 and prim[c]["ci95"][0] > 0)  # noqa: E731
    if not primary_ok:
        dec = {"overall": "INCONCLUSIVE", "reason": "pre-registered minimum sample not met (Stage 0)", "answers": "insufficient evidence"}
    else:
        q1 = eff("V02-vs-V01") or eff("V06-vs-V01")
        v05_beats_v03 = bool(prim["V03-vs-V05"].get("evaluated") and prim["V03-vs-V05"]["diff"] < 0 and prim["V03-vs-V05"]["ci95"][1] < 0)
        bott = ("localization" if v05_beats_v03 or (eff("V07-vs-V01") and not eff("V06-vs-V01"))
                else ("local_representation_or_image_information" if not eff("V07-vs-V01") and not eff("V05-vs-V04") else "none_identified"))
        g = res["localization_vs_gain"]["groups"]
        prompt = eff("V07-vs-V01") and (g["joint_present"]["V06-V01"] or 0) > (g["joint_not_applicable"]["V06-V01"] or 0)
        if not eff("V06-vs-V01") and not eff("V07-vs-V01") and not eff("V02-vs-V01"):
            overall = "no benefit from part localization: do not invest further in part-localization optimization"
        elif eff("V07-vs-V01") and not eff("V06-vs-V01"):
            overall = "human-reviewed regions help, Qwen regions do not: improve automatic semantic grounding first"
        elif eff("V06-vs-V01"):
            overall = "Qwen regions complement global evidence: consider knowledge-guided experiments"
        else:
            overall = "mixed"
        dec = {"overall": overall, "q1_qwen_downstream_value": q1, "q2_bottleneck": bott, "q3_prompt_for_jointless": prompt,
               "q4_knowledge_guided": eff("V06-vs-V01"), "q5_expand_reference_localization": eff("V06-vs-V01") or eff("V07-vs-V01")}
    res["decision"] = dec
    res["pairs_common"] = units_C
    write_json(resolve_path("reports/phase10b5_eval.json"), res)
    print("decision:", dec.get("overall"), "| C units", res["C_units"], "pairs", res["C_pairs"])
    print("common gt_vs_other:", {m: v["win"] for m, v in res["common"]["gt_vs_other"].items()})
    print("primary:", {k: (v.get("diff"), v.get("ci95"), v.get("units"), v.get("corrected"), v.get("corrupted")) for k, v in prim.items()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stage0", "full"])
    ap.add_argument("--benchmark-root", default="benchmark")
    a = ap.parse_args()
    return {"stage0": stage0, "full": full}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
