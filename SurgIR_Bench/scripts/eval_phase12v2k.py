#!/usr/bin/env python3
"""Phase 12 (V2K) evaluation on the Mac (the only GT reader). Stage A (28 exposed items) is a historical diagnostic; stage B is
dev_v2. Metrics: L1 / L2 / Macro-F1 / macro recall / MRR / R@k, corrected and broken against M00, same-family accuracy, GT-in-top-10
accuracy, knowledge-covered subset, selective coverage; description faithfulness against the 11A.1 / 11A.2 human reviews,
blank / shuffled controls, within-instrument consistency, parse and UNKNOWN rates.

  python scripts/eval_phase12v2k.py --results results/phase12v2k/main [--review11a2 <P03.json> <P05.json>]
  -> ../reports/phase12v2k_results.{json,md} (aggregates), reports/phase12v2k_results_local.json (per record, local)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave import evaluate as KE  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402
from surgir_bench.v2k import describe as D  # noqa: E402
from surgir_bench.v2k import vocab as V  # noqa: E402

CONFIG = "configs/phase12v2k.yaml"
HUMAN_MAP = {"P03.serration_extent": (("working_end", "serration_extent"), {"full_jaw_length": "full_length", "distal_half_only": "partial"}),
             "P05.tip_teeth": (("working_end", "tip_teeth"), {"teeth_present": "present", "no_teeth": "absent"}),
             "P05.grasping_end_geometry": (("working_end", "fenestration"), {"widened_fenestrated": "present", "narrow_not_fenestrated": "absent"})}
COND_CALL = {"E01": "top", "E02": "crop", "E03": "side", "E04": "V03"}


def kb_view(ranking: list[str], tax: dict) -> list[str]:
    """V2K writes evaluation-type rankings, while the bp1 evaluator reads KB-type rankings: its top-1 goes through
    classifier_prediction, which rejects a merged evaluation id ("merged:...") as invalid. Each merged evaluation type is
    replaced by its first member KB type, which maps back to the same evaluation type, so ranks are unchanged.
    Phase 12.1 fix: before it, a merged evaluation type ranked first was scored wrong (L1 / L2 / Macro-F1; MRR was right)."""
    rep = {m["eval_type"]: m["members"][0] for m in tax["merged_eval_types"]}
    return [rep.get(t, t) for t in ranking]


def metrics(rk: dict, ids: list[str], gtl: dict, gt: dict, tax: dict, ks, fixed: bool = True) -> tuple[dict, dict]:
    """fixed=False reproduces the pre-Phase-12.1 scoring (kept only to report the fix's effect)."""
    if fixed:
        rk = {s: kb_view(r, tax) for s, r in rk.items()}
    ps = EV.per_sample(rk, ids, gtl, tax)
    m = EV.summarize(ps, ids, gtl, gt, bp1tax.unit_of)
    return {k: m[k] for k in ("n", "L1_acc", "L2_acc", "L2_macro_f1", "macro_recall", "MRR", *[f"R@{k}" for k in ks]) if k in m}, ps


def faithfulness(calls: dict, man: dict, m11: dict, human: dict) -> dict:
    id2s = {it["id"]: it["sample_id"] for it in m11["items"]}
    out = defaultdict(Counter)
    for cond, call in COND_CALL.items():
        for iid, rec in (human.get(cond) or {}).items():
            s = id2s.get(iid)
            r = man["records"].get(s) if s else None
            if not r:
                continue
            if call == "V03":
                merged = D.merge("V03", {"top": calls.get(("top", r["top"])), "side": calls.get(("side", "side:" + (r["side"] or "")))})
                model = {k: v for k, v in D.observed(merged).items()}
            else:
                key = ("side:" + r["side"]) if call == "side" else r["top"]
                p = calls.get((call, key))
                if not p:
                    continue
                model = {("working_end", a): v for a, v in (p["parts"].get("working_end") or {}).get("attributes", {}).items() if D.definitive(v)}
            for aid, h in (rec.get("obs") or {}).items():
                if aid not in HUMAN_MAP:
                    continue
                key, vm = HUMAN_MAP[aid]
                hv = vm.get(h.get("value"))
                mv = model.get(key)
                c = out[f"{cond}:{aid}"]
                if hv and mv:
                    c["both_definitive"] += 1
                    c["agree"] += hv == mv
                    c["false_negation"] += hv == "present" and mv == "absent"
                elif hv and not mv:
                    c["model_unknown_human_definitive"] += 1
                elif mv and not hv:
                    c["model_definitive_human_unknown"] += 1
                else:
                    c["both_unknown"] += 1
    return {k: dict(v) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--review11a2", nargs="*", default=[])
    a = ap.parse_args()
    c = load_yaml(resolve_path(CONFIG))
    E = c["evaluation"]
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    mm = read_json(d / "match" / "match_manifest.json")
    tax = bp1tax.load(resolve_path(c["knowledge"]["taxonomy"]))
    dev_gt_p = resolve_path("benchmark/dev_v2_ground_truth.jsonl")
    if sha256_file(dev_gt_p) != read_json(resolve_path("benchmark/dev_v2_ground_truth.manifest.json"))["sha256"]:
        raise SystemExit("dev GT does not match its manifest")
    gt = {r["sample_id"]: r for r in read_jsonl(dev_gt_p)}
    stage_a = sorted(s for s, r in man["records"].items() if "A" in r["stages"])
    full_gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl")) if r["sample_id"] in set(stage_a)}
    gt.update(full_gt)                                    # stage A only (exposed items; historical diagnostic)
    stage_b = sorted(s for s, r in man["records"].items() if "B" in r["stages"])
    gtl = {s: U.gt_labels(gt[s], tax) for s in stage_a + stage_b if s in gt}
    calls = {(r["call"], r["image_key"]): r["parsed"] for r in read_jsonl(d / "descriptions.jsonl") if r["status"] == "success"}
    res = {"schema": "phase12v2k-results/v1", "created_at": utc_now(), "label": "stage A = historical diagnostic on exposed items; stage B = dev_v2 development",
           "match_manifest_sha256": sha256_file(d / "match" / "match_manifest.json"), "runs": {}, "comparisons": {}}
    local = {"per_record": {}}
    for run in mm["runs"]:
        ek, mode = run.split("/")
        od = d / "match" / ek / mode
        traces = {t["sample_id"]: t for t in read_jsonl(od / "traces.jsonl")}
        for stage, ids0 in (("A", stage_a), ("B", stage_b)):
            ids = [s for s in ids0 if s in traces and s in gtl]
            if not ids:
                continue
            per, cor = {}, {}
            for m in sorted([p.stem for p in od.glob("*.jsonl") if p.stem != "traces"], key=lambda x: (x != "M00", x)):
                rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(od / f"{m}.jsonl")}
                met, ps = metrics(rk, ids, gtl, gt, tax, E["ks"])
                cor[m] = {s: ps[s]["correct"] for s in ids}
                same = [ps[s]["correct"] for s in ids if ps[s]["l1_correct"]]
                ingt = [ps[s]["correct"] for s in ids if gtl[s]["type"] in traces[s]["candidates"]]
                cov = [s for s in ids if traces[s]["signal"].get("M04") or traces[s]["signal"].get("M05")]
                met.update(same_family_L2=round(float(np.mean(same)), 6) if same else None, gt_in_top10_L2=round(float(np.mean(ingt)), 6) if ingt else None,
                           knowledge_covered={"n": len(cov), "L2_acc": round(float(np.mean([cor[m][s] for s in cov])), 6) if cov else None},
                           vs_M00=KE.compare(cor["M00"], cor[m]) if m != "M00" and "M00" in cor else None)
                per[m] = met
            per["_signal"] = {m: round(float(np.mean([traces[s]["signal"].get(m, False) for s in ids])), 4) for m in ("M02", "M03", "M04", "M05")}
            per["_selective_applied"] = round(float(np.mean([traces[s]["selective"]["applied"] for s in ids])), 4)
            res["runs"][f"{stage}/{run}"] = per
            if stage == "B":
                local["per_record"][run] = {s: {m: bool(cor[m][s]) for m in cor} for s in ids}
                if ek == c["text_encoders"]["primary"] and mode == "V01":
                    prim = {}
                    for x, y in E["primary_comparisons"]:
                        r = KE.compare(cor[x], cor[y])
                        res["comparisons"][f"{y} vs {x} (primary)"] = r
                        prim[f"{y} vs {x} (primary)"] = r["p_mcnemar_exact"]
                    for k2, v in KE.holm(prim).items():
                        res["comparisons"][k2]["p_holm"] = v
                    for x, y in E["secondary_comparisons"]:
                        res["comparisons"][f"{y} vs {x} (secondary)"] = KE.compare(cor[x], cor[y])
    # ---- description audit
    by_call = defaultdict(Counter)
    for (call, _), p in calls.items():
        b = by_call[call]
        b["calls"] += 1
        b["parse_ok"] += bool(p.get("ok"))
        b["invalid_values"] += len(p.get("invalid") or [])
        for part, blk in (p.get("parts") or {}).items():
            for att, v in blk["attributes"].items():
                b["attributes"] += 1
                b["unknown"] += v == "unknown"
                b["not_applicable"] += v == "not_applicable"
    res["description_audit"] = {k: dict(v) for k, v in by_call.items()}
    # controls: definitive attributes of the blank / shuffled image vs the real TopCam call of the same image
    ctl = defaultdict(list)
    for x in man["controls"]:
        p, real = calls.get((x["kind"], x["of"])), calls.get(("top", x["of"]))
        if p and real:
            n = lambda q: sum(D.definitive(v) for blk in q["parts"].values() for v in blk["attributes"].values())  # noqa: E731
            same = sum(1 for part, blk in p["parts"].items() for att, v in blk["attributes"].items() if D.definitive(v) and v == real["parts"][part]["attributes"].get(att))
            ctl[x["kind"]].append({"definitive": n(p), "definitive_real": n(real), "same_as_real": same})
    res["controls"] = {k: {"n": len(v), "mean_definitive": round(float(np.mean([r["definitive"] for r in v])), 2),
                           "mean_definitive_real": round(float(np.mean([r["definitive_real"] for r in v])), 2),
                           "mean_same_value_as_real": round(float(np.mean([r["same_as_real"] for r in v])), 2)} for k, v in ctl.items()}
    # within-instrument consistency (stage B, TopCam call; folders from the GT, evaluation only)
    agree, tot = Counter(), Counter()
    fold = defaultdict(list)
    for s in stage_b:
        if s in gt and ("top", man["records"][s]["top"]) in calls:
            fold[gt[s]["folder"]].append(man["records"][s]["top"])
    for f, keys in fold.items():
        keys = sorted(set(keys))
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pi, pj = calls[("top", keys[i])], calls[("top", keys[j])]
                for part in V.PARTS:
                    for att in V.SCHEMA[part]:
                        vi, vj = pi["parts"].get(part, {}).get("attributes", {}).get(att), pj["parts"].get(part, {}).get("attributes", {}).get(att)
                        if D.definitive(vi) and D.definitive(vj):
                            tot[f"{part}.{att}"] += 1
                            agree[f"{part}.{att}"] += vi == vj
    res["consistency_same_instrument"] = {k: {"pairs": tot[k], "agree": agree[k]} for k in sorted(tot)}
    # faithfulness against the human reviews (stage A)
    if a.review11a2:
        E11 = __import__("eval_phase11b")
        import phase11a2_prepare as PP
        human = E11.human_records(PP.cfg(), a.review11a2)
        res["faithfulness_stage_A"] = faithfulness(calls, man, read_json(resolve_path(c["stages"]["A"]["manifest"])), human)
    write_json(resolve_path(c["outputs"]["public_results"]), res)
    write_json(resolve_path("reports/phase12v2k_results_local.json"), {**local, "contains_answer_key": True})
    md = ["# Phase 12 (V2K) results", "", res["label"], "", "| run | method | n | L1 | L2 | Macro-F1 | MRR | R@1 | corrected / broken vs M00 |", "|---|---|---|---|---|---|---|---|---|"]
    for run, per in res["runs"].items():
        for m, v in per.items():
            if m.startswith("_"):
                continue
            cb = v.get("vs_M00") or {}
            md.append(f"| {run} | {m} | {v['n']} | {v['L1_acc']:.3f} | {v['L2_acc']:.3f} | {v['L2_macro_f1']:.3f} | {v['MRR']:.3f} | {v.get('R@1', 0):.3f} | "
                      f"{cb.get('second_only_correct', '-')} / {cb.get('first_only_correct', '-')} |")
    resolve_path(c["outputs"]["public_results"]).with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
