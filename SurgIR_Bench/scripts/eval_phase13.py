#!/usr/bin/env python3
"""Phase 13 (CCEM) evaluation on the Mac (the only GT reader). Stage A (28 exposed items) is an exploratory mechanism pilot;
stage B is dev_v2 (development). Recognition metrics (Phase 12.1 fixed evaluator), corrected / broken vs M00 with folder
counts, primary / secondary comparisons, mechanism metrics, faithfulness against the AI-assisted human reviews, controls.

  python scripts/eval_phase13.py --results results/phase13/main [--views V01] [--review11a2 <P03.json> <P05.json>]
  -> ../reports/phase13_results.{json,md} (aggregates), reports/phase13_results_local.json (per record, local)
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
from surgir_bench.ccem import evidence as E  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave import evaluate as KE  # noqa: E402

import eval_phase12v2k as EVV  # noqa: E402

CONFIG = "configs/phase13.yaml"
VIEW_COND = {"V01": "E01", "V02": "E04"}


def r4(x):
    return None if x is None else round(float(x), 4)


def load_gt(man: dict) -> dict:
    p = resolve_path("benchmark/dev_v2_ground_truth.jsonl")
    if sha256_file(p) != read_json(resolve_path("benchmark/dev_v2_ground_truth.manifest.json"))["sha256"]:
        raise SystemExit("dev GT does not match its manifest")
    gt = {r["sample_id"]: r for r in read_jsonl(p)}
    a = {s for s, r in man["records"].items() if "A" in r["stages"]}
    gt.update({r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl")) if r["sample_id"] in a})
    return gt


def comparisons(c: dict, cor: dict) -> dict:
    """Paired comparisons from the config pairs [x, y], labelled "y vs x" (a = y, the method under test; b = x). The counts are
    named after the method they belong to. Before the 2026-12-19 fix the report's "first only" column held the count of the
    second-named method (x) - see reports/phase13_results_prefix_comparison_labels.md."""
    comps = {}
    for kind in ("primary_comparisons", "secondary_comparisons"):
        for x, y in c["evaluation"][kind]:
            if x in cor and y in cor:
                r = KE.compare(cor[x], cor[y])              # first_only_correct = x right and y wrong
                comps[f"{y} vs {x} ({kind.split('_')[0]})"] = {"n": r["n"], "a": y, "b": x, "a_only_correct": r["second_only_correct"],
                                                               "b_only_correct": r["first_only_correct"], "p_mcnemar_exact": r["p_mcnemar_exact"]}
    return comps


def recognition(c, man, d, view, gt, gtl, tax, traces) -> tuple[dict, dict]:
    od = d / "score" / view
    out, local = {}, {}
    for stage in ("A", "B"):
        ids0 = [t["sample_id"] for t in traces if stage in t["stages"] and t["sample_id"] in gtl]
        n_stage = sum(stage in r["stages"] for r in man["records"].values())
        if not ids0:
            continue
        if len(ids0) < n_stage:                     # e.g. dev records that share a stage A image: never reported as a partial stage
            out[stage] = {"incomplete": f"{len(ids0)} of {n_stage} records have calls; not evaluated"}
            continue
        per, cor = {}, {}
        for m in ["M00", "M01"] + [m for m in c["methods"] if m not in ("M00", "M01")]:
            p = od / f"{m}.jsonl"
            if not p.exists():
                continue
            rk = {x["sample_id"]: x["ranking"] for x in read_jsonl(p)}
            ids = [s for s in ids0 if s in rk]
            if not ids or (m == "M01" and len(ids) != len(ids0)):
                continue
            met, ps = EVV.metrics(rk, ids, gtl, gt, tax, c["evaluation"]["ks"])
            cor[m] = {s: ps[s]["correct"] for s in ids}
            v = {k: r4(x) if isinstance(x, float) else x for k, x in met.items()}
            v["correct"] = int(sum(cor[m].values()))
            if m != "M00":
                cmp = KE.compare(cor["M00"], cor[m])
                fixed = [s for s in ids if cor[m][s] and not cor["M00"][s]]
                broke = [s for s in ids if cor["M00"][s] and not cor[m][s]]
                v.update(corrected=len(fixed), broken=len(broke), corrected_folders=len({gt[s]["folder"] for s in fixed}),
                         broken_folders=len({gt[s]["folder"] for s in broke}), p_mcnemar_exact=cmp.get("p_mcnemar_exact"))
                local.setdefault(stage, {})[m] = {"corrected": fixed, "broken": broke}
            per[m] = v
        # subsets: knowledge-covered GT (evaluation only) and records with discriminative evidence in the method's mode
        sub = {}
        cov = [s for s in ids0 if man["cards"].get(gtl[s]["type"], {}).get("n_facts")]
        trs = {t["sample_id"]: t for t in traces}
        for m, spec in c["methods"].items():
            if m not in cor or "mode" not in spec:
                continue
            comp = [s for s in ids0 if (trs[s]["modes"][spec["mode"]].get(spec["scoring"]) or {}).get("discriminative")]
            sub[m] = {"knowledge_covered": {"n": len(cov), "correct": sum(cor[m][s] for s in cov), "M00": sum(cor["M00"][s] for s in cov)},
                      "comparable": {"n": len(comp), "correct": sum(cor[m][s] for s in comp), "M00": sum(cor["M00"][s] for s in comp)}}
        out[stage] = {"methods": per, "subsets": sub, "comparisons": comparisons(c, cor)}
    return out, local


def mechanism(c, man, rows, traces, view) -> dict:
    out = {}
    tr = {t["sample_id"]: t for t in traces}
    real = [x for x in rows if x["view"] == view and not x.get("control")]
    for mode in ("C01", "C02", "C03"):
        rs = [x for x in real if x["mode"] == mode]
        if not rs:
            continue
        new = [x for x in rs if not x["cache_hit"] and x.get("latency_ms")]
        rel, flags, eff, disc, conf, n_attr2 = Counter(), Counter(), [], [], 0, 0
        agree_model = Counter()
        fb = Counter()
        for t in traces:
            mt = t["modes"][mode]
            if not mt["complete"]:
                continue
            for e, d in mt["relations"].items():
                for k, (r, f) in d.items():
                    rel[r] += 1
                    flags[f or "none"] += 1
                eff.append(sum(r in ("match", "different") for r, _ in d.values()))
            disc.append(len({k for e in mt["relations"] for k, (r, _) in mt["relations"][e].items() if r in ("match", "different")}))
            for k, st in mt["consistency"].items():
                if st["n_def"] >= 2:
                    n_attr2 += 1
                    conf += st["status"] == "unreliable"
            for sc in ("S01", "S02"):
                fb[f"{sc}:{mt[sc]['fallback'] or 'switched'}"] += 1
        if mode == "C01":
            for x in rs:
                for cc in x["parsed"].get("comparisons", []):
                    det, _ = E.relation_used("C01", cc, man["cards"][x["candidate"]])
                    agree_model["same" if det == cc["relation_model"] else "differs"] += 1
        out[mode] = {"calls": len(rs), "new_calls": len(new), "cache_hits": sum(x["cache_hit"] for x in rs), "parse_ok": sum(bool(x["parsed"].get("ok")) for x in rs),
                     "truncated": sum(x.get("finish_reason") == "length" for x in rs),
                     "mean_latency_s": r4(np.mean([x["latency_ms"] for x in new]) / 1000) if new else None,
                     "mean_output_tokens": r4(np.mean([x["output_tokens"] for x in new if x.get("output_tokens")])) if any(x.get("output_tokens") for x in new) else None,
                     "relation_used_share": {k: r4(v / max(1, sum(rel.values()))) for k, v in rel.items()},
                     "void_flags": dict(flags), "mean_effective_attributes_per_candidate": r4(np.mean(eff)) if eff else None,
                     "mean_attributes_with_evidence_per_record": r4(np.mean(disc)) if disc else None,
                     "cross_candidate_conflict_rate": r4(conf / n_attr2) if n_attr2 else None, "fallback": dict(fb),
                     **({"model_vs_deterministic_relation": dict(agree_model)} if mode == "C01" else {})}
    # induction: does q follow the current candidate's knowledge? share q in the card's documented values, C03 (and C01) minus C02
    q = defaultdict(dict)
    for x in real:
        for cc in x["parsed"].get("comparisons", []):
            q[(x["top"], x["side"], x["candidate"], f"{cc['part']}.{cc['attribute']}")][x["mode"]] = cc["query_observation"]
    ind = {}
    for mode in ("C01", "C03"):
        hit = {mode: [], "C02": []}
        for (top, side, e, k), vals in q.items():
            exp = man["cards"][e]["expected"].get(k)
            if not exp or mode not in vals or "C02" not in vals:
                continue
            for mm in (mode, "C02"):
                if E.definitive(vals[mm]):
                    hit[mm].append(vals[mm] in exp)
        if hit[mode] and hit["C02"]:
            ind[f"{mode}_minus_C02"] = {"share_q_in_candidate_knowledge": {mode: r4(np.mean(hit[mode])), "C02": r4(np.mean(hit["C02"]))},
                                        "difference": r4(np.mean(hit[mode]) - np.mean(hit["C02"])), "n": [len(hit[mode]), len(hit["C02"])]}
    out["induction"] = ind
    return out


def faithfulness(rows, man, human, view) -> dict:
    cond = VIEW_COND[view]
    m11 = read_json(resolve_path(load_yaml(resolve_path(load_yaml(resolve_path(CONFIG))["base"]["v2k_config"]))["stages"]["A"]["manifest"]))
    id2s = {it["id"]: it["sample_id"] for it in m11["items"]}
    hv = {}
    for iid, rec in (human.get(cond) or {}).items():
        s = id2s.get(iid)
        if s:
            hv[man["records"][s]["top"]] = {EVV.HUMAN_MAP[a][0]: EVV.HUMAN_MAP[a][1].get((h or {}).get("value")) for a, h in (rec.get("obs") or {}).items() if a in EVV.HUMAN_MAP}
    out = defaultdict(Counter)
    for x in rows:
        if x["view"] != view or x.get("control") or x["top"] not in hv:
            continue
        for cc in x["parsed"].get("comparisons", []):
            key = (cc["part"], cc["attribute"])
            if key not in hv[x["top"]]:
                continue
            h, m = hv[x["top"]][key], cc["query_observation"] if E.definitive(cc["query_observation"]) else None
            b = out[f"{x['mode']}:{key[0]}.{key[1]}"]
            if h and m:
                b["both_definitive"] += 1
                b["agree"] += h == m
                b["false_negation"] += h == "present" and m == "absent"
            elif m and not h:
                b["model_definitive_human_unknown"] += 1
            elif h and not m:
                b["model_unknown_human_definitive"] += 1
            else:
                b["both_unknown"] += 1
    return {"condition": cond, "label": "AI-assisted human review (11A.1 / 11A.2), exposed items, diagnostic only", "by_mode_attribute": {k: dict(v) for k, v in sorted(out.items())}}


def controls(rows, man) -> dict:
    real = {(x["mode"], x["top"], x["candidate"]): x["parsed"] for x in rows if x["view"] == "V01" and not x.get("control")}
    out = defaultdict(lambda: defaultdict(list))
    for x in rows:
        ctl = x.get("control")
        if not ctl:
            continue
        kind = ctl["kind"]
        base = real.get((x["mode"], x["top"], x["candidate"]))
        comp = x["parsed"].get("comparisons", [])
        out[kind]["definitive_q"].append(sum(E.definitive(cc["query_observation"]) for cc in comp))
        out[kind]["match_or_different"].append(sum(cc["relation_model"] in ("match", "different") for cc in comp))
        if base:
            bq = {(cc["part"], cc["attribute"]): cc["query_observation"] for cc in base.get("comparisons", [])}
            out[kind]["definitive_q_real"].append(sum(E.definitive(v) for v in bq.values()))
            out[kind]["same_q_as_real"].append(sum(1 for cc in comp if E.definitive(cc["query_observation"]) and cc["query_observation"] == bq.get((cc["part"], cc["attribute"]))))
        if ctl.get("knowledge_of"):
            inj, own = man["cards"][ctl["knowledge_of"]]["expected"], man["cards"][x["candidate"]]["expected"]
            for cc in comp:
                k = f"{cc['part']}.{cc['attribute']}"
                if E.definitive(cc["query_observation"]) and inj.get(k) and own.get(k) and set(inj[k]) != set(own[k]):
                    out[kind]["q_follows_injected_knowledge"].append(cc["query_observation"] in inj[k] and cc["query_observation"] not in own[k])
    return {k: {m: r4(np.mean(v)) if v else None for m, v in d.items()} | {"calls": len(d["definitive_q"])} for k, d in out.items()}


def md(res: dict) -> str:
    L = ["# Phase 13 (CCEM) results", "", res["label"], ""]
    for view, v in res["views"].items():
        for stage, s in v["recognition"].items():
            if "incomplete" in s:
                L += [f"## {view} / stage {stage}: {s['incomplete']}", ""]
                continue
            L += [f"## {view} / stage {stage}", "", "| method | n | L1 | L2 | Macro-F1 | MRR | correct | corrected / broken vs M00 (folders) | p exact |", "|---|---|---|---|---|---|---|---|---|"]
            for m, x in s["methods"].items():
                cb = f"{x.get('corrected', '-')} / {x.get('broken', '-')} ({x.get('corrected_folders', '-')} / {x.get('broken_folders', '-')})" if m != "M00" else "-"
                L.append(f"| {m} | {x['n']} | {x['L1_acc']:.3f} | {x['L2_acc']:.3f} | {x['L2_macro_f1']:.3f} | {x['MRR']:.3f} | {x['correct']} | {cb} | {x.get('p_mcnemar_exact', '-')} |")
            L += ["", "| comparison (a vs b) | n | only a correct | only b correct | p exact |", "|---|---|---|---|---|"]
            L += [f"| {k} | {x['n']} | {x['a_only_correct']} ({x['a']}) | {x['b_only_correct']} ({x['b']}) | {x['p_mcnemar_exact']} |"
                  for k, x in s["comparisons"].items()]
            L += ["", f"Subsets: {s['subsets']}", ""]
        L += [f"Mechanism ({view}): {json.dumps(v['mechanism'])}", ""]
        if v.get("faithfulness"):
            L += [f"Faithfulness ({view}): {json.dumps(v['faithfulness'])}", ""]
    if res.get("controls"):
        L += ["## Controls (stage A, fixed 4 items x 10 candidates; diagnostic only)", "", json.dumps(res["controls"]), ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--views", default="V01")
    ap.add_argument("--review11a2", nargs="*", default=[])
    ap.add_argument("--out-public", default=None)
    ap.add_argument("--out-local", default="reports/phase13_results_local.json", help="per-record results (local only; another path per tag)")
    a = ap.parse_args()
    c = load_yaml(resolve_path(CONFIG))
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    tax = bp1tax.load(resolve_path(c["base"]["taxonomy"]))
    gt = load_gt(man)
    gtl = {s: U.gt_labels(gt[s], tax) for s in man["records"] if s in gt}
    rows = list(read_jsonl(d / "compare.jsonl"))
    human = {}
    if a.review11a2:
        E11 = __import__("eval_phase11b")
        import phase11a2_prepare as PP
        human = E11.human_records(PP.cfg(), a.review11a2)
    res = {"schema": "phase13-results/v1", "created_at": utc_now(), "label": "stage A = exploratory mechanism pilot on 28 exposed items; stage B = dev_v2 development; no test_v2 / HOSPI",
           "score_manifest_sha256": sha256_file(d / "score" / "score_manifest.json"), "views": {}}
    local = {"contains_answer_key": True, "views": {}}
    for view in [v for v in a.views.split(",") if v]:
        traces = list(read_jsonl(d / "score" / view / "traces.jsonl"))
        rec, loc = recognition(c, man, d, view, gt, gtl, tax, traces)
        res["views"][view] = {"recognition": rec, "mechanism": mechanism(c, man, rows, traces, view)}
        if human:
            res["views"][view]["faithfulness"] = faithfulness(rows, man, human, view)
        local["views"][view] = loc
    res["controls"] = controls(rows, man)
    pub = resolve_path(a.out_public or c["outputs"]["public_results"])
    write_json(pub, res)
    pub.with_suffix(".md").write_text(md(res))
    write_json(resolve_path(a.out_local), local)
    print(md(res)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
