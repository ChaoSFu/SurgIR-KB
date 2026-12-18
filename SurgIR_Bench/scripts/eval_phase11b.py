#!/usr/bin/env python3
"""Phase 11B evaluation on the Mac (the only step that reads the answer key; results synced back from the server).

  python scripts/eval_phase11b.py --results results/phase11b/main [--review11a2 P03.json P05.json]

Writes reports/phase11b_results_local.json (per item, local only) and ../reports/phase11b_results.{json,md} (aggregates).
Item-level main metric: choice methods correct in BOTH candidate orders (UNKNOWN = wrong); B08 final choice correct.
All results are RETROSPECTIVE MECHANISM-PILOT results (exposed items, few independent instruments).
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(BENCH / "scripts"))

from surgir_bench.common import read_json, read_jsonl, resolve_path, utc_now, write_json  # noqa: E402
from surgir_bench.kave import evaluate as E  # noqa: E402
from surgir_bench.kave import knowledge as K  # noqa: E402
import phase11a2_prepare as PP  # noqa: E402

COND_OF = {"AO1": "E01", "AO2": "E02", "AO3": "E03", "AO4": "E04"}


def human_records(c: dict, exports: list[str]) -> dict:
    """{condition: {item: {"states", "obs"}}}: E01 from the 11A.1 AI-assisted human review, E02-E04 from 11A.2 exports."""
    ov = PP.overlay(c)
    rv = read_json(resolve_path(ov["review"]["file"]))
    out = {"E01": {}}
    for v in rv["visual"]:
        B = v["review"]["B"]
        out["E01"][v["id"]] = {"states": {k: x["value"] for k, x in B["states"].items()}, "obs": B["obs"]}
    cards, ver = PP.load_v12(c)
    for p in exports or []:
        j = read_json(Path(p))
        if j.get("schema") != "phase11a2-multiview-review/v1" or j.get("annotation_source") != "human":
            raise SystemExit(f"{p}: not a 11A.2 human review export")
        if j.get("knowledge_version_hash") != ver["knowledge_version_hash"]:
            raise SystemExit(f"{p}: knowledge version differs")
        for iid, conds in j["items"].items():
            for cond, r in conds.items():
                if r.get("done"):
                    out.setdefault(cond, {})[iid] = {"states": {k: x.get("value") for k, x in (r.get("states") or {}).items()}, "obs": r.get("obs") or {}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--review11a2", nargs="*", default=[], help="11A.2 multi-view review exports (one per pair)")
    ap.add_argument("--out-public", default="../reports/phase11b_results.json")
    ap.add_argument("--out-local", default="reports/phase11b_results_local.json")
    a = ap.parse_args()
    c = PP.cfg()
    d = resolve_path(a.results)
    meta = read_json(d / "run_meta.json")
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    key = {i: v["answer"] for i, v in read_json(resolve_path(c["items"]["key"]))["items"].items()}
    items = [it["id"] for it in man["items"]]
    key = {i: key[i] for i in items}
    pair = {it["id"]: it["pair"] for it in man["items"]}
    baseline = {it["id"]: it["baseline"]["order"][0] for it in man["items"]}
    folder = {r["id"]: r["independent_folder"] for r in read_json(resolve_path(c["outputs"]["input_audit_local"]))["items"]}
    cards, ver = PP.load_v12(c)
    attrs = K.attr_index(list(cards.values()))
    dec_ids = {p: [x["attribute_id"] for x in K.decision_attributes(K.pilot_view(cards[p], cards[p]["candidate_a"]))] for p in c["items"]["pairs"]}
    human = human_records(c, a.review11a2)
    res, corr = {}, {}
    for m, spec in c["methods"].items():
        p = d / f"{m}.jsonl"
        if not p.exists():
            continue
        rows = read_jsonl(p)
        if spec["kind"] in ("choice", "replay"):
            r = E.choice_method(rows, key, baseline)
            corr[m] = {i: v["both_correct"] for i, v in r["_per_item"].items()}
        elif spec["kind"] == "kave":
            r = E.kave_method(rows, key, baseline)
            corr[m] = {i: v["correct"] for i, v in r["_per_item"].items()}
        else:
            r = E.observe_method(rows, key, baseline, attrs, human.get(COND_OF[m]), COND_OF[m])
            corr[m] = {i: v["mapped_correct"] for i, v in r["_per_item"].items()}
        lat = [cl.get("latency_ms") or 0 for row in rows for cl in row.get("calls", [])]
        r["calls"] = {"n": len(lat), "per_item": round(len(lat) / max(1, len(items)), 2), "latency_s_total": round(sum(lat) / 1000, 1)}
        res[m] = r
    corr["F-T02"] = {i: baseline[i] == key[i] for i in items}
    # subsets (frozen definitions) and groupings
    vis_e01 = sorted(i for i in items if E.human_definitive(attrs, human["E01"].get(i, {}), dec_ids[pair[i]]))
    vis_any = sorted(i for i in items if any(E.human_definitive(attrs, human[cn].get(i, {}), dec_ids[pair[i]]) for cn in human))
    subsets = {"all": items, "human_visible_E01": vis_e01, "human_visible_any_condition": vis_any,
               "human_not_visible_any_condition": sorted(set(items) - set(vis_any)), "P03": [i for i in items if pair[i] == "P03"],
               "P05": [i for i in items if pair[i] == "P05"]}
    table = {m: {s: E._rate([corr[m][i] for i in ids if i in corr[m]]) for s, ids in subsets.items()} for m in corr}
    by_folder = {m: {f: E._rate([corr[m][i] for i in items if folder[i] == f and i in corr[m]]) for f in sorted(set(folder.values()))} for m in corr}
    boot = {m: E.cluster_bootstrap({i: corr[m][i] for i in items if i in corr[m]}, folder, c["evaluation"]["bootstrap"]["n"],
                                   c["evaluation"]["bootstrap"]["seed"]) for m in corr}
    comps, prim = {}, {}
    for kind in ("primary_comparisons", "secondary_comparisons"):
        for x, y in c["evaluation"][kind]:
            if x in corr and y in corr:
                comps[f"{x} vs {y}"] = {**E.compare(corr[x], corr[y]), "kind": kind.split("_")[0]}
                if kind == "primary_comparisons":
                    prim[f"{x} vs {y}"] = comps[f"{x} vs {y}"]["p_mcnemar_exact"]
    for k, v in E.holm(prim).items():
        comps[k]["p_holm"] = v
    vis_p = resolve_path("../reports/phase11a2_visibility.json")
    vis = read_json(vis_p) if vis_p.exists() else {}
    frozen = bool(vis) and str(vis.get("created_at", "")) < str(meta.get("created_at", ""))
    if a.review11a2 and not frozen:
        print("WARNING: ../reports/phase11a2_visibility.json is missing or newer than the run - the human-visible subset was not frozen before inference")
    pub = {"schema": "phase11b-results/v1", "created_at": utc_now(), "label": "RETROSPECTIVE MECHANISM PILOT (28 exposed items, 7 independent folders)",
           "visibility_frozen_before_run": frozen, "visibility_review_exports_sha256": vis.get("review_exports_sha256"),
           "run": {k: meta.get(k) for k in ("tag", "fingerprint", "config_sha256", "manifest_sha256", "knowledge_version_hash", "prompt_version",
                                            "parser_version", "acquisition_mode", "mock")},
           "n_items": len(items), "subset_sizes": {k: len(v) for k, v in subsets.items()},
           "methods": {m: {k: v for k, v in r.items() if not k.startswith("_")} for m, r in res.items()},
           "main_metric_by_subset": table, "cluster_bootstrap_ci95_by_folder": boot, "comparisons": comps,
           "per_folder": by_folder, "human_conditions_available": sorted(human)}
    write_json(resolve_path(a.out_public), pub)
    write_json(resolve_path(a.out_local), {"created_at": utc_now(), "contains_answer_key": True, "subsets": subsets,
                                           "per_item": {m: r.get("_per_item") for m, r in res.items()}, "correct": corr})
    md = [f"# Phase 11B results ({pub['label']})", "", f"run `{meta.get('tag')}`, mock = {meta.get('mock')}, KB {ver['knowledge_version_hash'][:12]}", "",
          "| method | all (both orders / final) | human-visible (any) | not visible | P03 | P05 | folder-bootstrap 95% |", "|---|---|---|---|---|---|---|"]
    for m in corr:
        t = table[m]
        f = lambda s: f"{t[s]['k']}/{t[s]['n']}" if t[s]["n"] else "-"  # noqa: E731
        md.append(f"| {m} | {f('all')} | {f('human_visible_any_condition')} | {f('human_not_visible_any_condition')} | {f('P03')} | {f('P05')} | {boot[m]} |")
    md += ["", "| comparison | n | first only | second only | net pp | p exact | p Holm |", "|---|---|---|---|---|---|---|"]
    for k, v in comps.items():
        md.append(f"| {k} ({v['kind']}) | {v['n']} | {v['first_only_correct']} | {v['second_only_correct']} | {v['net_pp']} | {v['p_mcnemar_exact']} | {v.get('p_holm', '')} |")
    if "B08" in res:
        b = res["B08"]
        md += ["", f"B08: evidence decisions {b['evidence_decision_rate']['k']}/{b['n_items']}, fallback {b['fallback_rate']['k']}, "
                   f"crop calls {b['crop_call_rate']['k']}, SideView calls {b['side_call_rate']['k']}, {b['observation_calls_per_item']} observation calls / item, "
                   f"vs F-T02 corrected {b['vs_baseline']['corrected']} broken {b['vs_baseline']['broken']}."]
    resolve_path(a.out_public).with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
