#!/usr/bin/env python3
"""HOSPI external validation, phase 1: UFG-SIC test_v2 query-view ablation of the frozen retrievers (no VLM).

  python scripts/run_view_ablation.py rank         # rankings from the cached per-view features + regression gates
  python scripts/run_view_ablation.py evaluate     # reports/ufgsic_single_view_ablation.{md,json}

rank (never opens the ground truth): the any-view interface (retrieval/views.py) on the frozen per-view query features of
test_v2 (SigLIP2: retrieval/confirm_test_v2/_cache; DINOv2: retrieval/fineg_kb_v1__mean/query_vectors.npz):
  V01-V03 SigLIP2 I2I (R12b) topCam / sideView / dual     V04-V06 SigLIP2 I2T (R13)     V07-V09 R14 (RRF k=60)
  D01-D03 DINOv2 R2 (supplementary)
Regression gates, all must hold before anything is written: dual R12b / R13 / R14 / R2 identical (ranking and stored
score) to the frozen confirmation and B12-B15 rankings; single-view R13 identical to the stored top_text / side_text
channels; KB v1 hash, FineG KB content hash and the frozen B12-B15 ranking files unchanged.
evaluate: Table A (L1 / L2 accuracy, L2 macro-F1, R@1/3/5/10/20, MRR, per family) on the 516 records and the 394 unique
pairs, paired view and retriever comparisons (duplicate-group / class bootstrap, exact McNemar on unique pairs, Holm).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402
from surgir_bench.retrieval.candidates import load_query_vectors  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"
OUT = "retrieval/view_ablation_test_v2"
REPORT = "reports/ufgsic_single_view_ablation"
CONFIRM = "retrieval/confirm_test_v2"
BP1 = "retrieval/bp1_test_v2"
VIEWS = {"top": ["topCam"], "side": ["sideView"], "dual": ["topCam", "sideView"]}
CONDITIONS = {"V01": ("I2I", "top"), "V02": ("I2I", "side"), "V03": ("I2I", "dual"),
              "V04": ("I2T", "top"), "V05": ("I2T", "side"), "V06": ("I2T", "dual"),
              "V07": ("R14", "top"), "V08": ("R14", "side"), "V09": ("R14", "dual"),
              "D01": ("DINOv2", "top"), "D02": ("DINOv2", "side"), "D03": ("DINOv2", "dual")}
NAMES = {"I2I": "SigLIP2 I2I (R12b)", "I2T": "SigLIP2 I2T (R13)", "R14": "R14 fusion", "DINOv2": "DINOv2 (R2, supplementary)"}
VIEW_NAMES = {"top": "TopCam", "side": "SideView", "dual": "Dual"}


def test_split(proto: dict) -> tuple[list[str], dict]:
    tl = proto["data"]["test"]
    path = resolve_path(tl["sample_list"])
    if sha256_file(path) != tl["sha256"]:
        raise SystemExit("test split differs from the frozen one")
    return read_json(path)["sample_ids"], {"path": tl["sample_list"], "sha256": tl["sha256"]}


def same_rows(mine: list[dict], ref: list[dict], key: str = "ranking") -> dict:
    stored = {r["sample_id"]: r for r in ref}
    diff_rank, diff_score = 0, 0.0
    for r in mine:
        s = stored[r["sample_id"]]
        diff_rank += r["ranking"] != (s[key] if key != "ranking" else s["ranking"])
        if key == "ranking" and s.get("scores"):
            diff_score = max(diff_score, max(abs(a - b) for a, b in zip(r["scores"], s["scores"])))
    return {"identical": diff_rank == 0 and diff_score == 0.0, "rankings_differing": diff_rank, "max_score_difference": diff_score,
            "n": len(mine), "covered": len(set(stored) & {r["sample_id"] for r in mine})}


def rank(a, proto: dict) -> int:
    ids, split = test_split(proto)
    kb = resolve_path(a.kb_root)
    A = F.load_assets(kb)
    types, ref_types = A["types"], A["ref_types"]
    qsha = read_json(resolve_path("benchmark/benchmark_manifest.json"))["files"]["questions.jsonl"]["sha256"]
    Q, qinfo = {}, {}
    for view in ("topCam", "sideView"):
        Q[view], qinfo[view] = A["cache"].get(f"siglip2_q_{view}", {**A["enc_key"], "ids": ids, "q": qsha, "view": view})
    qv, idx, dmeta = load_query_vectors(resolve_path("retrieval/fineg_kb_v1__mean/query_vectors.npz"), A["fkb"].manifest, qsha)
    D = {v: np.stack([qv[v][idx[s]] for s in ids]) for v in ("topCam", "sideView")}
    rows = {}
    for cid, (ret, vk) in CONDITIONS.items():
        vs = VIEWS[vk]
        if ret == "I2I":
            sc = views.r12b_scores([Q[v] for v in vs], [views.UFG_VIEW_PROTOCOL[v] for v in vs], A["R"], A["angles"], ref_types, types)
        elif ret == "I2T":
            sc = views.r13_scores([Q[v] for v in vs], A["T0"])
        elif ret == "DINOv2":
            sc = views.r2_scores([D[v] for v in vs], A["G"], ref_types, types)
        else:
            continue
        rows[cid] = diag.rankings(sc, types, ids)
    for cid, i2i, i2t in (("V07", "V01", "V04"), ("V08", "V02", "V05"), ("V09", "V03", "V06")):
        rows[cid] = views.r14_rows(rows[i2i], rows[i2t], types)

    # ---- regression gates
    conf = {n: read_jsonl(resolve_path(CONFIRM) / "rankings" / f"{n}.jsonl") for n in ("R12b", "R13", "B0")}
    bp1man = read_json(resolve_path(BP1) / "manifest.json")
    bp1 = {}
    for b in ("B12", "B13", "B14", "B15"):
        p = resolve_path(BP1) / b / "rankings.jsonl"
        bp1[b] = {"rows": read_jsonl(p), "sha_ok": sha256_file(p) == bp1man["methods"][b]["sha256"]}
    gates = {"V03 = confirm R12b": same_rows(rows["V03"], conf["R12b"]), "V06 = confirm R13": same_rows(rows["V06"], conf["R13"]),
             "V09 = confirm R14 (B0)": same_rows(rows["V09"], conf["B0"]), "V03 = B13": same_rows(rows["V03"], bp1["B13"]["rows"]),
             "V06 = B14": same_rows(rows["V06"], bp1["B14"]["rows"]), "V09 = B15": same_rows(rows["V09"], bp1["B15"]["rows"]),
             "D03 = B12 (R2)": same_rows(rows["D03"], bp1["B12"]["rows"])}
    chan = {r["sample_id"]: r["channels"] for r in conf["R13"]}
    for cid, ch in (("V04", "top_text"), ("V05", "side_text")):
        bad = sum(r["ranking"] != chan[r["sample_id"]][ch] for r in rows[cid])
        gates[f"{cid} = stored R13 {ch} channel"] = {"identical": bad == 0, "rankings_differing": bad, "n": len(ids)}
    for b in bp1:
        gates[f"{b} ranking file unchanged"] = {"identical": bp1[b]["sha_ok"]}
    cman = read_json(resolve_path(CONFIRM) / "manifest.json")
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    kbh = kb_v1_hash(kb / "data")
    gates["KB v1 hash unchanged"] = {"identical": kbh == cman["kb_v1_hash"], "now": kbh, "frozen": cman["kb_v1_hash"]}
    gates["FineG KB content hash"] = {"identical": A["fkb"].manifest["content_hash"] == read_json(resolve_path(BP1) / "manifest.json")["methods"]["B12"]["fineg_kb_content_hash"]}
    failed = [k for k, v in gates.items() if not v["identical"]]
    for k, v in gates.items():
        print(("ok  " if v["identical"] else "FAIL"), k, {x: y for x, y in v.items() if x not in ("identical", "now", "frozen")})
    if failed:
        print("regression gates failed - nothing written:", failed)
        return 1
    out = resolve_path(a.out)
    for cid, rs in rows.items():
        (out / cid).mkdir(parents=True, exist_ok=True)
        write_jsonl(out / cid / "rankings.jsonl", rs)
    write_json(out / "manifest.json", {
        "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "split": split, "ground_truth_read": False,
        "vlm_calls": 0, "conditions": {c: {"retriever": NAMES[r], "views": VIEWS[v],
                                           "protocols": [views.UFG_VIEW_PROTOCOL[x] for x in VIEWS[v]] if r == "I2I" else None,
                                           "sha256": sha256_file(out / c / "rankings.jsonl")} for c, (r, v) in CONDITIONS.items()},
        "query_features": {"siglip2": {v: {k: qinfo[v].get(k) for k in ("cache_hit", "key", "shape")} for v in qinfo}, "dinov2": dmeta},
        "assets": A["identity"], "regression_gates": gates, "rrf_k": views.RRF_K})
    print(f"all {len(gates)} regression gates passed; wrote {rel_to_bench(out)}")
    return 0


def evaluate(a, proto: dict) -> int:
    ids, _ = test_split(proto)
    out = resolve_path(a.out)
    man = read_json(out / "manifest.json")
    if any(not g["identical"] for g in man["regression_gates"].values()):
        raise SystemExit("the rankings were written without passing the regression gates")
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    allgt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    gt = {s: allgt[s] for s in ids}
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    reps = [r["sample_id"] for r in U.representatives(list(gt.values()), T.unit_of)]
    units = {s: T.unit_of(gt[s]) for s in ids}
    B = proto["evaluation"]["bootstrap"]
    l2_labels, l1_labels = sorted({gtl[s]["type"] for s in ids}), sorted({gtl[s]["L1"] for s in ids})
    res, corr = {}, {}
    for cid in CONDITIONS:
        if man["conditions"][cid]["sha256"] != sha256_file(out / cid / "rankings.jsonl"):
            raise SystemExit(f"{cid} rankings changed after the manifest was written")
        rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(out / cid / "rankings.jsonl")}
        pred = {s: U.classifier_prediction(rk[s][0], tax) for s in ids}
        r = {}
        for name, sub in (("all", ids), ("unique_pairs", reps)):
            r[name] = {"L2": U.metrics([gtl[s]["type"] for s in sub], [pred[s]["pred_type"] for s in sub], l2_labels),
                       "L1": U.metrics([gtl[s]["L1"] for s in sub], [pred[s]["pred_L1"] for s in sub], l1_labels),
                       "retrieval": U.retrieval_metrics(rk, gtl, sub, tax)}
            for lv in ("L2", "L1"):
                r[name][lv].pop("per_class")
        c2 = [pred[s]["pred_type"] == gtl[s]["type"] for s in ids]
        corr[cid] = c2
        r["by_family"] = U.group_rate(c2, [gtl[s]["L1"] for s in ids])
        res[cid] = r
    comps = {}
    for ret in ("I2I", "I2T", "R14"):
        c = {v: k for k, (rr, v) in CONDITIONS.items() if rr == ret}
        comps[f"{ret}: dual - top"] = (c["top"], c["dual"])
        comps[f"{ret}: dual - side"] = (c["side"], c["dual"])
    for v in ("top", "side", "dual"):
        c = {rr: k for k, (rr, vv) in CONDITIONS.items() if vv == v}
        comps[f"{VIEW_NAMES[v]}: R14 - I2I"] = (c["I2I"], c["R14"])
        comps[f"{VIEW_NAMES[v]}: R14 - I2T"] = (c["I2T"], c["R14"])
    cl_dup = [units[s] for s in ids]
    cl_cls = [gt[s]["class_id"] for s in ids]
    paired = {k: U.compare(corr[r_], corr[o], cl_dup, cl_cls, cl_dup, B["n_resamples"], B["seed"]) for k, (r_, o) in comps.items()}
    adj = U.holm({k: v["p_mcnemar"] for k, v in paired.items()})
    for k in paired:
        paired[k]["p_holm"] = adj[k]
        r_, o = comps[k]
        paired[k]["reference"], paired[k]["other"] = r_, o
        for m in ("R@5", "R@20", "MRR"):
            paired[k][f"delta_{m}"] = round(res[o]["all"]["retrieval"]["eval_type"][m] - res[r_]["all"]["retrieval"]["eval_type"][m], 6)
    report = {"created_at": utc_now(), "evaluator": U.VERSION, "taxonomy_sha256": tax["sha256"], "n_records": len(ids), "n_unique_pairs": len(reps),
              "rankings_manifest": rel_to_bench(out / "manifest.json"), "regression_gates": {k: v["identical"] for k, v in man["regression_gates"].items()},
              "conditions": {c: {"retriever": NAMES[r], "view": VIEW_NAMES[v]} for c, (r, v) in CONDITIONS.items()}, "results": res, "paired": paired,
              "bootstrap": B, "note": "exploratory (test_v2 is unblinded); the HOSPI single-view rule was fixed before these results"}
    rep = resolve_path(a.report)
    write_json(rep.with_suffix(".json"), report)
    rep.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(f"wrote {rel_to_bench(rep)}.{{md,json}}")
    return 0


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def markdown(r: dict) -> str:
    L = ["# UFG-SIC test_v2 query-view ablation (HOSPI external validation, phase 1)", "",
         f"{r['n_records']} records / {r['n_unique_pairs']} unique image pairs, evaluator {r['evaluator']}. Exploratory: test_v2 is unblinded. "
         "All regression gates passed: " + str(all(r["regression_gates"].values())) + ".", "",
         "## Table A (all records)", "", "| ID | Method | View | L1 Acc | L2 Acc | L2 Macro-F1 | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |", "|---|---|---|" + "---|" * 9]
    for c, m in r["conditions"].items():
        x = r["results"][c]["all"]
        e = x["retrieval"]["eval_type"]
        L.append(f"| {c} | {m['retriever']} | {m['view']} | {pct(x['L1']['accuracy'])} | {pct(x['L2']['accuracy'])} | {pct(x['L2']['macro_f1'])} | "
                 + " | ".join(pct(e[f'R@{k}']) for k in (1, 3, 5, 10, 20)) + f" | {e['MRR']:.3f} |")
    L += ["", "R@k at the evaluation-type level (R@1 = L2 accuracy); KB-type level in the JSON.", "",
          "## Unique image pairs", "", "| ID | L1 Acc | L2 Acc | R@5 | R@20 | MRR |", "|---|---|---|---|---|---|"]
    for c in r["conditions"]:
        x = r["results"][c]["unique_pairs"]
        e = x["retrieval"]["eval_type"]
        L.append(f"| {c} | {pct(x['L1']['accuracy'])} | {pct(x['L2']['accuracy'])} | {pct(e['R@5'])} | {pct(e['R@20'])} | {e['MRR']:.3f} |")
    L += ["", "## Paired comparisons (L2 accuracy; Holm over all 12)", "",
          "| Comparison | Delta L2 | 95% CI dup-group | 95% CI class | unique +/- | McNemar p | Holm p | Delta R@5 | Delta R@20 | Delta MRR |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, p in r["paired"].items():
        L.append(f"| {k} | {100 * p['diff']:+.1f} | [{100 * p['ci_dup'][0]:+.1f}, {100 * p['ci_dup'][1]:+.1f}] | [{100 * p['ci_class'][0]:+.1f}, "
                 f"{100 * p['ci_class'][1]:+.1f}] | +{p['unique_gained']} / -{p['unique_lost']} | {p['p_mcnemar']:.2g} | {p['p_holm']:.2g} | "
                 f"{100 * p['delta_R@5']:+.1f} | {100 * p['delta_R@20']:+.1f} | {p['delta_MRR']:+.3f} |")
    fams = sorted({f for c in r["conditions"] for f in r["results"][c]["by_family"]})
    L += ["", "## L2 accuracy per family (all records)", "", "| ID | " + " | ".join(f"{f} (n={r['results']['V09']['by_family'][f]['n']})" for f in fams) + " |",
          "|---|" + "---|" * len(fams)]
    for c in r["conditions"]:
        L.append(f"| {c} | " + " | ".join(pct(r["results"][c]["by_family"][f]["rate"]) for f in fams) + " |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["rank", "evaluate"])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report", default=REPORT)
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    return rank(a, proto) if a.mode == "rank" else evaluate(a, proto)


if __name__ == "__main__":
    sys.exit(main())
