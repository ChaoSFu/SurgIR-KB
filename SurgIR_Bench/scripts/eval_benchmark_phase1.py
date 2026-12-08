#!/usr/bin/env python3
"""Benchmark phase 1: unified evaluation of B01-B17 (+ B16S / B17S) on test_v2 (evaluation side, Mac; after every run).

  python scripts/eval_benchmark_phase1.py [--allow-missing]

* Scoring (src/surgir_bench/bp1/unified.py, unified_type_v1): every method on the frozen type ids; L1 from the type;
  macro-F1 over the labels with test support. Generative runs additionally keep the historical strict L2 (frozen
  scorer, never changed), the unified - strict difference, the mapping outcomes and the raw independent L1.
* Groups: all 516 records; one record per unique image pair; dev-seen / dev-unseen types; each L1 family; the
  historically hard KB family (protocol evaluation.hard_type_family).
* Supervised models: every seed, mean +- SD over the three seeds; statistics on seed-mean correctness.
* Primary comparisons (frozen in the protocol): SurgIR - X in L2 type accuracy; duplicate-group cluster bootstrap
  (10,000, seed 0) and class-level sensitivity interval; exact McNemar on one record per unique pair; Holm over five.
* Efficiency: parameters, training samples, training / inference time, peak GPU memory, latency, KB / API use.
* Amendment 2 (B16 RAR, B17 G2D; kind retrieval_vlm): runs made with the committed amendment, method configs and prompts
  only; SurgIR - B16 / B17 with their own Holm family; RAR / G2D / SurgIR diagnostics (bp1/rar_g2d_eval.py).
* Amendment 3 (B16S / B17S: RAR / G2D with SigLIP2; exploratory, post hoc): the same checks against amendment 3 and its
  base configs; SurgIR - B16S / B17S and the encoder swaps B16S - B16, B17S - B17 in a separate descriptive Holm family.
Runs must be protocol runs of the frozen protocol (supervised / zero-shot) or the frozen run paths (generative).
Outputs (local, reports/ is not in Git): reports/benchmark_phase1_results.{md,json,csv}, reports/benchmark_phase1_cases.html,
reports/benchmark_phase1_figures/ (confusion matrices, training curves).
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import rar_g2d_eval as RG  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.normalization import load_aliases  # noqa: E402
from surgir_bench.evaluation.scoring import class_signature, score_sample  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"
AMENDMENTS = ["configs/benchmark_phase1/amendment_1_retrieval.yaml", "configs/benchmark_phase1/amendment_2_rar_g2d.yaml",
              "configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml"]


def load_protocol(path: Path, amendments: list[str]) -> tuple[dict, str, list[dict]]:
    """The frozen protocol plus its amendments (methods and evaluation entries added; protocol.yaml itself unchanged)."""
    proto = load_yaml(path)
    applied = []
    for am in amendments:
        ap_ = resolve_path(am)
        d = load_yaml(ap_)
        proto["methods"].update(d.get("methods") or {})
        for k, v in (d.get("evaluation") or {}).items():
            proto["evaluation"][k] = v
        if d.get("retrieval"):
            proto["retrieval"] = d["retrieval"]
        if d.get("rar_g2d"):
            proto["rar_g2d"] = {**d["rar_g2d"], "_amendment": {"path": am, "sha256": sha256_file(ap_)}}
        if d.get("encoder_ablation"):
            proto["encoder_ablation"] = {**d["encoder_ablation"], "_amendment": {"path": am, "sha256": sha256_file(ap_)}}
        applied.append({"path": am, "version": d["version"], "sha256": sha256_file(ap_)})
    return proto, sha256_file(path), applied


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def completed(root: Path, pattern: str) -> list[Path]:
    return sorted(p.parent for p in Path(root).glob(pattern) if read_json(p).get("status") == "completed")


def check_protocol_run(meta: dict, proto_sha: str, tax_sha: str, where: Path) -> None:
    p = meta.get("protocol") or {}
    if not p.get("is_protocol_run") or p.get("sha256") != proto_sha or meta.get("taxonomy_sha256") != tax_sha:
        raise SystemExit(f"{rel_to_bench(where)} is not a protocol run of the frozen protocol / taxonomy")


def check_amendment_2_run(meta: dict, proto: dict, proto_sha: str, tax_sha: str, where: Path) -> None:
    """A B16 / B17 run counts only if it used the committed protocol, taxonomy, amendment 2, method config and prompt;
    a B16S / B17S run the same with amendment 3, its method config and the B16 / B17 base config it builds on."""
    check_protocol_run(meta, proto_sha, tax_sha, where)
    ff = meta.get("frozen_files") or {}
    block = next((b for b in (proto.get("rar_g2d"), proto.get("encoder_ablation")) if b and meta.get("method") in b["method_configs"]), None)
    if block is None:
        raise SystemExit(f"{rel_to_bench(where)}: method {meta.get('method')} belongs to no applied amendment")
    want = {"amendment": block["_amendment"]["path"], "method_config": block["method_configs"][meta.get("method")]}
    keys = ["amendment", "method_config", "prompt"] + (["base_config"] if block is proto.get("encoder_ablation") else [])
    for k in keys:
        f = ff.get(k) or {}
        if not f.get("path") or (k in want and f["path"] != want[k]) or f.get("sha256") != sha256_file(resolve_path(f["path"])):
            raise SystemExit(f"{rel_to_bench(where)} was not made with the committed {k} ({f.get('path')})")


def collect(proto: dict, proto_sha: str, tax: dict, al, gt: dict, test: list[str], allow_missing: bool, bp1_root: Path,
            retrieval_root: Path | None = None) -> dict:
    classes = class_signature(list(gt.values()))
    out = {}
    for mid, m in proto["methods"].items():
        e = {"id": mid, "name": m["name"], "kind": m["kind"], "external_kb": m.get("external_kb"), "training": m.get("training"), "arms": {}}
        if m["kind"] == "supervised":
            seeds = {}
            for d in completed(bp1_root, f"{m['experiment_id']}/final/*/metadata.json"):
                meta = read_json(d / "metadata.json")
                check_protocol_run(meta, proto_sha, tax["sha256"], d)
                seeds[meta["seed"]] = (d, meta)                     # the latest completed run of each seed
            want = set(proto["supervised"]["seeds"])
            if set(seeds) != want:
                if not allow_missing:
                    raise SystemExit(f"{mid}: final runs for seeds {sorted(seeds)}, protocol needs {sorted(want)}")
            for seed, (d, meta) in sorted(seeds.items()):
                rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["split"] == "test"}
                e["arms"][f"seed{seed}"] = {"run": rel_to_bench(d), "meta": meta,
                                            "pred": {s: U.classifier_prediction(rows.get(s, {}).get("pred_type"), tax) for s in test}}
            sel = completed(bp1_root, f"{m['experiment_id']}/select/*/selection.json")
            e["selection"] = read_json(sel[-1] / "selection.json") if sel else None
        elif m["kind"] == "direct_retrieval":
            d = Path(retrieval_root) / mid
            if (d / "rankings.jsonl").exists():
                man = read_json(Path(retrieval_root) / "manifest.json")
                if sha256_file(d / "rankings.jsonl") != man["methods"][mid]["sha256"] or man["test_split_sha256"] != proto["data"]["test"]["sha256"]:
                    raise SystemExit(f"{mid}: rankings differ from their manifest or were made for another split")
                rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings.jsonl")}
                if any(s not in rk for s in test):
                    raise SystemExit(f"{mid}: rankings do not cover the test split")
                e["arms"]["main"] = {"run": rel_to_bench(d), "meta": man["methods"][mid], "rankings": {s: rk[s] for s in test},
                                     "pred": {s: U.classifier_prediction(rk[s][0], tax) for s in test}}
            elif not allow_missing:
                raise SystemExit(f"{mid}: no rankings at {rel_to_bench(d)} (run scripts/bp1_direct_retrieval.py rank)")
        elif m["kind"] == "retrieval_vlm":
            runs = completed(bp1_root, f"{m['experiment_id']}/test/*/metadata.json")
            if runs:
                d = runs[-1]
                meta = read_json(d / "metadata.json")
                check_amendment_2_run(meta, proto, proto_sha, tax["sha256"], d)
                rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
                if any(s not in rows for s in test):
                    raise SystemExit(f"{mid}: {rel_to_bench(d)} covers {sum(s in rows for s in test)} of {len(test)} test records")
                e["arms"]["main"] = {"run": rel_to_bench(d), "meta": meta, "rows": {s: rows[s] for s in test},
                                     "pred": {s: U.classifier_prediction(rows[s].get("pred_type"), tax) for s in test}}
            elif not allow_missing:
                raise SystemExit(f"{mid}: no completed test run (scripts/run_bp1_rar_g2d.py)")
        elif m["kind"] == "zero_shot_classifier":
            runs = completed(bp1_root, f"{m['experiment_id']}/test/*/metadata.json")
            if runs:
                d = runs[-1]
                meta = read_json(d / "metadata.json")
                check_protocol_run(meta, proto_sha, tax["sha256"], d)
                rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
                e["arms"]["main"] = {"run": rel_to_bench(d), "meta": meta, "pred": {s: U.classifier_prediction(rows.get(s, {}).get("pred_type"), tax) for s in test},
                                     "pred_seen": {s: U.classifier_prediction(rows.get(s, {}).get("pred_type_seen"), tax) for s in test}}
            elif not allow_missing:
                raise SystemExit(f"{mid}: no completed test run")
        else:
            for arm, path in m["runs"].items():
                runs = [resolve_path(path)] if "*" not in path else [p.parent for p in resolve_path(".").glob(path + "/experiment_metadata.json")
                                                                      if read_json(p).get("status") == "completed"]
                runs = sorted(r for r in runs if (r / "experiment_metadata.json").exists())
                if not runs:
                    if allow_missing:
                        continue
                    raise SystemExit(f"{mid} {arm}: no completed run at {path}")
                d = runs[-1]
                meta = read_json(d / "experiment_metadata.json")
                rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
                if sum(s in rows for s in test) != len(test):
                    raise SystemExit(f"{mid} {arm}: {rel_to_bench(d)} covers {sum(s in rows for s in test)} of {len(test)} test records")
                strict = {s: score_sample(gt[s], rows.get(s), al, classes) for s in test}
                e["arms"][arm] = {"run": rel_to_bench(d), "meta": meta, "rows": {s: rows[s] for s in test},
                                  "pred": {s: U.generative_prediction(rows.get(s), tax, al) for s in test},
                                  "strict": {s: {"L2": bool(strict[s]["L2"]["correct"]), "L1": bool(strict[s]["L1"]["correct"])} for s in test}}
        out[mid] = e
    return out


def correctness(pred: dict, gtl: dict, ids: list[str], level: str) -> list[bool]:
    key = "pred_type" if level == "L2" else "pred_L1"
    want = "type" if level == "L2" else "L1"
    return [pred[s][key] is not None and pred[s][key] == gtl[s][want] for s in ids]


def evaluate_arm(pred: dict, gtl: dict, gt: dict, test: list[str], reps: list[str], tax: dict, proto: dict) -> dict:
    l2_labels = sorted({gtl[s]["type"] for s in test})
    l1_labels = sorted({gtl[s]["L1"] for s in test})
    res = {}
    for name, ids in (("all", test), ("unique_pairs", reps)):
        res[name] = {"L2": U.metrics([gtl[s]["type"] for s in ids], [pred[s]["pred_type"] for s in ids], l2_labels),
                     "L1": U.metrics([gtl[s]["L1"] for s in ids], [pred[s]["pred_L1"] for s in ids], l1_labels)}
    seen = {tax["eval_type"][t] for t in tax["dev_seen_types"]}
    sub = {"seen": [s for s in test if gtl[s]["type"] in seen], "unseen": [s for s in test if gtl[s]["type"] not in seen]}
    res["seen_types"] = {k: ({"n": len(ids), "L2_acc": float(np.mean(correctness(pred, gtl, ids, "L2"))),
                              "L1_acc": float(np.mean(correctness(pred, gtl, ids, "L1")))} if ids else {"n": 0}) for k, ids in sub.items()}
    res["by_family"] = U.group_rate(correctness(pred, gtl, test, "L2"), [gtl[s]["L1"] for s in test])
    fam = {t["type_id"]: t["kb_family"] for t in tax["types"]}
    hard = [s for s in test if fam.get(gtl[s]["kb_type"]) == proto["evaluation"]["hard_type_family"]]
    res["hard_family"] = {"family": proto["evaluation"]["hard_type_family"], "n": len(hard),
                          "L2_acc": float(np.mean(correctness(pred, gtl, hard, "L2"))) if hard else None}
    res["map_status"] = dict(Counter(pred[s]["map_status"] for s in test))
    res["confusion_L2"] = U.confusion([gtl[s]["type"] for s in test], [pred[s]["pred_type"] for s in test], l2_labels)
    res["confusion_L1"] = U.confusion([gtl[s]["L1"] for s in test], [pred[s]["pred_L1"] for s in test], l1_labels)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--allow-missing", action="store_true", help="evaluate what exists (missing methods are listed, never filled in)")
    ap.add_argument("--out", default="reports/benchmark_phase1_results")
    ap.add_argument("--bp1-root", default="results/BP1", help="where train_supervised.py / run_discriminative_baseline.py wrote their runs")
    ap.add_argument("--amendments", nargs="*", default=AMENDMENTS)
    ap.add_argument("--retrieval-root", help="direct-retrieval rankings (default: the amendment's rankings_root)")
    a = ap.parse_args()
    proto_path = resolve_path(a.protocol)
    proto, proto_sha, amendments = load_protocol(proto_path, a.amendments)
    retrieval_root = resolve_path(a.retrieval_root or (proto.get("retrieval") or {}).get("rankings_root", "retrieval/bp1_test_v2"))
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    if sha256_file(resolve_path(proto["evaluation"]["aliases"])) != tax["inputs"]["aliases_sha256"]:
        raise SystemExit("the answer aliases differ from the ones the taxonomy was frozen with")
    al = load_aliases(resolve_path(proto["evaluation"]["aliases"]))
    tl = proto["data"]["test"]
    if sha256_file(resolve_path(tl["sample_list"])) != tl["sha256"]:
        raise SystemExit("test split differs from the frozen one")
    test = read_json(resolve_path(tl["sample_list"]))["sample_ids"]
    allgt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    gt = {s: allgt[s] for s in test}
    gtl = {s: U.gt_labels(gt[s], tax) for s in test}
    reps = [r["sample_id"] for r in U.representatives(list(gt.values()), T.unit_of)]
    units = {s: T.unit_of(gt[s]) for s in test}
    B = proto["evaluation"]["bootstrap"]
    methods = collect(proto, proto_sha, tax, al, gt, test, a.allow_missing, resolve_path(a.bp1_root), retrieval_root)

    results = {"created_at": utc_now(), "protocol": {"sha256": proto_sha, "version": proto["version"], "amendments": amendments}, "taxonomy_sha256": tax["sha256"],
               "evaluator": U.VERSION, "n_records": len(test), "n_unique_pairs": len(reps),
               "dev_unseen_test_records": sum(gtl[s]["kb_type"] not in set(tax["dev_seen_types"]) for s in test), "methods": {}}
    corr = {}                                           # method -> per-record L2 type correctness (seed mean for supervised)
    for mid, e in methods.items():
        r = {"name": e["name"], "kind": e["kind"], "external_kb": e["external_kb"], "training": e["training"], "arms": {}}
        for arm, x in e["arms"].items():
            ev = evaluate_arm(x["pred"], gtl, gt, test, reps, tax, proto)
            ev["run"] = x["run"]
            if "strict" in x:
                strict_l2 = float(np.mean([x["strict"][s]["L2"] for s in test]))
                raw_l1 = [x["pred"][s]["raw_L1"] == gtl[s]["L1"] for s in test]
                ev["generative"] = {"strict_L2": strict_l2, "unified_minus_strict_L2": ev["all"]["L2"]["accuracy"] - strict_l2,
                                    "original_L1": float(np.mean([x["strict"][s]["L1"] for s in test])), "raw_independent_L1": float(np.mean(raw_l1)),
                                    "unmapped_with_correct_raw_L1": sum(1 for s, ok in zip(test, raw_l1) if ok and x["pred"][s]["pred_type"] is None),
                                    "strict_correct_but_not_unified": sum(1 for s in test if x["strict"][s]["L2"] and x["pred"][s]["pred_type"] != gtl[s]["type"]),
                                    "unified_correct_but_not_strict": sum(1 for s in test if not x["strict"][s]["L2"] and x["pred"][s]["pred_type"] == gtl[s]["type"])}
            if "rankings" in x:
                ks = (proto.get("retrieval") or {}).get("k", [1, 3, 5, 10, 20])
                seen = [s for s in test if gtl[s]["kb_type"] in set(tax["dev_seen_types"])]
                ev["retrieval"] = {name: U.retrieval_metrics(x["rankings"], gtl, ids, tax, ks) for name, ids in (("all", test), ("unique_pairs", reps), ("seen_types", seen))}
            if "pred_seen" in x:
                ev["common_space"] = evaluate_arm(x["pred_seen"], gtl, gt, test, reps, tax, proto)["all"]
            r["arms"][arm] = ev
        if e["kind"] == "supervised" and r["arms"]:
            for lvl in ("L1", "L2"):
                for k in ("accuracy", "macro_f1"):
                    v = [ev["all"][lvl][k] for ev in r["arms"].values()]
                    r.setdefault("seed_summary", {})[f"{lvl}_{k}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "values": v}
            corr[mid] = [float(np.mean(c)) for c in zip(*[correctness(x["pred"], gtl, test, "L2") for x in e["arms"].values()])]
            r["selection"] = {k: (e["selection"] or {}).get(k) for k in ("chosen_epochs", "mean_val_acc_by_epochs")}
        elif r["arms"]:
            main_arm = "controlled" if e["kind"] == "generative" and "controlled" in e["arms"] else next(iter(e["arms"]))
            if mid == "B08" and main_arm != "controlled":
                r["note"] = "only the provider-default run exists: a descriptive reference, not the controlled comparison"
            else:
                corr[mid] = [float(c) for c in correctness(e["arms"][main_arm]["pred"], gtl, test, "L2")]
            r["main_arm"] = main_arm
        results["methods"][mid] = r

    # ---- statistics
    cl_dup = [units[s] for s in test]
    cl_cls = [gt[s]["class_id"] for s in test]
    prim, pv = {}, {}
    for ref, other in proto["evaluation"]["primary"]:
        key = f"{ref} - {other}"
        if ref in corr and other in corr:
            prim[key] = U.compare(corr[other], corr[ref], cl_dup, cl_cls, [units[s] for s in test], B["n_resamples"], B["seed"])
            pv[key] = prim[key]["p_mcnemar"]
        else:
            prim[key] = {"status": "pending: a method has no run yet"}
    for k, h in U.holm(pv).items():
        prim[k]["p_holm"] = h
    sec = {}
    for mid in ("B01", "B02", "B03", "B04", "B08"):
        if "B11" in corr and mid in corr:
            sec[f"B11 - {mid}"] = U.compare(corr[mid], corr["B11"], cl_dup, cl_cls, [units[s] for s in test], B["n_resamples"], B["seed"])
            if mid in ("B01", "B02", "B03", "B04"):
                sec[f"B11 - {mid}"]["per_seed_diff"] = {arm: results["methods"]["B11"]["arms"][results["methods"]["B11"]["main_arm"]]["all"]["L2"]["accuracy"]
                                                        - ev["all"]["L2"]["accuracy"] for arm, ev in results["methods"][mid]["arms"].items()}
                sec[f"B11 - {mid}"]["note"] = "task-specific training differs: B11 uses no labelled task data, the supervised model 94 dev pairs"
    abl = {}
    for ref, other in proto["evaluation"].get("ablation", []):
        key = f"{ref} - {other}"
        if ref not in corr or other not in corr:
            abl[key] = {"status": "pending: a method has no run yet"}
            continue
        abl[key] = {"L2": U.compare(corr[other], corr[ref], cl_dup, cl_cls, [units[s] for s in test], B["n_resamples"], B["seed"])}
        l1 = {m: [float(c) for c in correctness(methods[m]["arms"][results["methods"][m]["main_arm"]]["pred"], gtl, test, "L1")] for m in (ref, other)}
        abl[key]["L1"] = U.compare(l1[other], l1[ref], cl_dup, cl_cls, [units[s] for s in test], B["n_resamples"], B["seed"])
        if methods[other]["kind"] == "direct_retrieval":
            abl[key]["by_retrieval_outcome"] = U.retrieval_outcome_split(methods[other]["arms"]["main"]["rankings"], corr[ref], corr[other], gtl, test, tax)
            rows = methods[ref]["arms"][results["methods"][ref]["main_arm"]].get("rows") or {}
            shown = [(rows[s].get("candidates") or {}).get("types") for s in test]
            if all(shown):
                abl[key]["candidates_equal_ranking_top5"] = sum(sh == methods[other]["arms"]["main"]["rankings"][s][: len(sh)] for s, sh in zip(test, shown))
    results["primary"], results["secondary"], results["ablation"] = prim, sec, abl
    prim2, pv2 = {}, {}
    for ref, other in proto["evaluation"].get("primary_amendment_2", []):
        key = f"{ref} - {other}"
        if ref in corr and other in corr:
            prim2[key] = U.compare(corr[other], corr[ref], cl_dup, cl_cls, [units[s] for s in test], B["n_resamples"], B["seed"])
            pv2[key] = prim2[key]["p_mcnemar"]
        else:
            prim2[key] = {"status": "pending: a method has no run yet"}
    for k, h in U.holm(pv2).items():
        prim2[k]["p_holm"] = h
    results["primary_amendment_2"] = prim2
    prim3, pv3 = {}, {}
    for ref, other in proto["evaluation"].get("exploratory_amendment_3", []):
        key = f"{ref} - {other}"
        if ref in corr and other in corr:
            prim3[key] = U.compare(corr[other], corr[ref], cl_dup, cl_cls, [units[s] for s in test], B["n_resamples"], B["seed"])
            pv3[key] = prim3[key]["p_mcnemar"]
        else:
            prim3[key] = {"status": "pending: a method has no run yet"}
    for k, h in U.holm(pv3).items():
        prim3[k]["p_holm"] = h
    results["exploratory_amendment_3"] = prim3
    results["rar_g2d"] = rar_g2d_diagnostics(methods, gtl, test, reps, tax, units)
    results["efficiency"] = efficiency(methods, proto)
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), results)
    write_csv(out.with_suffix(".csv"), results)
    figures(results, methods, tax, out.parent / "benchmark_phase1_figures")
    cases(methods, gtl, gt, test, tax, out.parent / "benchmark_phase1_cases.html")
    text = report(results, tax, proto)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def rar_g2d_diagnostics(methods: dict, gtl: dict, test: list[str], reps: list[str], tax: dict, units: dict) -> dict:
    out = {}
    for mid, fn in (("B16", RG.rar), ("B17", RG.g2d), ("B16S", RG.rar), ("B17S", RG.g2d)):
        x = (methods.get(mid) or {}).get("arms", {}).get("main")
        if x:
            out[mid] = fn(x["rows"], x["pred"], gtl, test, reps, tax, units, x["meta"])
    b11 = (methods.get("B11") or {}).get("arms", {})
    if b11 and out:
        x = b11.get("main") or next(iter(b11.values()))
        out["B11"] = RG.surgir(x["rows"], x["pred"], gtl, test, tax, units)
    return out


def efficiency(methods: dict, proto: dict) -> dict:
    eff = {}
    for mid, e in methods.items():
        x = {"external_kb": e["external_kb"], "task_training": e["training"] not in (None, "none"), "api": bool(proto["methods"][mid].get("api"))}
        arms = e["arms"]
        if e["kind"] == "supervised" and arms:
            metas = [v["meta"] for v in arms.values()]
            x.update(total_params=metas[0].get("total_params"), trainable_params=metas[0].get("trainable_params"), training_samples=metas[0].get("n_train_pairs"),
                     train_seconds_mean=statistics.mean(m["train_seconds"] for m in metas), peak_gpu_memory_mb=max(m.get("peak_gpu_memory_mb") or 0 for m in metas),
                     latency_ms_per_pair=statistics.mean(m["inference"]["latency_ms_per_pair_mean"] for m in metas), gpu=metas[0].get("gpu"),
                     selection_train_seconds=sum(r["train_seconds"] for r in (e.get("selection") or {}).get("runs", [])))
        elif e["kind"] == "direct_retrieval" and arms:
            tp = resolve_path((proto.get("retrieval") or {}).get("timing", "retrieval/bp1_test_v2/timing.json"))
            t = read_json(tp) if tp.exists() else {}
            mt = (t.get("methods") or {}).get(mid, {})
            x.update(total_params=mt.get("n_params", "not measured"), trainable_params=0, training_samples=0,
                     latency_ms_per_pair=mt.get("online_ms_per_pair", "not measured"), encode_ms_per_pair=mt.get("encode_ms_per_pair_mean"),
                     rank_ms_per_pair=mt.get("rank_ms_per_pair_mean"), peak_gpu_memory_mb=mt.get("peak_accelerator_memory_mb", "not measured"),
                     gpu=t.get("gpu"), device=t.get("device"), frozen_agreement=mt.get("ranking_agrees_with_frozen"),
                     offline=t.get("offline"), vlm_calls=0)
        elif e["kind"] == "retrieval_vlm" and arms:
            m = arms["main"]["meta"]
            rows = list(arms["main"]["rows"].values())
            calls = [v for r in rows for v in (r.get("vlm"), (r.get("verifier") or {}).get("vlm")) if v and v.get("vlm_call")]
            lat = [c["latency_ms"] for c in calls if c.get("latency_ms")]
            x.update(total_params=(m.get("model_params"), (m.get("clip") or {}).get("identity", {}).get("n_params")), trainable_params=0, training_samples=0,
                     vlm_calls=sum(r.get("vlm_calls", 0) for r in rows), vlm_latency_ms_per_call=round(float(np.mean(lat)), 1) if lat else None,
                     clip_query_encode_ms_per_pair=((m.get("clip") or {}).get("timing") or {}).get("query_encode_ms_per_pair"),
                     input_tokens=sum(c.get("input_tokens") or 0 for c in calls), output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
                     inference_seconds=(m.get("timing") or {}).get("inference_seconds"), peak_gpu_memory_mb=m.get("peak_gpu_memory_mb"), gpu=m.get("gpu"))
        elif e["kind"] == "zero_shot_classifier" and arms:
            m = arms["main"]["meta"]
            x.update(total_params=(m.get("encoder") or {}).get("n_params"), trainable_params=0, training_samples=0,
                     latency_ms_per_pair=m["timing"]["latency_ms_per_pair"], peak_gpu_memory_mb=m.get("peak_gpu_memory_mb"), gpu=m.get("gpu"))
        elif arms:
            for arm, v in arms.items():
                rows = list(v["rows"].values())
                calls = [r for r in rows if not (r.get("inference_cache") or {}).get("hit")]
                lat = [r["latency_ms"] for r in calls if r.get("latency_ms")]
                x[arm] = {"training_samples": 0, "trainable_params": 0, "latency_ms_per_record": round(float(np.mean(lat)), 1) if lat else None,
                          "calls": len(calls), "input_tokens": sum(r.get("input_tokens") or 0 for r in calls),
                          "output_tokens": sum(r.get("output_tokens") or 0 for r in calls), "cost_usd_recorded": round(sum(r.get("cost_usd") or 0 for r in calls), 3),
                          "gpu": v["meta"].get("gpu"), "peak_gpu_memory_mb": "not recorded", "total_params": "not recorded"}
            if mid == "B11":
                man = resolve_path("retrieval/confirm_test_v2/manifest.json")
                x["retrieval"] = {"test_retrieval_seconds_total": read_json(man).get("elapsed_s") if man.exists() else None,
                                  "note": "frozen R14 retrieval for the 516 test records (one run, Mac); KB building and reference-embedding "
                                          "precomputation were not timed (offline, one-off)"}
        eff[mid] = x
    return eff


def write_csv(path: Path, res: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "name", "arm", "L1_acc", "L2_acc", "L1_macro_f1", "L2_macro_f1", "L2_acc_unique_pairs", "strict_L2"])
        for mid, r in res["methods"].items():
            for arm, ev in r["arms"].items():
                a = ev["all"]
                w.writerow([mid, r["name"], arm, a["L1"]["accuracy"], a["L2"]["accuracy"], a["L1"]["macro_f1"], a["L2"]["macro_f1"],
                            ev["unique_pairs"]["L2"]["accuracy"], (ev.get("generative") or {}).get("strict_L2")])


def figures(res: dict, methods: dict, tax: dict, outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)
    for mid, r in res["methods"].items():
        for arm, ev in r["arms"].items():
            c = ev["confusion_L2"]
            m = np.array(c["matrix"], dtype=float)
            fig, ax = plt.subplots(figsize=(9, 8))
            ax.imshow(m / np.maximum(m.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(c["columns"])), [tax["type_name"].get(x, x)[:22] for x in c["columns"]], rotation=90, fontsize=6)
            ax.set_yticks(range(len(c["labels"])), [tax["type_name"].get(x, x)[:22] for x in c["labels"]], fontsize=6)
            ax.set_title(f"{mid} {r['name']} ({arm}): L2 type confusion (row-normalised)", fontsize=8)
            fig.tight_layout()
            fig.savefig(outdir / f"confusion_{mid}_{arm}.png", dpi=150)
            plt.close(fig)
    for mid, e in methods.items():
        if e["kind"] != "supervised" or not e["arms"]:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for arm, x in e["arms"].items():
            curve = read_json(resolve_path(x["run"]) / "curve.json")
            ax.plot([c["epoch"] for c in curve], [c["train_loss"] for c in curve], label=arm)
        ax.set_xlabel("epoch")
        ax.set_ylabel("training loss")
        ax.set_title(f"{mid} {e['name']}", fontsize=8)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(outdir / f"curve_{mid}.png", dpi=150)
        plt.close(fig)


def cases(methods: dict, gtl: dict, gt: dict, test: list[str], tax: dict, path: Path) -> None:
    cols = [(mid, arm) for mid, e in methods.items() for arm in e["arms"]]
    L = ["<!doctype html><meta charset='utf-8'><title>Benchmark phase 1 cases (local)</title>",
         "<style>body{font:12px sans-serif}td,th{border:1px solid #ccc;padding:2px 4px}.ok{background:#dfd}.no{background:#fdd}</style>",
         "<p>Local page (labels only, no images). Green: L2 type correct.</p><table><tr><th>sample</th><th>GT type</th><th>L1</th>"]
    L += [f"<th>{mid} {arm}</th>" for mid, arm in cols] + ["</tr>"]
    for s in test:
        cells = []
        for mid, arm in cols:
            p = methods[mid]["arms"][arm]["pred"][s]
            name = tax["type_name"].get(p["pred_type"], p["map_status"])
            cells.append(f"<td class='{'ok' if p['pred_type'] == gtl[s]['type'] else 'no'}'>{html.escape(name)}</td>")
        L.append(f"<tr><td>{s}</td><td>{html.escape(tax['type_name'][gtl[s]['type']])}</td><td>{gtl[s]['L1']}</td>{''.join(cells)}</tr>")
    path.write_text("\n".join(L + ["</table>"]), encoding="utf-8")


def report(res: dict, tax: dict, proto: dict) -> str:
    L = ["# Benchmark phase 1: results on test_v2 (unified type evaluation)", "",
         f"* protocol {res['protocol']['version']} `{res['protocol']['sha256'][:12]}`, taxonomy `{res['taxonomy_sha256'][:12]}`, evaluator {res['evaluator']}",
         f"* {res['n_records']} records, {res['n_unique_pairs']} unique image pairs", "", "## Main table", "",
         "| id | method | training samples | external KB | L1 acc | L2 acc | L2 macro-F1 | L1 macro-F1 | L2 acc (unique pairs) |", "|---|---|---|---|---|---|---|---|---|"]
    for mid, r in res["methods"].items():
        if not r["arms"]:
            L.append(f"| {mid} | {r['name']} | – | – | not run | | | | |")
            continue
        ts = "dev_v2 (94 pairs)" if r["kind"] == "supervised" else "0"
        kb = "Yes" if r["external_kb"] else "No"
        if r["kind"] == "supervised":
            s = r["seed_summary"]
            u = [ev["unique_pairs"]["L2"]["accuracy"] for ev in r["arms"].values()]
            f = lambda k: f"{100 * s[k]['mean']:.1f} ± {100 * (s[k]['sd'] or 0):.1f}"   # noqa: E731
            L.append(f"| {mid} | {r['name']} | {ts} | {kb} | {f('L1_accuracy')} | {f('L2_accuracy')} | {f('L2_macro_f1')} | {f('L1_macro_f1')} | {100 * np.mean(u):.1f} |")
        else:
            for arm, ev in r["arms"].items():
                a = ev["all"]
                tag = "" if len(r["arms"]) == 1 else f" ({'Provider Default' if arm == 'provider_default' else arm})"
                L.append(f"| {mid} | {r['name']}{tag} | {ts} | {kb} | {pct(a['L1']['accuracy'])} | {pct(a['L2']['accuracy'])} | {pct(a['L2']['macro_f1'])} | "
                         f"{pct(a['L1']['macro_f1'])} | {pct(ev['unique_pairs']['L2']['accuracy'])} |")
    L += ["", "## Generative answers: unified vs historical strict scoring", "",
          "| id | arm | unified L2 | strict L2 | difference | mapped / unknown / unmapped / ambiguous / invalid | raw independent L1 | unmapped with correct raw L1 |",
          "|---|---|---|---|---|---|---|---|"]
    for mid, r in res["methods"].items():
        for arm, ev in r["arms"].items():
            g = ev.get("generative")
            if g:
                ms = ev["map_status"]
                L.append(f"| {mid} | {arm} | {pct(ev['all']['L2']['accuracy'])} | {pct(g['strict_L2'])} | {100 * g['unified_minus_strict_L2']:+.1f} | "
                         f"{'/'.join(str(ms.get(k, 0)) for k in ('mapped', 'unknown', 'unmapped', 'ambiguous', 'invalid'))} | {pct(g['raw_independent_L1'])} | {g['unmapped_with_correct_raw_L1']} |")
    L += ["", "## Primary comparisons (L2 type accuracy, SurgIR - X; Holm over five)", "",
          "| comparison | diff | 95% CI dup groups | 95% CI classes | unique pairs +/- | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    for k, c in res["primary"].items():
        if "diff" not in c:
            L.append(f"| {k} | {c['status']} | | | | | |")
            continue
        L.append(f"| {k} | {100 * c['diff']:+.1f} | [{100 * c['ci_dup'][0]:+.1f}, {100 * c['ci_dup'][1]:+.1f}] | [{100 * c['ci_class'][0]:+.1f}, {100 * c['ci_class'][1]:+.1f}] | "
                 f"+{c['unique_gained']} / -{c['unique_lost']} | {c['p_mcnemar']:.3g} | {c['p_holm']:.3g} |")
    rr = [(mid, r["arms"]["main"]["retrieval"]) for mid, r in res["methods"].items() if r["arms"].get("main", {}).get("retrieval")]
    if rr:
        ks = sorted(int(k[2:]) for k in rr[0][1]["all"]["eval_type"] if k.startswith("R@"))
        L += ["", "## Direct retrieval (B12-B15): retrieval metrics", "",
              "Evaluation-type level (R@1 equals the L2 type accuracy); KB-type level in brackets (the historical definition).", "",
              "| id | set | " + " | ".join(f"R@{k}" for k in ks) + " | MRR |", "|---|---|" + "---|" * (len(ks) + 1)]
        for mid, ret in rr:
            for name in ("all", "unique_pairs", "seen_types"):
                m = ret[name]
                L.append(f"| {mid} | {name} ({m['n']}) | " + " | ".join(f"{pct(m['eval_type'][f'R@{k}'])} [{pct(m['kb_type'][f'R@{k}'])}]" for k in ks) +
                         f" | {m['eval_type']['MRR']:.3f} [{m['kb_type']['MRR']:.3f}] |")
    if res.get("ablation"):
        L += ["", "## Ablation: what the generative VLM adds to the frozen retrieval", "",
              "| comparison | level | diff | 95% CI dup groups | 95% CI classes | unique pairs +/- | McNemar p |", "|---|---|---|---|---|---|---|"]
        for k, c in res["ablation"].items():
            if "L2" not in c:
                L.append(f"| {k} | {c['status']} | | | | | |")
                continue
            for lvl in ("L2", "L1"):
                x = c[lvl]
                L.append(f"| {k} | {lvl} | {100 * x['diff']:+.1f} | [{100 * x['ci_dup'][0]:+.1f}, {100 * x['ci_dup'][1]:+.1f}] | "
                         f"[{100 * x['ci_class'][0]:+.1f}, {100 * x['ci_class'][1]:+.1f}] | +{x['unique_gained']} / -{x['unique_lost']} | {x['p_mcnemar']:.3g} |")
            if c.get("by_retrieval_outcome"):
                L += ["", "| retrieval outcome (frozen ranking) | records | retrieval top 1 correct | with the VLM correct |", "|---|---|---|---|"]
                for name, v in c["by_retrieval_outcome"].items():
                    L.append(f"| {name} | {v['n']} | {pct(v['retrieval_correct'])} | {pct(v['vlm_correct'])} |")
            if "candidates_equal_ranking_top5" in c:
                L.append(f"\n* the VLM's shown candidates equal the ranking's top 5 in {c['candidates_equal_ranking_top5']} records")
    L += ["", "## Secondary (descriptive; different training resources)", "", "| comparison | diff | 95% CI dup groups | per seed |", "|---|---|---|---|"]
    for k, c in res["secondary"].items():
        L.append(f"| {k} | {100 * c['diff']:+.1f} | [{100 * c['ci_dup'][0]:+.1f}, {100 * c['ci_dup'][1]:+.1f}] | "
                 f"{', '.join(f'{100 * v:+.1f}' for v in (c.get('per_seed_diff') or {}).values()) or '–'} |")
    L += ["", "## Per family (L2 type accuracy) and the hard family", ""]
    fams = sorted({f for r in res["methods"].values() for ev in r["arms"].values() for f in ev["by_family"]})
    L += ["| id | arm | " + " | ".join(f"{f} (n)" for f in fams) + f" | {proto['evaluation']['hard_type_family']} |", "|---|---|" + "---|" * (len(fams) + 1)]
    for mid, r in res["methods"].items():
        for arm, ev in r["arms"].items():
            L.append(f"| {mid} | {arm} | " + " | ".join(f"{pct(ev['by_family'][f]['rate'])} ({ev['by_family'][f]['n']})" for f in fams) +
                     f" | {pct(ev['hard_family']['L2_acc'])} ({ev['hard_family']['n']}) |")
    L += ["", "## Seen / unseen types and the common class space", "",
          f"* test records of dev-unseen types: {res['dev_unseen_test_records']} (the seen-type results equal the full-test results when 0)",
          "", "| id | L2 acc, full 94-type vocabulary | L2 acc, dev-seen vocabulary |", "|---|---|---|"]
    for mid, r in res["methods"].items():
        ev = r["arms"].get("main")
        if ev and "common_space" in ev:
            L.append(f"| {mid} | {pct(ev['all']['L2']['accuracy'])} | {pct(ev['common_space']['L2']['accuracy'])} |")
    L += report_amendment_2(res)
    L += report_amendment_3(res)
    L += ["", "## Efficiency", "", "```json", json.dumps(res["efficiency"], indent=1, ensure_ascii=False, default=str), "```"]
    return "\n".join(L) + "\n"


def report_amendment_2(res: dict) -> list[str]:
    """Amendment 2: the RAR / G2D / SurgIR tables (system-level comparison; each method keeps its own decision rule)."""
    ms, dg = res["methods"], res.get("rar_g2d") or {}
    if not any(m in ms and ms[m]["arms"] for m in ("B16", "B17")):
        return ["", "## Amendment 2: RAR (B16) and G2D (B17)", "", "* not run yet"]
    L = ["", "## Amendment 2: RAR (B16) and G2D (B17), system-level comparison with SurgIR", "",
         "| Method | Task Training | External KB | L1 Acc | L2 Acc | L2 Macro-F1 | L2 Acc (unique pairs) |", "|---|---|---|---|---|---|---|"]
    for mid, kb in (("B16", "Yes (KB images)"), ("B17", "No (class names only)"), ("B11", "Yes (KB images and texts)")):
        r = ms.get(mid)
        ev = (r or {}).get("arms", {}).get((r or {}).get("main_arm", "main"))
        if not ev:
            L.append(f"| {(r or {}).get('name', mid)} | 0 | {kb} | not run | | | |")
            continue
        a = ev["all"]
        L.append(f"| {r['name']} ({mid}) | 0 | {kb} | {pct(a['L1']['accuracy'])} | {pct(a['L2']['accuracy'])} | {pct(a['L2']['macro_f1'])} | "
                 f"{pct(ev['unique_pairs']['L2']['accuracy'])} |")
    L += ["", "### Primary comparisons of amendment 2 (L2 type accuracy, SurgIR - X; Holm over these two)", "",
          "| comparison | diff | 95% CI dup groups | 95% CI classes | unique pairs +/- | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    for k, c in (res.get("primary_amendment_2") or {}).items():
        if "diff" not in c:
            L.append(f"| {k} | {c['status']} | | | | | |")
            continue
        L.append(f"| {k} | {100 * c['diff']:+.1f} | [{100 * c['ci_dup'][0]:+.1f}, {100 * c['ci_dup'][1]:+.1f}] | [{100 * c['ci_class'][0]:+.1f}, "
                 f"{100 * c['ci_class'][1]:+.1f}] | +{c['unique_gained']} / -{c['unique_lost']} | {c['p_mcnemar']:.3g} | {c['p_holm']:.3g} |")
    L += ["", "### Method diagnostics", "",
          "Direct top-1: RAR = CLIP-kNN top-1 type, G2D = CLIP zero-shot top-1, SurgIR = R14 top-1. Coverage: GT among the candidates "
          "(RAR 5 types, G2D adaptive K, SurgIR R14 top 5). Correction / corruption: final vs direct top-1 (records).", "",
          "| Method | Direct Top-1 L2 | Candidate Coverage | Final L2 | Correction | Corruption | VLM Calls | Latency (ms / VLM call) |",
          "|---|---|---|---|---|---|---|---|"]
    for mid, name, dk, ck in (("B16", "RAR (Adapted)", "direct_top1_L2", "candidate_coverage"), ("B17", "G2D (Adapted)", "clip_direct_L2", "candidate_recall_at_K"),
                              ("B11", "SurgIR", "direct_top1_L2", "candidate_coverage")):
        x = dg.get(mid)
        if not x:
            L.append(f"| {name} | not run | | | | | | |")
            continue
        lat = x.get("vlm_latency_ms_mean")
        L.append(f"| {name} | {pct(x[dk])} | {pct(x[ck])} | {pct(x['final_L2'])} | {x['corrections']} | {x['corruptions']} | {x['vlm_calls']} | "
                 f"{lat if lat is not None else '–'} |")
    if dg.get("B16"):
        L += rar_details(dg["B16"], "### RAR (B16) details", "CLIP-kNN")
    if dg.get("B17"):
        L += g2d_details(dg["B17"], "### G2D (B17) details", "CLIP")
    return L


def rar_details(x: dict, title: str, enc: str) -> list[str]:
    pa = x["parse"]
    L = ["", title, "", "| set | " + " | ".join(f"R@{k}" for k in (1, 3, 5, 10, 20)) + " | MRR |", "|---|" + "---|" * 6]
    for name in ("all", "unique_pairs", "seen_types"):
        m = x["knn"][name]
        L.append(f"| {enc} {name} ({m['n']}) | " + " | ".join(pct(m["eval_type"][f"R@{k}"]) for k in (1, 3, 5, 10, 20)) +
                 f" | {m['eval_type']['MRR']:.3f} |")
    L += ["", f"* in-candidate accuracy {pct(x['in_candidate_accuracy'])} ({x['n_gt_in_candidates']} records with the GT among the 5); "
              f"corrections / corruptions on unique pairs: {x.get('corrections_unique_pairs')} / {x.get('corruptions_unique_pairs')}",
          f"* parse: {pa['ok']} ok ({pa['complete_permutation']} complete permutations, {pa['with_duplicates']} with duplicates, {pa['incomplete']} "
          f"incomplete, {pa['first_outside_candidates']} first item outside the candidates), {pa['format_error']} format errors "
          f"{pa['format_error_reasons']} (retrieval order kept); non-permutation rate {pct(pa['non_permutation_rate'])}",
          f"* inference errors {x['inference_errors']}; VLM calls {x['vlm_calls']} for {x['records_answered_by_vlm']} records "
          f"({x['cache_hits']} duplicate inputs from the cache); official instance-level top 5 with duplicate types in "
          f"{x['official_instance_top5']['records_with_duplicate_types']} records"]
    return L


def g2d_details(x: dict, title: str, enc: str) -> list[str]:
    r, pj, hc = x["routes"], x["projection"], x["high_confidence_clip_errors"]
    L = ["", title, "",
         f"* {enc} zero-shot (G2D template) L2 {pct(x['clip_direct_L2'])}; adaptive-K recall {pct(x['candidate_recall_at_K'])} "
         f"(Route B {pct(x['candidate_recall_at_K_route_B'])}); K mean {x['K']['mean']}, median {x['K']['median']}, distribution {x['K']['distribution']} "
         f"(official-code top-10 K differs in {x['K']['records_where_official_code_K_differs']} records)",
         f"* routes: A ({enc}, p >= 0.70) {r['A_clip']} ({pct(r['share_A'])}), accuracy {pct(r['accuracy_A'])}; B (verifier) {r['B_verifier']} "
         f"({pct(r['share_B'])}), accuracy {pct(r['accuracy_B'])} ({enc} top-1 on these {pct(r['clip_accuracy_B'])})",
         f"* Route B corrections / corruptions {x['corrections']} / {x['corruptions']}; projection exact {pj['exact']}, fuzzy {pj['fuzzy']} "
         f"{pj['fuzzy_rules']}, trie {pj['trie']}, trie errors {pj['trie_error']}; raw answers not exactly a candidate {pj['raw_not_a_candidate']}; "
         f"inference errors {pj['inference_errors']}",
         f"* VLM calls {x['vlm_calls']} (per record {x['vlm_calls_per_record']}); VLM time {x['vlm_seconds_total']} s",
         f"* high-confidence {enc} errors (Route A wrong): {hc['records']} of {hc['of_route_A']} records ({pct(hc['rate'])}), "
         f"{hc['unique_pairs']} of {hc['route_A_unique_pairs']} unique pairs; theta_high stays 0.70"]
    return L


def report_amendment_3(res: dict) -> list[str]:
    """Amendment 3 (exploratory, post hoc): RAR and G2D with SigLIP2 in place of CLIP, next to their CLIP runs and SurgIR."""
    ms, dg = res["methods"], res.get("rar_g2d") or {}
    head = "## Amendment 3 (exploratory, post hoc): SigLIP2 instead of CLIP in RAR and G2D"
    if not any(m in ms and ms[m]["arms"] for m in ("B16S", "B17S")):
        return ["", head, "", "* not run yet"]
    L = ["", head, "", "Asked after the B16 / B17 results; descriptive. Everything but the discriminative encoder is B16 / B17.", "",
         "| Method | Encoder | L1 Acc | L2 Acc | L2 Macro-F1 | L2 Acc (unique pairs) |", "|---|---|---|---|---|---|"]
    for mid, enc in (("B16", "CLIP ViT-B/16"), ("B16S", "SigLIP2"), ("B17", "CLIP ViT-B/16"), ("B17S", "SigLIP2"), ("B11", "SigLIP2 (R14)")):
        r = ms.get(mid)
        ev = (r or {}).get("arms", {}).get((r or {}).get("main_arm", "main"))
        if not ev:
            L.append(f"| {(r or {}).get('name', mid)} ({mid}) | {enc} | not run | | | |")
            continue
        a = ev["all"]
        L.append(f"| {r['name']} ({mid}) | {enc} | {pct(a['L1']['accuracy'])} | {pct(a['L2']['accuracy'])} | {pct(a['L2']['macro_f1'])} | "
                 f"{pct(ev['unique_pairs']['L2']['accuracy'])} |")
    L += ["", "### Comparisons (L2 type accuracy, first - second; Holm over these four, descriptive)", "",
          "| comparison | diff | 95% CI dup groups | 95% CI classes | unique pairs +/- | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    for k, c in (res.get("exploratory_amendment_3") or {}).items():
        if "diff" not in c:
            L.append(f"| {k} | {c['status']} | | | | | |")
            continue
        L.append(f"| {k} | {100 * c['diff']:+.1f} | [{100 * c['ci_dup'][0]:+.1f}, {100 * c['ci_dup'][1]:+.1f}] | [{100 * c['ci_class'][0]:+.1f}, "
                 f"{100 * c['ci_class'][1]:+.1f}] | +{c['unique_gained']} / -{c['unique_lost']} | {c['p_mcnemar']:.3g} | {c['p_holm']:.3g} |")
    L += ["", "| Method | Direct Top-1 L2 | Candidate Coverage | Final L2 | Correction | Corruption | VLM Calls | Latency (ms / VLM call) |",
          "|---|---|---|---|---|---|---|---|"]
    for mid, dk, ck in (("B16", "direct_top1_L2", "candidate_coverage"), ("B16S", "direct_top1_L2", "candidate_coverage"),
                        ("B17", "clip_direct_L2", "candidate_recall_at_K"), ("B17S", "clip_direct_L2", "candidate_recall_at_K"),
                        ("B11", "direct_top1_L2", "candidate_coverage")):
        x = dg.get(mid)
        if not x:
            L.append(f"| {mid} | not run | | | | | | |")
            continue
        lat = x.get("vlm_latency_ms_mean")
        L.append(f"| {ms[mid]['name']} ({mid}) | {pct(x[dk])} | {pct(x[ck])} | {pct(x['final_L2'])} | {x['corrections']} | {x['corruptions']} | "
                 f"{x['vlm_calls']} | {lat if lat is not None else '–'} |")
    if dg.get("B16S"):
        L += rar_details(dg["B16S"], "### RAR with SigLIP2 (B16S) details", "SigLIP2-kNN")
    if dg.get("B17S"):
        L += g2d_details(dg["B17S"], "### G2D with SigLIP2 (B17S) details", "SigLIP2")
    return L


if __name__ == "__main__":
    sys.exit(main())
