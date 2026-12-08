#!/usr/bin/env python3
"""Controlled comparison of retrieval and recognition mechanisms (C0-C4): input audit and unified evaluation (Mac).

  python scripts/eval_controlled_rar_surgir.py audit      # before the C2 / C3 runs: inputs, reconstruction, historical rescoring
  python scripts/eval_controlled_rar_surgir.py evaluate   # after syncing results/BP1/BP1C2 and BP1C3 back

* audit (no model): builds the C2 / C3 inputs of the 516 test records with the inference script's own functions
  (candidates, knowledge lines, prompts and their sha256), checks that every rebuilt SurgIR request reproduces the key
  recorded in TV2A (so C3 = C4 knowledge), that C0 = the R14 top 1 = SurgIR's first candidate, that C1 is the B16 run,
  and rescores the historical C0 / C1 / C4 predictions (evaluation side). Writes reports/benchmark_rar_surgir_controlled_
  input_audit.{jsonl,md} (local: they hold KB names and aliases).
* evaluate: C0 = B15 (amendment 1 rankings), C1 = B16 (amendment-2 run), C2 / C3 = the controlled runs (frozen files,
  checkpoint and decoding checked; prompts checked against the audit), C4 = B11 (TV2A), all on unified_type_v1.
  Tables A-D, candidate utilisation, correction / corruption against R14 top 1 (C1 against its own k-NN top 1), the paired
  analyses, the five pre-specified comparisons (duplicate-group and class bootstrap, unique-pair McNemar, Holm),
  efficiency, and a local cases page with the query images (never committed).
Outputs (local, reports/ is not in Git): reports/benchmark_rar_surgir_controlled.{md,json,csv}, _cases.html.
"""
from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import controlled as C  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import (load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, sha256_text, utc_now,  # noqa: E402
                                 write_json, write_jsonl)
from surgir_bench.evaluation.normalization import load_aliases  # noqa: E402
from surgir_bench.evaluation.scoring import class_signature, score_sample  # noqa: E402

CONTROLLED = "configs/benchmark_phase1/controlled_rar_surgir.yaml"
CONDS = ("C0", "C1", "C2", "C3", "C4")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


# ----------------------------------------------------------------------------------------------- shared context
def context(dataset_root: str) -> dict:
    ev = _script("eval_benchmark_phase1")
    proto, psha, _ = ev.load_protocol(resolve_path(ev.PROTOCOL), ev.AMENDMENTS)
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    al = load_aliases(resolve_path(proto["evaluation"]["aliases"]))
    tl = proto["data"]["test"]
    if sha256_file(resolve_path(tl["sample_list"])) != tl["sha256"]:
        raise SystemExit("test split differs from the frozen one")
    test = read_json(resolve_path(tl["sample_list"]))["sample_ids"]
    ctl = load_yaml(resolve_path(CONTROLLED))
    return {"ev": ev, "proto": proto, "proto_sha": psha, "tax": tax, "al": al, "test": test, "ctl": ctl, "dataset_root": resolve_path(dataset_root),
            "questions": {q["sample_id"]: q for q in read_jsonl(resolve_path("benchmark/questions.jsonl"))}}


def load_c0(x: dict) -> dict:
    """C0 = B15: the top 1 of the frozen R14 ranking (amendment 1 rankings, manifest-checked)."""
    p = resolve_path(x["ctl"]["sources"]["r14_rankings_c0"])
    man = read_json(p.parent.parent / "manifest.json")
    if sha256_file(p) != man["methods"]["B15"]["sha256"] or man["test_split_sha256"] != x["proto"]["data"]["test"]["sha256"]:
        raise SystemExit("the B15 rankings differ from their manifest")
    rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
    return {"run": rel_to_bench(p), "sha256": sha256_file(p), "rankings": rk, "pred_type_raw": {s: rk[s][0] for s in x["test"]}}


def load_c1(x: dict) -> dict:
    """C1 = the latest completed B16 test run (amendment-2 checks), its predictions unchanged."""
    ev = x["ev"]
    runs = ev.completed(resolve_path(x["ctl"]["sources"]["b16_runs"]).parent.parent, "BP1B16/test/*/metadata.json")
    if not runs:
        raise SystemExit("no completed B16 test run")
    d = runs[-1]
    meta = read_json(d / "metadata.json")
    ev.check_amendment_2_run(meta, x["proto"], x["proto_sha"], x["tax"]["sha256"], d)
    rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
    return {"run": rel_to_bench(d), "meta": meta, "rows": rows, "predictions_sha256": sha256_file(d / "predictions.jsonl")}


def load_c4(x: dict) -> dict:
    d = resolve_path(x["ctl"]["sources"]["surgir_run"]["test"])
    rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
    return {"run": rel_to_bench(d), "rows": rows, "fingerprint": read_json(d / "run_fingerprint.json")["fingerprint"],
            "meta": read_json(d / "experiment_metadata.json"), "predictions_sha256": sha256_file(d / "predictions.jsonl")}


def rebuild_inputs(x: dict, condition: str) -> dict:
    """The C2 / C3 inputs of the test records, exactly as the inference script builds them (no model, no ground truth)."""
    run = _script("run_controlled_rar_surgir")
    ctl = x["ctl"]
    src = ctl["sources"]["r14_candidates"]["test"]
    ranks, _ = C.load_frozen_candidates(resolve_path(src["root"]), src["generator"])
    top5 = {s: ranks[s][:5] for s in x["test"]}
    names = {t["type_id"]: t["canonical_name"] for t in x["tax"]["types"]}
    rar_tpl = load_yaml(resolve_path(run.RAR_PROMPT))
    surgir = None
    compact = None
    if condition == "C3":
        compact = load_yaml(resolve_path(load_yaml(resolve_path(ctl["conditions"]["C3"]["config"]))["prompt"]))
        surgir_run = resolve_path(ctl["sources"]["surgir_run"]["test"])
        method, _ = C.surgir_condition_a(surgir_run, ranks, x["dataset_root"], resolve_path(ctl["sources"]["candidate_kb"]), resolve_path(ctl["sources"]["fineg_kb"]))
        keys = {r["sample_id"]: r["inference_cache"]["key"] for r in read_jsonl(surgir_run / "predictions.jsonl")}
        surgir = (method, keys)
    return run.build_inputs(condition, x["test"], x["questions"], top5, names, rar_tpl, compact, surgir)


# ----------------------------------------------------------------------------------------------- audit (before the runs)
def audit(a) -> int:
    x = context(a.dataset_root)
    test, tax = x["test"], x["tax"]
    inp = {c: rebuild_inputs(x, c) for c in ("C2", "C3")}
    c0, c1, c4 = load_c0(x), load_c1(x), load_c4(x)
    rows = []
    for s in test:
        q = x["questions"][s]
        c2, c3 = inp["C2"][s], inp["C3"][s]
        rows.append({"sample_id": s, "pair_key": C.pair_key(q), "query_image_sha256": {im["view"]: im["sha256"] for im in q["images"]},
                     "candidate_source": "R14 B0 top 5 (= SurgIR shown)", "candidate_ids": c2["candidates"], "candidate_names": c2["names"],
                     "aliases": c3["aliases"], "family": c3["families"], "rendered_candidate_sha256": {"C2": sha256_text(str(c2["names"])), "C3": c3["rendered_sha256"]},
                     "prompt_sha256": {"C2": sha256_text(c2["prompt"]), "C3": sha256_text(c3["prompt"])},
                     "surgir_key_matches": c3["surgir_key_matches"],
                     "c0_top1": c0["pred_type_raw"][s], "c4_first_candidate": c4["rows"][s]["candidates"]["types"][0],
                     "c1_candidates": c1["rows"][s]["retrieval"]["candidates"]})
    fp = c4["fingerprint"]
    checks = {"records": len(rows),
              "c2_c3_same_candidates_and_order": all(inp["C2"][s]["candidates"] == inp["C3"][s]["candidates"] for s in test),
              "c3_rebuilt_surgir_requests_match_tv2a_keys": sum(r["surgir_key_matches"] for r in rows),
              "c3_candidates_equal_c4_shown": sum(inp["C3"][s]["candidates"] == c4["rows"][s]["candidates"]["types"] for s in test),
              "c0_top1_equals_c4_first_candidate": sum(r["c0_top1"] == r["c4_first_candidate"] for r in rows),
              "c1_is_b16_run": c1["run"], "c1_prompts_rebuilt": sum(sha256_text(R_prompt(c1["rows"][s], tax)) == c1["rows"][s]["prompt_sha256"] for s in test),
              "query_hashes_from_benchmark": True,
              "model_checkpoint_b16_equals_tv2a": (c1["meta"]["model"]["checkpoint"]["config_sha256"] == fp["model"]["checkpoint"]["config_sha256"]),
              "decoding_b16": c1["meta"]["model"]["effective_generation_config"], "decoding_tv2a": fp["generation"],
              "image_b16": c1["meta"]["run_config"]["image"], "image_tv2a": fp["image"],
              "thinking_b16": c1["meta"]["model"]["thinking"]["effective"], "thinking_tv2a": fp["model"]["enable_thinking"]}
    hist = historical(x, c0, c1, c4)
    out = resolve_path(a.out + "_input_audit")
    write_jsonl(out.with_suffix(".jsonl"), rows)
    L = ["# Controlled comparison C0-C4: input audit (before any C2 / C3 call)", "", f"* created {utc_now()}", "",
         "## Checks", "", "```json", json.dumps(checks, indent=1, default=str), "```", "", "## Historical rescoring (unified_type_v1)", "",
         "| condition | L2 | L1 | expected L2 |", "|---|---|---|---|"]
    for c, (l2, l1, want) in hist.items():
        L.append(f"| {c} | {pct(l2)} | {pct(l1)} | {want} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    ok = (checks["c2_c3_same_candidates_and_order"] and checks["c3_rebuilt_surgir_requests_match_tv2a_keys"] == len(test)
          and checks["c3_candidates_equal_c4_shown"] == len(test) and checks["c0_top1_equals_c4_first_candidate"] == len(test)
          and checks["c1_prompts_rebuilt"] == len(test))
    return 0 if ok else 1


def R_prompt(row: dict, tax: dict) -> str:
    """B16's prompt rebuilt from its recorded candidates (the official RAR rendering)."""
    from surgir_bench.methods.rar import build_prompt
    tpl = load_yaml(resolve_path("prompts/bp1_rar_rank_icl_v1.yaml"))
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    return build_prompt(tpl["template"], [names[t] for t in row["retrieval"]["candidates"]])


def historical(x, c0, c1, c4) -> dict:
    gt, gtl = labels(x)
    out = {}
    for c, pred, want in (("C0", {s: U.classifier_prediction(c0["pred_type_raw"][s], x["tax"]) for s in x["test"]}, "30.8"),
                          ("C1", {s: U.classifier_prediction(c1["rows"][s]["pred_type"], x["tax"]) for s in x["test"]}, "8.3"),
                          ("C4", {s: U.generative_prediction(c4["rows"][s], x["tax"], x["al"]) for s in x["test"]}, "30.8")):
        out[c] = (float(np.mean([pred[s]["pred_type"] == gtl[s]["type"] for s in x["test"]])),
                  float(np.mean([pred[s]["pred_L1"] is not None and pred[s]["pred_L1"] == gtl[s]["L1"] for s in x["test"]])), want)
    return out


def labels(x: dict):
    """Evaluation side only: ground truth of the test records."""
    allgt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    gt = {s: allgt[s] for s in x["test"]}
    return gt, {s: U.gt_labels(gt[s], x["tax"]) for s in x["test"]}


# ----------------------------------------------------------------------------------------------- evaluation pieces
def load_controlled_run(x: dict, condition: str, c1: dict, c4: dict, audit_rows: dict | None) -> dict:
    run = _script("run_controlled_rar_surgir")
    ctl = x["ctl"]
    runs = sorted(p.parent for p in (resolve_path(ctl["run"]["results_root"]) / ctl["conditions"][condition]["run"] / "test").glob("*/metadata.json")
                  if read_json(p).get("status") == "completed")
    if not runs:
        raise SystemExit(f"{condition}: no completed test run")
    d = runs[-1]
    meta = read_json(d / "metadata.json")
    want = run.frozen_files(condition)
    if meta.get("frozen_files") != want or meta.get("taxonomy_sha256") != x["tax"]["sha256"]:
        raise SystemExit(f"{rel_to_bench(d)} was not made with the committed controlled-comparison files")
    if meta["candidates"]["sha256"] != ctl["sources"]["r14_candidates"]["test"]["sha256"]:
        raise SystemExit(f"{rel_to_bench(d)}: other R14 candidates")
    if meta["model_checkpoint"]["config_sha256"] != c4["fingerprint"]["model"]["checkpoint"]["config_sha256"]:
        raise SystemExit(f"{rel_to_bench(d)}: another checkpoint than SurgIR's")
    if condition == "C3" and meta["surgir_reconstruction"]["keys_matching"] != len(x["test"]):
        raise SystemExit(f"{rel_to_bench(d)}: C3 knowledge does not match SurgIR's on every record")
    rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
    if any(s not in rows for s in x["test"]):
        raise SystemExit(f"{condition}: the run does not cover the test split")
    audit = {r["sample_id"]: r for r in read_jsonl(d / "input_audit.jsonl")}
    prompt_match = None
    if audit_rows:
        prompt_match = sum(rows[s]["prompt_sha256"] == audit_rows[s]["prompt_sha256"][condition] for s in x["test"])
    return {"run": rel_to_bench(d), "meta": meta, "rows": rows, "audit": audit, "prompts_equal_mac_audit": prompt_match,
            "decoding_equal_b16": meta["decoding"] == c1["meta"]["model"]["effective_generation_config"]}


def utilisation(shown: dict, pred: dict, gtl: dict, test: list[str], tax: dict) -> dict:
    et = lambda t: tax["eval_type"].get(t, t)  # noqa: E731
    n_in = n_out = c_in = c_out = out_ans = out_ok = 0
    by_rank = {r: [0, 0] for r in range(1, 6)}
    for s in test:
        seq = [et(t) for t in shown[s]]
        g, p = gtl[s]["type"], pred[s]["pred_type"]
        ok = p == g
        if g in seq:
            n_in += 1
            c_in += ok
            r = seq.index(g) + 1
            by_rank[r][0] += 1
            by_rank[r][1] += ok
        else:
            n_out += 1
            c_out += ok
        if p is not None and p not in seq:
            out_ans += 1
            out_ok += ok
    return {"n": len(test), "coverage": n_in / len(test), "n_in": n_in, "n_out": n_out, "acc_in": c_in / n_in if n_in else None,
            "acc_out": c_out / n_out if n_out else None, "correct_in": c_in, "correct_out": c_out,
            "by_gt_rank": {r: {"n": v[0], "correct": v[1], "acc": v[1] / v[0] if v[0] else None} for r, v in by_rank.items()},
            "out_of_candidate_answers": out_ans, "out_of_candidate_correct": out_ok}


def transitions(direct: list[bool], final: list[bool]) -> dict:
    n = len(direct)
    ret = sum(d and f for d, f in zip(direct, final))
    cor = sum(d and not f for d, f in zip(direct, final))
    fix = sum(f and not d for d, f in zip(direct, final))
    unr = sum(not d and not f for d, f in zip(direct, final))
    nd, nw = sum(direct), n - sum(direct)
    out = {"retained": ret, "corrupted": cor, "corrected": fix, "unresolved": unr, "direct_acc": nd / n, "final_acc": sum(final) / n,
           "correction_rate": fix / nw if nw else None, "corruption_rate": cor / nd if nd else None, "net_gain": (fix - cor) / n}
    out["identity_holds"] = abs((out["final_acc"] - out["direct_acc"]) - out["net_gain"]) < 1e-12
    return out


def parse_counts(rows: dict, test: list[str]) -> dict:
    ps = [rows[s].get("parse") or {} for s in test]
    return {"format_errors": sum(p.get("status") == "format_error" for p in ps), "inference_errors": sum(rows[s].get("pred_source") == "inference_error" for s in test),
            "complete_permutations": sum(bool(p.get("complete_permutation")) for p in ps if p.get("status") == "ok"),
            "incomplete_or_duplicate": sum(p.get("status") == "ok" and not p.get("complete_permutation") for p in ps),
            "format_error_reasons": dict(Counter((p.get("reason") or "").split(":")[0] for p in ps if p.get("status") == "format_error"))}


def efficiency_rows(rows: dict, test: list[str], key=lambda r: r.get("vlm")) -> dict:
    calls = [key(rows[s]) for s in test if key(rows[s]) and key(rows[s]).get("vlm_call")]
    lat = [c["latency_ms"] for c in calls if c.get("latency_ms")]
    return {"vlm_calls": len(calls), "input_tokens": sum(c.get("input_tokens") or 0 for c in calls), "output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
            "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None, "latency_ms_median": round(float(statistics.median(lat)), 1) if lat else None,
            "vlm_seconds_total": round(sum(lat) / 1000, 1)}


def evaluate(a) -> int:
    x = context(a.dataset_root)
    ev, tax, test, ctl = x["ev"], x["tax"], x["test"], x["ctl"]
    gt, gtl = labels(x)
    reps = [r["sample_id"] for r in U.representatives(list(gt.values()), T.unit_of)]
    units = {s: T.unit_of(gt[s]) for s in test}
    cl_dup, cl_cls, ulist = [units[s] for s in test], [gt[s]["class_id"] for s in test], [units[s] for s in test]
    ap_ = resolve_path(a.out + "_input_audit.jsonl")
    audit_rows = {r["sample_id"]: r for r in read_jsonl(ap_)} if ap_.exists() else None
    c0, c1, c4 = load_c0(x), load_c1(x), load_c4(x)
    c2, c3 = load_controlled_run(x, "C2", c1, c4, audit_rows), load_controlled_run(x, "C3", c1, c4, audit_rows)
    et = lambda t: tax["eval_type"].get(t, t)  # noqa: E731
    pred = {"C0": {s: U.classifier_prediction(c0["pred_type_raw"][s], tax) for s in test},
            "C1": {s: U.classifier_prediction(c1["rows"][s]["pred_type"], tax) for s in test},
            "C2": {s: U.classifier_prediction(c2["rows"][s]["pred_type"], tax) for s in test},
            "C3": {s: U.classifier_prediction(c3["rows"][s]["pred_type"], tax) for s in test},
            "C4": {s: U.generative_prediction(c4["rows"][s], tax, x["al"]) for s in test}}
    shown = {"C1": {s: c1["rows"][s]["retrieval"]["candidates"] for s in test}, "C2": {s: c2["rows"][s]["retrieval"]["candidates"] for s in test},
             "C3": {s: c3["rows"][s]["retrieval"]["candidates"] for s in test}, "C4": {s: c4["rows"][s]["candidates"]["types"] for s in test}}
    corr = {c: [pred[c][s]["pred_type"] == gtl[s]["type"] for s in test] for c in CONDS}
    res = {"created_at": utc_now(), "controlled_version": ctl["version"], "controlled_sha256": sha256_file(resolve_path(CONTROLLED)),
           "evaluator": U.VERSION, "taxonomy_sha256": tax["sha256"], "n_records": len(test), "n_unique_pairs": len(reps),
           "runs": {"C0": c0["run"], "C1": c1["run"], "C2": c2["run"], "C3": c3["run"], "C4": c4["run"]}, "conditions": {}}
    classes = class_signature(list(gt.values()))
    for c in CONDS:
        r = ev.evaluate_arm(pred[c], gtl, gt, test, reps, tax, x["proto"])
        r["name"] = ctl["conditions"][c]["name"]
        if c == "C4":
            strict = [bool(score_sample(gt[s], c4["rows"][s], x["al"], classes)["L2"]["correct"]) for s in test]
            r["strict_L2"] = float(np.mean(strict))
        res["conditions"][c] = r
    # ---- consistency
    res["consistency"] = {
        "c2_c3_same_candidates_and_order": sum(shown["C2"][s] == shown["C3"][s] for s in test),
        "c3_candidates_equal_c4_shown": sum(shown["C3"][s] == shown["C4"][s] for s in test),
        "c3_knowledge_equals_surgir_requests": c3["meta"]["surgir_reconstruction"]["keys_matching"],
        "c0_is_r14_top1_and_c4_first_candidate": sum(c0["pred_type_raw"][s] == shown["C4"][s][0] == shown["C2"][s][0] for s in test),
        "c1_run": c1["run"], "c1_predictions_sha256": c1["predictions_sha256"],
        "query_hashes_equal_benchmark": sum(c[ "audit"][s]["query_image_sha256"] == {im["view"]: im["sha256"] for im in x["questions"][s]["images"]}
                                            for c in (c2, c3) for s in test),
        "prompts_equal_mac_audit": {"C2": c2["prompts_equal_mac_audit"], "C3": c3["prompts_equal_mac_audit"]},
        "decoding_equal_b16": {"C2": c2["decoding_equal_b16"], "C3": c3["decoding_equal_b16"]},
        "decoding_b16_vs_tv2a": {"b16": c1["meta"]["model"]["effective_generation_config"], "tv2a": c4["fingerprint"]["generation"]},
        "historical": {c: {"L2": v[0], "L1": v[1], "expected_L2": v[2]} for c, v in historical(x, c0, c1, c4).items()}}
    # ---- Table B: candidate utilisation
    res["utilisation"] = {c: utilisation(shown[c], pred[c], gtl, test, tax) for c in ("C1", "C2", "C3", "C4")}
    for c, rows in (("C1", c1["rows"]), ("C2", c2["rows"]), ("C3", c3["rows"])):
        res["utilisation"][c]["parse"] = parse_counts(rows, test)
    res["utilisation"]["C4"]["map_status"] = res["conditions"]["C4"]["map_status"]
    # ---- Table C: correction / corruption
    knn_top1 = [et(c1["rows"][s]["retrieval"]["top1"]) == gtl[s]["type"] for s in test]
    res["transitions"] = {"C1": {**transitions(knn_top1, corr["C1"]), "reference": "own CLIP-kNN top 1"},
                          **{c: {**transitions(corr["C0"], corr[c]), "reference": "C0 R14 top 1"} for c in ("C2", "C3", "C4")}}
    # ---- Table D: the five pre-specified comparisons
    B = ctl["evaluation"]["bootstrap"]
    prim, pv = {}, {}
    for first, second in ctl["evaluation"]["primary"]:
        k = f"{first} - {second}"
        prim[k] = U.compare([float(v) for v in corr[second]], [float(v) for v in corr[first]], cl_dup, cl_cls, ulist, B["n_resamples"], B["seed"])
        prim[k]["records_first_only_correct"] = sum(f and not s_ for f, s_ in zip(corr[first], corr[second]))
        prim[k]["records_second_only_correct"] = sum(s_ and not f for f, s_ in zip(corr[first], corr[second]))
        pv[k] = prim[k]["p_mcnemar"]
    for k, h in U.holm(pv).items():
        prim[k]["p_holm"] = h
    res["primary"] = prim
    # ---- paired analyses (descriptive)
    cov = {c: [gtl[s]["type"] in {et(t) for t in shown[c][s]} for s in test] for c in ("C1", "C2")}
    groups = {"both": lambda a_, b_: a_ and b_, "only_R14": lambda a_, b_: b_ and not a_, "only_CLIP_kNN": lambda a_, b_: a_ and not b_,
              "neither": lambda a_, b_: not a_ and not b_}
    res["c2_vs_c1"] = {g: {"n": sum(f(a_, b_) for a_, b_ in zip(cov["C1"], cov["C2"])),
                           "C1_acc": _mean([corr["C1"][i] for i, (a_, b_) in enumerate(zip(cov["C1"], cov["C2"])) if f(a_, b_)]),
                           "C2_acc": _mean([corr["C2"][i] for i, (a_, b_) in enumerate(zip(cov["C1"], cov["C2"])) if f(a_, b_)])} for g, f in groups.items()}
    res["c3_vs_c2"] = {"L1_diff": res["conditions"]["C3"]["all"]["L1"]["accuracy"] - res["conditions"]["C2"]["all"]["L1"]["accuracy"],
                       "L2_diff": res["conditions"]["C3"]["all"]["L2"]["accuracy"] - res["conditions"]["C2"]["all"]["L2"]["accuracy"],
                       "C2_wrong_C3_right": sum(b and not a_ for a_, b in zip(corr["C2"], corr["C3"])),
                       "C2_right_C3_wrong": sum(a_ and not b for a_, b in zip(corr["C2"], corr["C3"])),
                       "top_confusions": {c: _confusions(pred[c], gtl, test, tax) for c in ("C2", "C3")}}
    res["c3_vs_c4"] = {"C3_right_C4_wrong": sum(a_ and not b for a_, b in zip(corr["C3"], corr["C4"])),
                       "C4_right_C3_wrong": sum(b and not a_ for a_, b in zip(corr["C3"], corr["C4"])),
                       "unique_pairs": {"C3_only": _units(test, units, corr["C3"], corr["C4"]), "C4_only": _units(test, units, corr["C4"], corr["C3"])},
                       "by_gt_rank": {c: res["utilisation"][c]["by_gt_rank"] for c in ("C3", "C4")},
                       "retained_rate": {c: res["transitions"][c]["retained"] / max(1, sum(corr["C0"])) for c in ("C3", "C4")},
                       "C4_out_of_candidate_correct": res["utilisation"]["C4"]["out_of_candidate_correct"]}
    # ---- efficiency
    timing = read_json(resolve_path("retrieval/bp1_test_v2/timing.json")) if resolve_path("retrieval/bp1_test_v2/timing.json").exists() else {}
    res["efficiency"] = {"C0": {"vlm_calls": 0, "retrieval_ms_per_pair": ((timing.get("methods") or {}).get("B15") or {}).get("online_ms_per_pair"), "device": timing.get("device")},
                         "C1": {**efficiency_rows(c1["rows"], test), "inference_seconds": (c1["meta"].get("timing") or {}).get("inference_seconds")},
                         "C2": {**efficiency_rows(c2["rows"], test), "inference_seconds": c2["meta"]["timing"]["inference_seconds"], "peak_gpu_memory_mb": c2["meta"].get("peak_gpu_memory_mb")},
                         "C3": {**efficiency_rows(c3["rows"], test), "inference_seconds": c3["meta"]["timing"]["inference_seconds"], "peak_gpu_memory_mb": c3["meta"].get("peak_gpu_memory_mb")},
                         "C4": {**efficiency_rows(c4["rows"], test, key=lambda r: {**r, "vlm_call": not (r.get("inference_cache") or {}).get("hit")}),
                                "peak_gpu_memory_mb": "not recorded"}}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), res)
    write_csv(out.with_suffix(".csv"), res)
    cases(x, gtl, test, units, pred, shown, c0, c1, c2, c3, c4, corr, out.parent / (out.name + "_cases.html"))
    text = report(res)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def _units(test, units, a_, b_):
    return len({units[s] for s, x1, x2 in zip(test, a_, b_) if x1 and not x2})


def _confusions(pred, gtl, test, tax, k=5):
    c = Counter((tax["type_name"][gtl[s]["type"]], tax["type_name"].get(pred[s]["pred_type"], "none")) for s in test if pred[s]["pred_type"] != gtl[s]["type"])
    return [[g, p, n] for (g, p), n in c.most_common(k)]


def write_csv(path: Path, res: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["table", "id", "name", "L1_acc", "L2_acc", "L2_macro_f1", "L1_macro_f1", "L2_acc_unique_pairs"])
        for c, r in res["conditions"].items():
            a = r["all"]
            w.writerow(["A", c, r["name"], a["L1"]["accuracy"], a["L2"]["accuracy"], a["L2"]["macro_f1"], a["L1"]["macro_f1"], r["unique_pairs"]["L2"]["accuracy"]])
        w.writerow(["D", "comparison", "diff", "ci_dup_low", "ci_dup_high", "ci_class_low", "ci_class_high", "p_mcnemar", "p_holm"])
        for k, c in res["primary"].items():
            w.writerow(["D", k, c["diff"], *c["ci_dup"], *c["ci_class"], c["p_mcnemar"], c["p_holm"]])


def report(res: dict) -> str:
    cs, ut, tr = res["conditions"], res["utilisation"], res["transitions"]
    src = {"C0": ("R14", "None"), "C1": ("CLIP-kNN", "Name"), "C2": ("R14", "Name"), "C3": ("R14", "Name/Alias/Family"), "C4": ("R14", "Name/Alias/Family")}
    L = ["# Controlled comparison of retrieval and recognition mechanisms (C0-C4), test_v2", "",
         f"* {res['n_records']} records, {res['n_unique_pairs']} unique image pairs; evaluator {res['evaluator']}; supplementary and exploratory (test_v2 unblinded)",
         f"* runs: {json.dumps(res['runs'])}", "", "## Input consistency", "", "```json", json.dumps(res["consistency"], indent=1, default=str), "```", "",
         "## Table A: controlled comparison", "",
         "| ID | Method | Candidate Source | Knowledge | L1 | L2 | L2 Macro-F1 | L1 Macro-F1 | L2 (unique pairs) | hemostatic_forceps L2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in cs.items():
        a = r["all"]
        L.append(f"| {c} | {r['name']} | {src[c][0]} | {src[c][1]} | {pct(a['L1']['accuracy'])} | {pct(a['L2']['accuracy'])} | {pct(a['L2']['macro_f1'])} | "
                 f"{pct(a['L1']['macro_f1'])} | {pct(r['unique_pairs']['L2']['accuracy'])} | {pct(r['hard_family']['L2_acc'])} ({r['hard_family']['n']}) |")
    L.append(f"\n* C4 historical strict L2 (supplementary): {pct(cs['C4']['strict_L2'])}")
    fams = sorted({f for r in cs.values() for f in r["by_family"]})
    L += ["", "Per family (L2):", "", "| ID | " + " | ".join(f"{f} (n)" for f in fams) + " |", "|---|" + "---|" * len(fams)]
    for c, r in cs.items():
        L.append(f"| {c} | " + " | ".join(f"{pct(r['by_family'][f]['rate'])} ({r['by_family'][f]['n']})" for f in fams) + " |")
    L += ["", "## Table B: candidate utilisation (shown KB candidates read as evaluation types)", "",
          "| Method | Coverage (n_in / N) | In-candidate Acc (correct / n_in) | Out-of-candidate Acc (correct / n_out) | Final L2 | out-of-candidate answers (correct) |",
          "|---|---|---|---|---|---|"]
    for c, u in ut.items():
        L.append(f"| {c} | {pct(u['coverage'])} ({u['n_in']} / {u['n']}) | {pct(u['acc_in'])} ({u['correct_in']} / {u['n_in']}) | "
                 f"{pct(u['acc_out'])} ({u['correct_out']} / {u['n_out']}) | {pct(cs[c]['all']['L2']['accuracy'])} | {u['out_of_candidate_answers']} ({u['out_of_candidate_correct']}) |")
    L += ["", "Accuracy by the GT's position among the shown candidates (correct / n):", "", "| Method | rank 1 | rank 2 | rank 3 | rank 4 | rank 5 |", "|---|---|---|---|---|---|"]
    for c, u in ut.items():
        L.append(f"| {c} | " + " | ".join(f"{pct(v['acc'])} ({v['correct']} / {v['n']})" for v in u["by_gt_rank"].values()) + " |")
    L.append("")
    for c in ("C1", "C2", "C3"):
        p = ut[c]["parse"]
        L.append(f"* {c} parse: {p['complete_permutations']} complete permutations, {p['incomplete_or_duplicate']} incomplete / duplicate, "
                 f"{p['format_errors']} format errors {p['format_error_reasons']} (R14 / kNN order kept), {p['inference_errors']} inference errors")
    L.append(f"* C4 mapping: {ut['C4']['map_status']}")
    L += ["", "## Table C: correction and corruption", "",
          "C2-C4 against C0 (R14 top 1); C1 against its own CLIP-kNN top 1. Net = (corrected - corrupted) / N = final - direct.", "",
          "| Method | Direct L2 | Final L2 | Retained | Corrected | Corrupted | Unresolved | Correction Rate | Corruption Rate | Net Gain |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c, t in tr.items():
        L.append(f"| {c} | {pct(t['direct_acc'])} | {pct(t['final_acc'])} | {t['retained']} | {t['corrected']} | {t['corrupted']} | {t['unresolved']} | "
                 f"{pct(t['correction_rate'])} | {pct(t['corruption_rate'])} | {100 * t['net_gain']:+.1f} |")
    L += ["", "## Table D: pre-specified comparisons (L2 type accuracy, first - second; Holm over five)", "",
          "| Comparison | L2 Difference | Cluster CI | Class CI | records +/- | unique pairs +/- | McNemar p | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for k, c in res["primary"].items():
        L.append(f"| {k} | {100 * c['diff']:+.1f} | [{100 * c['ci_dup'][0]:+.1f}, {100 * c['ci_dup'][1]:+.1f}] | [{100 * c['ci_class'][0]:+.1f}, {100 * c['ci_class'][1]:+.1f}] | "
                 f"+{c['records_first_only_correct']} / -{c['records_second_only_correct']} | +{c['unique_gained']} / -{c['unique_lost']} | {c['p_mcnemar']:.3g} | {c['p_holm']:.3g} |")
    L += ["", "## Paired analyses (descriptive)", "", "### C2 vs C1 (retriever)", "", "| GT among the shown candidates | n | C1 L2 | C2 L2 |", "|---|---|---|---|"]
    for g, v in res["c2_vs_c1"].items():
        L.append(f"| {g} | {v['n']} | {pct(v['C1_acc'])} | {pct(v['C2_acc'])} |")
    v = res["c3_vs_c2"]
    L += ["", "### C3 vs C2 (compact knowledge)", "", f"* L2 {100 * v['L2_diff']:+.1f}, L1 {100 * v['L1_diff']:+.1f}; C2 wrong -> C3 right {v['C2_wrong_C3_right']}, "
          f"C2 right -> C3 wrong {v['C2_right_C3_wrong']}", f"* top confusions (GT -> prediction, records): C2 {v['top_confusions']['C2']}; C3 {v['top_confusions']['C3']}"]
    v = res["c3_vs_c4"]
    L += ["", "### C3 vs C4 (ranking vs open-ended recognition, matched candidate evidence)", "",
          f"* C3 right / C4 wrong {v['C3_right_C4_wrong']} records ({v['unique_pairs']['C3_only']} unique pairs); C4 right / C3 wrong {v['C4_right_C3_wrong']} "
          f"({v['unique_pairs']['C4_only']} unique pairs)",
          f"* correct R14 top 1 retained: C3 {pct(v['retained_rate']['C3'])}, C4 {pct(v['retained_rate']['C4'])}; C4 correct answers outside the candidates: "
          f"{v['C4_out_of_candidate_correct']}"]
    L += ["", "## Efficiency", "", "```json", json.dumps(res["efficiency"], indent=1, default=str), "```"]
    return "\n".join(L) + "\n"


def cases(x, gtl, test, units, pred, shown, c0, c1, c2, c3, c4, corr, path: Path) -> None:
    """Local page with the query images (relative links into the dataset folder): never committed."""
    tax = x["tax"]
    nm = lambda t: tax["type_name"].get(t, t or "none")  # noqa: E731
    et = lambda t: tax["eval_type"].get(t, t)  # noqa: E731
    root = x["dataset_root"]

    def rel(p):
        import os
        return os.path.relpath(root / p, path.parent)
    idx = {s: i for i, s in enumerate(test)}
    sel = {"C3 right, C4 wrong": [s for s in test if corr["C3"][idx[s]] and not corr["C4"][idx[s]]],
           "C4 right, C3 wrong": [s for s in test if corr["C4"][idx[s]] and not corr["C3"][idx[s]]],
           "R14 top 1 right, changed to wrong (C2 / C3 / C4)": [s for s in test if corr["C0"][idx[s]] and not all(corr[c][idx[s]] for c in ("C2", "C3", "C4"))],
           "R14 top 1 wrong, corrected (C2 / C3 / C4)": [s for s in test if not corr["C0"][idx[s]] and any(corr[c][idx[s]] for c in ("C2", "C3", "C4"))],
           "GT at rank 4 or 5 of the R14 candidates": [s for s in test if gtl[s]["type"] in [et(t) for t in shown["C4"][s][3:5]]]}
    L = ["<!doctype html><meta charset='utf-8'><title>Controlled comparison C0-C4 cases (local)</title>",
         "<style>body{font:12px sans-serif}td,th{border:1px solid #ccc;padding:3px;vertical-align:top}.ok{background:#dfd}.no{background:#fdd}img{width:150px}</style>",
         "<p>Local page with benchmark images: do not publish. One record per unique image pair in each group.</p>"]
    for title, ids in sel.items():
        seen, keep = set(), []
        for s in ids:
            if units[s] not in seen:
                seen.add(units[s])
                keep.append(s)
        L.append(f"<h2>{html.escape(title)} ({len(ids)} records, {len(keep)} pairs)</h2><table><tr><th>sample</th><th>TopCam</th><th>SideView</th><th>GT</th>"
                 "<th>CLIP-kNN top 5</th><th>R14 top 5</th><th>C0</th><th>C1</th><th>C2 ranking</th><th>C3 ranking</th><th>C4 answer</th></tr>")
        for s in keep:
            q = x["questions"][s]
            v = {im["view"]: im["path"] for im in q["images"]}
            cell = lambda c: f"<td class='{'ok' if corr[c][idx[s]] else 'no'}'>{html.escape(nm(pred[c][s]['pred_type']))}</td>"  # noqa: E731

            def rk(cond, rows):
                p = rows[s].get("parse") or {}
                order = p.get("type_ids") or []
                ok = "ok" if corr[cond][idx[s]] else "no"
                return f"<td class='{ok}'>" + "<br>".join(html.escape(nm(t)) for t in order) + (f"<br><i>{html.escape(p.get('reason') or '')}</i>" if p.get("reason") else "") + "</td>"
            L.append(f"<tr><td>{s}<br>{units[s]}</td><td><img src='{html.escape(rel(v['topCam']))}'></td><td><img src='{html.escape(rel(v['sideView']))}'></td>"
                     f"<td>{html.escape(nm(gtl[s]['type']))}</td><td>{'<br>'.join(html.escape(nm(t)) for t in shown['C1'][s])}</td>"
                     f"<td>{'<br>'.join(html.escape(nm(t)) for t in shown['C4'][s])}</td>{cell('C0')}{cell('C1')}{rk('C2', c2['rows'])}{rk('C3', c3['rows'])}"
                     f"<td class='{'ok' if corr['C4'][idx[s]] else 'no'}'>{html.escape(str((c4['rows'][s].get('prediction') or {}).get('L2')))}"
                     f"<br>-> {html.escape(nm(pred['C4'][s]['pred_type']))}</td></tr>")
        L.append("</table>")
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["audit", "evaluate"])
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets", help="the local UFG-SIC copy (query images; the cases page links to it)")
    ap.add_argument("--out", default="reports/benchmark_rar_surgir_controlled")
    a = ap.parse_args()
    return audit(a) if a.command == "audit" else evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
