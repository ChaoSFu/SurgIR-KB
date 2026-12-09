#!/usr/bin/env python3
"""HOSPI phase 3: unified evaluation of B01-B17 on HOSPI G1 and the matched UFG-SIC TopCam comparison (evaluation side).

  python scripts/eval_hospi_g1_benchmark.py [--dataset-root Hospitools_Dataset_DSLR] [--no-html]

Reads the frozen phase-3 inputs, every completed phase-3 run and the reused frozen rankings, and writes
  reports/hospi_g1_benchmark_results.{md,json,csv}       Tables A (full benchmark), C (vocabulary), D (domains), F (efficiency),
                                                           duplicate / capture-group analysis, pre-registered comparisons (Holm)
  reports/hospi_g1_cross_domain_analysis.md               Table B (matched UFG TopCam vs HOSPI, shared types), per-class change
  reports/hospi_g1_retrieval_recognition_analysis.md      Table E, R@k, candidate coverage, correction / corruption
  reports/hospi_g1_cases.html                             local case page (embeds HOSPI images: never commit)
A method without a complete run is reported as pending (B08 until the user runs the API); nothing is imputed.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.dataset import hospi_taxonomy as ht  # noqa: E402
from surgir_bench.evaluation import hospi_eval as E  # noqa: E402
from surgir_bench.evaluation.normalization import load_aliases  # noqa: E402
from surgir_bench.evaluation.paired import paired_bootstrap  # noqa: E402
from surgir_bench.hospi import phase3 as H  # noqa: E402
from surgir_bench.hospi import phase3_eval as PE  # noqa: E402

PHASE3 = "configs/hospi_external/benchmark_phase3/phase3.yaml"
HPROTO = "configs/hospi_external/protocol.yaml"
BP1 = "configs/benchmark_phase1/protocol.yaml"
REPORTS = {"results": "reports/hospi_g1_benchmark_results", "cross": "reports/hospi_g1_cross_domain_analysis.md",
           "rr": "reports/hospi_g1_retrieval_recognition_analysis.md", "cases": "reports/hospi_g1_cases.html"}
ORDER = [f"B{i:02d}" for i in range(1, 18)]
SHORT = {"B01": "EfficientNet-B7 LP", "B02": "EfficientNet-B7 FT", "B03": "ViT-B/16 LP", "B04": "ViT-B/16 FT", "B05": "CLIP Zero-shot",
         "B06": "SigLIP2 Zero-shot", "B07": "Qwen3.5-9B", "B08": "qwen4-max", "B09": "Text RAG", "B10": "FineG-RAG (Adapted)",
         "B11": "SurgIR-V", "B12": "DINOv2 Retrieval", "B13": "SigLIP2 I2I", "B14": "SigLIP2 I2T", "B15": "SurgIR-R",
         "B16": "RAR (Adapted)", "B17": "G2D (Adapted)"}
TRAIN = {**{m: "UFG" for m in ("B01", "B02", "B03", "B04")}}
EXT_KB = {"B09", "B10", "B11", "B12", "B13", "B14", "B15", "B16"}
RUNNER = {"B07", "B08", "B09", "B10", "B11"}
TARGETS = ("hospi", "ufg")
OPT = {"results": None, "allow_mock": False}                 # set in main(): results root; mock runs only in dry runs


def pct(x, sd=None):
    if x is None:
        return "-"
    return f"{100 * x:.1f}" + (f" ± {100 * sd:.1f}" if sd is not None else "")


def pp(x):
    return "-" if x is None else f"{100 * x:+.1f}"


def kb_text_type(doc_type: str | None) -> str | None:
    """Text-KB card ids ('type.x') as taxonomy type ids ('type:x')."""
    return None if not doc_type else "type:" + doc_type.split(".", 1)[1] if doc_type.startswith("type.") else doc_type


# ----------------------------------------------------------------------------------------------- loading
class Ctx:
    def __init__(self, a):
        self.cfg3 = load_yaml(resolve_path(a.config))
        self.hproto = load_yaml(resolve_path(HPROTO))
        self.bp1 = load_yaml(resolve_path(BP1))
        self.man_dir = resolve_path(self.hproto["outputs"]["manifests"])
        fr = read_json(self.man_dir / "hospi_freeze.json")
        if not fr["approved"]:
            raise SystemExit("the HOSPI mapping freeze is not approved")
        self.tax = T.load(resolve_path(self.hproto["taxonomy"]["frozen_taxonomy"]), fr["inputs"]["frozen_taxonomy"]["sha256"])
        self.l1map = ht.eval_l1_map(self.tax, load_yaml(resolve_path(self.hproto["taxonomy"]["mapping_table"])))
        self.al = load_aliases(resolve_path(self.bp1["evaluation"]["aliases"]))
        self.inputs = resolve_path(self.cfg3["inputs"]["root"])
        pin = read_json(self.inputs / "phase3_inputs.json")
        for rel, sha in pin["files"].items():
            if sha256_file(self.inputs / rel) != sha:
                raise SystemExit(f"phase-3 input {rel} changed after it was built")
        self.inputs_manifest = pin
        rows = H.g1_rows(self.man_dir, resolve_path(self.cfg3["inputs"]["amendment"]))
        self.rows = {r["sample_id"]: r for r in rows}
        self.ids = sorted(self.rows)
        if len(self.ids) != int(self.cfg3["inputs"]["expected_g1"]) or self.ids != read_json(self.inputs / "hospi_g1.json")["sample_ids"]:
            raise SystemExit("HOSPI G1 sample ids differ from the frozen phase-3 sample list")
        self.gt = {"hospi": {s: E.gt_label(r, self.tax, self.l1map) for s, r in self.rows.items()}}
        self.folder = {s: r["collection_group_id"] for s, r in self.rows.items()}
        self.neardup = {s: r.get("near_duplicate_group_id") or s for s, r in self.rows.items()}
        # UFG-SIC: test_v2 (full) and the shared-type subset, TopCam image clusters
        ugt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
        test = read_json(resolve_path(self.bp1["data"]["test"]["sample_list"]))["sample_ids"]
        self.ufg_all = list(test)
        self.ufg_ids = read_json(self.inputs / "ufg_test_shared_topcam.json")["sample_ids"]
        gtu, self.l1_mismatch = {}, 0
        for s in test:
            g = U.gt_labels(ugt[s], self.tax)
            if self.l1map.get(g["type"]) != g["L1"]:
                self.l1_mismatch += 1
            gtu[s] = {**g, "L1": self.l1map.get(g["type"])}
        self.gt["ufg"] = gtu
        qs = {q["sample_id"]: q for q in read_jsonl(resolve_path("benchmark/questions.jsonl"))}
        self.ufg_cluster = {s: next(im["sha256"] for im in qs[s]["images"] if im["view"] == "topCam") for s in test}
        self.shared_types = sorted({self.gt["hospi"][s]["type"] for s in self.ids})
        self.seen = list(self.tax["dev_seen_types"])
        self.names = {t["type_id"]: t["canonical_name"] for t in self.tax["types"]}
        self.ename = {self.tax["eval_type"][t]: n for t, n in self.names.items()}


def completed_dirs(pattern: str, meta_name: str) -> list[Path]:
    """Completed runs under the results root (pattern relative to it); mock-backend runs are refused unless --allow-mock."""
    out = []
    for p in sorted(OPT["results"].glob(pattern + "/" + meta_name)):
        meta = read_json(p)
        if meta.get("status") != "completed":
            continue
        if (meta.get("model") or {}).get("backend") == "mock" and not OPT["allow_mock"]:
            print(f"skipping mock-backend run {p.parent}")
            continue
        out.append(p.parent)
    return out


def load_reuse(c: Ctx) -> dict:
    """B12-B15: the frozen HOSPI H01-H04 and UFG TopCam D01 / V01 / V04 / V07 rankings (hashes verified)."""
    hr, vr = resolve_path(c.cfg3["reuse"]["hospi_run"]), resolve_path(c.cfg3["reuse"]["ufg_view_ablation"])
    hm, vm = read_json(hr / "manifest.json"), read_json(vr / "manifest.json")
    out, info = {}, {}
    for b, (h, v) in c.cfg3["reuse"]["map"].items():
        for tgt, root, key, man, ids in (("hospi", hr, h, hm["methods"], c.ids), ("ufg", vr, v, vm["conditions"], c.ufg_ids)):
            p = root / key / "rankings.jsonl"
            sha = sha256_file(p)
            if sha != man[key]["sha256"]:
                raise SystemExit(f"{b}: frozen rankings {rel_to_bench(p)} changed")
            rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
            if any(s not in rk for s in ids):
                raise SystemExit(f"{b}: {rel_to_bench(p)} does not cover the {tgt} sample list")
            out[(b, tgt)] = {s: rk[s] for s in ids}
            info[(b, tgt)] = {"path": rel_to_bench(p), "sha256": sha}
    return {"rankings": out, "info": info}


def runner_run(c: Ctx, b: str, tgt: str) -> tuple[dict | None, dict]:
    exp = ("HOSPI3_" if tgt == "hospi" else "UFGTOP3_") + b
    ids = c.ids if tgt == "hospi" else c.ufg_ids
    want_mode = "single_view" if tgt == "hospi" else "top_only"
    best = None
    for d in completed_dirs(f"{exp}/*/*/*", "experiment_metadata.json"):
        meta = read_json(d / "experiment_metadata.json")
        rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl", tolerant=True)}
        if meta.get("input_mode") != want_mode or "hospi_phase3/" not in str((meta.get("prompt") or {}).get("path")):
            continue
        if all(s in rows for s in ids):
            best = (d, meta, rows)
    if best is None:
        return None, {"status": "pending", "experiment_id": exp}
    d, meta, rows = best
    return {s: rows[s] for s in ids}, {"status": "complete", "run": rel_to_bench(d), "experiment_id": exp, "meta": meta}


def own_run(c: Ctx, b: str, tgt: str) -> tuple[dict | None, dict]:
    run = c.cfg3["methods"][b]["run"]
    ids = c.ids if tgt == "hospi" else c.ufg_ids
    sub = "hospi" if tgt == "hospi" else "ufg_topcam"
    dirs = [d for d in completed_dirs(f"{run}/{sub}/*", "metadata.json") if not read_json(d / "metadata.json").get("smoke")]
    for d in reversed(dirs):
        rows = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")}
        if all(s in rows for s in ids):
            return {s: rows[s] for s in ids}, {"status": "complete", "run": rel_to_bench(d), "meta": read_json(d / "metadata.json")}
    return None, {"status": "pending", "run": None}


def supervised_runs(c: Ctx, b: str, stage: str = "final") -> tuple[dict, dict]:
    run = c.cfg3["methods"][b]["run"]
    root = OPT["results"] / Path(c.cfg3["supervised"]["out_root"]).name / run / stage
    seeds = {}
    for p in sorted(root.glob("*/metadata.json")):
        meta = read_json(p)
        if meta.get("status") != "completed" or not meta.get("is_protocol_run"):
            continue
        seed = meta.get("seed") if stage == "final" else meta["legacy_checkpoint"]["seed"]
        seeds[seed] = (p.parent, meta)
    out = {}
    for seed, (d, meta) in sorted(seeds.items()):
        rows = list(read_jsonl(d / "predictions.jsonl"))
        out[seed] = {"run": rel_to_bench(d), "meta": meta, "hospi": {r["sample_id"]: r for r in rows if r["target"] == "hospi"},
                     "ufg": {r["sample_id"]: r for r in rows if r["target"] == "ufg_test_topcam"}}
    want = set(c.bp1["supervised"]["seeds"])
    status = "complete" if set(out) == want and all(len(v["hospi"]) == len(c.ids) for v in out.values()) else ("pending" if not out else "incomplete")
    return out, {"status": status, "seeds": sorted(out)}


def classify_pred(c: Ctx, type_id: str | None) -> dict:
    return PE.with_eval_l1(U.classifier_prediction(type_id, c.tax), c.l1map)


def gen_pred(c: Ctx, row: dict | None) -> dict:
    return PE.with_eval_l1(U.generative_prediction(row, c.tax, c.al), c.l1map)


def collect(c: Ctx) -> dict:
    reuse = load_reuse(c)
    M = {}
    for b in ORDER:
        e = {"id": b, "name": SHORT[b], "kind": c.cfg3["methods"][b]["kind"], "targets": {}}
        for tgt in TARGETS:
            ids = c.ids if tgt == "hospi" else c.ufg_ids
            t = {"status": "pending"}
            if b in ("B01", "B02", "B03", "B04"):
                if tgt == "hospi":
                    seeds, st = supervised_runs(c, b)
                    e["seeds_raw"], e["supervised_status"] = seeds, st
                    leg, lst = supervised_runs(c, b, "legacy")
                    e["legacy_raw"], e["legacy_status"] = leg, lst
                seeds = e["seeds_raw"]
                if e["supervised_status"]["status"] == "complete":
                    src = "hospi" if tgt == "hospi" else "ufg"
                    t = {"status": "complete", "seed_pred": {sd: {s: classify_pred(c, v[src][s]["pred_type"]) for s in ids} for sd, v in seeds.items()},
                         "runs": [v["run"] for v in seeds.values()]}
                    if tgt == "ufg":
                        t["seed_pred_full"] = {sd: {s: classify_pred(c, v["ufg"][s]["pred_type"]) for s in c.ufg_all} for sd, v in seeds.items()}
                else:
                    t = {"status": e["supervised_status"]["status"]}
            elif b in ("B12", "B13", "B14", "B15"):
                rk = reuse["rankings"][(b, tgt)]
                t = {"status": "complete", "rankings": rk, "pred": {s: classify_pred(c, rk[s][0]) for s in ids}, "source": reuse["info"][(b, tgt)]}
            elif b in RUNNER:
                rows, info = runner_run(c, b, tgt)
                t = {"status": info["status"], **({"rows": rows, "pred": {s: gen_pred(c, rows[s]) for s in ids}, "run": info["run"],
                                                    "meta": info["meta"]} if rows else {})}
            else:
                rows, info = own_run(c, b, tgt)
                if rows:
                    t = {"status": "complete", "rows": rows, "run": info["run"], "meta": info["meta"],
                         "pred": {s: classify_pred(c, rows[s].get("pred_type")) for s in ids}}
                    if b in ("B05", "B06"):
                        t["pred_seen"] = {s: classify_pred(c, rows[s].get("pred_type_seen")) for s in ids}
            e["targets"][tgt] = t
        M[b] = e
    # Protocol B for the reused rankings (vocabulary restriction before ranking / RRF)
    vs = set(c.seen)
    for tgt, (i2i, i2t) in (("hospi", ("B13", "B14")), ("ufg", ("B13", "B14"))):
        ids = c.ids if tgt == "hospi" else c.ufg_ids
        for b in ("B12", "B13", "B14"):
            rk = M[b]["targets"][tgt]["rankings"]
            M[b]["targets"][tgt]["pred_seen"] = {s: classify_pred(c, (PE.restrict(rk[s], vs) or [None])[0]) for s in ids}
        r14b = PE.r14_restricted(M[i2i]["targets"][tgt]["rankings"], M[i2t]["targets"][tgt]["rankings"], c.seen, ids)
        M["B15"]["targets"][tgt]["pred_seen"] = {s: classify_pred(c, r14b[s][0]) for s in ids}
        M["B15"]["targets"][tgt]["rankings_seen"] = r14b
    return M


# ----------------------------------------------------------------------------------------------- scoring
def score_target(c: Ctx, e: dict, tgt: str, ids: list[str], key: str = "pred") -> dict | None:
    t = e["targets"][tgt]
    if t.get("status") != "complete":
        return None
    folder = c.folder if tgt == "hospi" else None
    if "seed_pred" in t and key == "pred":
        per = {sd: PE.population(p, c.gt[tgt], ids, folder) for sd, p in t["seed_pred"].items()}
        return {"seeds": per, "summary": PE.seed_summary(per), "L2_acc": PE.seed_summary(per)["L2_acc"]["mean"]}
    if key not in t:
        return None
    return PE.population(t[key], c.gt[tgt], ids, folder)


def correctness(c: Ctx, e: dict, tgt: str, ids: list[str], level: str = "L2", key: str = "pred") -> list[float] | None:
    t = e["targets"][tgt]
    if t.get("status") != "complete":
        return None
    if "seed_pred" in t:
        return PE.seed_mean_correct(t["seed_pred"], c.gt[tgt], ids, level)
    if key not in t:
        return None
    return [float(PE.correct(t[key][s], c.gt[tgt][s], level)) for s in ids]


def statistics(c: Ctx, M: dict) -> dict:
    st = c.cfg3["statistics"]
    nb, seed = int(st["bootstrap"]["n_resamples"]), int(st["bootstrap"]["seed"])
    ids = c.ids
    folders, classes = [c.folder[s] for s in ids], [c.gt["hospi"][s]["type"] for s in ids]
    out = {}
    for fam, pairs in st["families"].items():
        block, missing = {}, []
        for oth, ref in pairs:
            a, b = correctness(c, M[ref], "hospi", ids), correctness(c, M[oth], "hospi", ids)
            if a is None or b is None:
                missing.append(f"{oth} - {ref}")
                continue
            r = PE.paired(a, b, folders, classes, nb, seed)
            nd = paired_bootstrap(a, b, [c.neardup[s] for s in ids], n_resamples=nb, seed=seed)
            r["ci_near_duplicate_group"] = [nd["ci_low"], nd["ci_high"]]
            a1, b1 = correctness(c, M[ref], "hospi", ids, "L1"), correctness(c, M[oth], "hospi", ids, "L1")
            r["L1_diff"] = round(float(np.mean(b1) - np.mean(a1)), 6)
            for side, m in (("ref", ref), ("other", oth)):
                if "seed_pred" in M[m]["targets"]["hospi"]:
                    r[f"{side}_seed_acc"] = {str(sd): round(float(np.mean([PE.correct(p[s], c.gt["hospi"][s]) for s in ids])), 6)
                                             for sd, p in M[m]["targets"]["hospi"]["seed_pred"].items()}
            block[f"{oth} - {ref}"] = r
        adj = U.holm({k: v["p_sign_flip"] for k, v in block.items()})
        for k in block:
            block[k]["p_holm"] = adj[k]
        out[fam] = {"comparisons": block, "missing": missing, "family_complete": not missing,
                    "holm_over": sorted(block), "note": None if not missing else "Holm over the available comparisons only; the family is incomplete"}
    return out


def cross_domain(c: Ctx, M: dict) -> dict:
    out = {}
    nb, seed = int(c.cfg3["statistics"]["bootstrap"]["n_resamples"]), int(c.cfg3["statistics"]["bootstrap"]["seed"])
    for b in ORDER:
        e = M[b]
        res = {}
        for key, label in (("pred", "A"), ("pred_seen", "B")):
            su, sh = score_target(c, e, "ufg", c.ufg_ids, key), score_target(c, e, "hospi", c.ids, key)
            if su is None or sh is None:
                continue
            cu, ch = correctness(c, e, "ufg", c.ufg_ids, key=key), correctness(c, e, "hospi", c.ids, key=key)
            ua = float(np.mean(cu))
            ha = float(np.mean(ch))
            if "seeds" in su:
                mr_u = su["summary"]["macro_recall"]["mean"]
                mr_h = sh["summary"]["macro_recall"]["mean"]
                pc_u = {t: float(np.mean([m["per_class"][t]["recall"] for m in su["seeds"].values()])) for t in c.shared_types}
                pc_h = {t: float(np.mean([m["per_class"][t]["recall"] for m in sh["seeds"].values()])) for t in c.shared_types}
                l1u, l1h = su["summary"]["L1_acc"]["mean"], sh["summary"]["L1_acc"]["mean"]
            else:
                mr_u, mr_h = su["macro_recall"], sh["macro_recall"]
                pc_u = {t: su["per_class"].get(t, {}).get("recall") for t in c.shared_types}
                pc_h = {t: sh["per_class"].get(t, {}).get("recall") for t in c.shared_types}
                l1u, l1h = su["L1_acc"], sh["L1_acc"]
            ci = PE.independent_diff(cu, [c.ufg_cluster[s] for s in c.ufg_ids], ch, [c.folder[s] for s in c.ids], nb, seed)
            res[label] = {"ufg_L2": round(ua, 6), "hospi_L2": round(ha, 6), "change": round(ha - ua, 6), "change_ci": ci["ci"],
                          "retention": PE.retention(ua, ha), "ufg_macro_recall": mr_u, "hospi_macro_recall": mr_h,
                          "macro_recall_change": None if mr_u is None or mr_h is None else round(mr_h - mr_u, 6),
                          "ufg_L1": l1u, "hospi_L1": l1h, "per_class_ufg": pc_u, "per_class_hospi": pc_h,
                          "per_class_change": {t: None if pc_u[t] is None or pc_h[t] is None else round(pc_h[t] - pc_u[t], 6) for t in c.shared_types},
                          "n_ufg": len(c.ufg_ids), "n_hospi": len(c.ids)}
            if "seeds" in su:
                res[label]["seed_ufg_L2"] = {str(k): v["L2_acc"] for k, v in su["seeds"].items()}
                res[label]["seed_hospi_L2"] = {str(k): v["L2_acc"] for k, v in sh["seeds"].items()}
        if res:
            out[b] = res
    return out


def supervised_source(c: Ctx, M: dict) -> dict:
    out = {}
    for b in ("B01", "B02", "B03", "B04"):
        t = M[b]["targets"]["ufg"]
        if t.get("status") != "complete":
            continue
        per_full = {sd: PE.population(p, c.gt["ufg"], c.ufg_all) for sd, p in t["seed_pred_full"].items()}
        per_shared = {sd: PE.population(p, c.gt["ufg"], c.ufg_ids) for sd, p in t["seed_pred"].items()}
        out[b] = {"ufg_test_topcam_full": PE.seed_summary(per_full), "ufg_shared_topcam": PE.seed_summary(per_shared), "n_full": len(c.ufg_all)}
        leg = M[b].get("legacy_raw") or {}
        if leg and M[b]["legacy_status"]["status"] == "complete":
            ph = {sd: PE.population({s: classify_pred(c, v["hospi"][s]["pred_type"]) for s in c.ids}, c.gt["hospi"], c.ids) for sd, v in leg.items()}
            pu = {sd: PE.population({s: classify_pred(c, v["ufg"][s]["pred_type"]) for s in c.ufg_ids}, c.gt["ufg"], c.ufg_ids) for sd, v in leg.items()}
            out[b]["legacy_dual_view_control"] = {"hospi": PE.seed_summary(ph), "ufg_shared_topcam": PE.seed_summary(pu)}
    return out


def retrieval_recognition(c: Ctx, M: dict) -> dict:
    out = {"retrieval": {}, "table_e": {}, "correction": {}, "coverage_other": {}, "g2d": {}}
    hc = c.cfg3.get("hard_types") or {}
    low = set((hc.get("ufg_low_recall") or {}).get("types") or [])
    fam = {t["type_id"]: t.get("kb_family") for t in c.tax["types"]}
    for tgt, ids in (("hospi", c.ids), ("ufg", c.ufg_ids)):
        gt = c.gt[tgt]
        R = out["retrieval"].setdefault(tgt, {})
        for b in ("B12", "B13", "B14", "B15"):
            R[b] = PE.retrieval_block(M[b]["targets"][tgt]["rankings"], gt, ids, c.tax)
        b15 = M["B15"]["targets"][tgt]["rankings"]
        # ---- B11 SurgIR-V vs B15 SurgIR-R (fixed direct reference)
        t11 = M["B11"]["targets"][tgt]
        if t11.get("status") == "complete":
            cand = {s: (t11["rows"][s].get("candidates") or {}).get("types") or [] for s in ids}
            mism = [s for s in ids if cand[s] != b15[s][:5]]
            direct = [PE.correct(M["B15"]["targets"][tgt]["pred"][s], gt[s]) for s in ids]
            final = [PE.correct(t11["pred"][s], gt[s]) for s in ids]
            cov = [gt[s]["type"] in U.as_eval_types(cand[s], c.tax) for s in ids]
            corr = PE.correction(direct, final)
            corr["candidate_mismatch_with_B15_top5"] = len(mism)
            ranks_c = []
            for s in ids:
                seq = U.as_eval_types(cand[s], c.tax)
                p = t11["pred"][s].get("pred_type")
                ranks_c.append(seq.index(p) + 1 if p in seq else "outside the candidates / no type")
            corr["chosen_candidate_rank"] = {str(k): v for k, v in sorted(Counter(ranks_c).items(), key=lambda x: (isinstance(x[0], str), str(x[0])))}
            by = {}
            ranks = {s: PE.rank_of(b15[s], gt[s], c.tax) for s in ids}
            keyfns = {"gt_rank": lambda s: PE.rank_bucket(ranks[s]), "L1_family": lambda s: gt[s]["L1"],
                      "bp1_hard_family": lambda s: (hc.get("bp1_family") if fam.get(gt[s]["kb_type"]) == hc.get("bp1_family") else "other families"),
                      "ufg_low_recall_type": lambda s: "UFG low-recall type" if gt[s]["type"] in low else "other type"}
            if tgt == "hospi":
                keyfns["speciality"] = lambda s: "General Surgery" if c.rows[s]["speciality"] == "General_Surgery" else "Orthopaedics"
            for name, fn in keyfns.items():
                groups = defaultdict(list)
                for i, s in enumerate(ids):
                    groups[fn(s)].append(i)
                by[name] = {g: PE.correction([direct[i] for i in ix], [final[i] for i in ix]) for g, ix in sorted(groups.items())}
            corr["by"] = by
            out["correction"].setdefault(tgt, {})["B11"] = corr
            out["table_e"].setdefault(tgt, {})["B11"] = {"direct_L2": corr["direct_acc"], **PE.candidate_split(final, cov), "final_L2": corr["final_acc"],
                                                         "corrected": corr["corrected"], "corrupted": corr["corrupted"], "net_gain": corr["net_gain"],
                                                         "candidates": "R14 KB-level top 5 (frozen H04 / V07 order)"}
        # ---- B16 RAR: own CLIP direct top 1, 5 distinct candidates
        t16 = M["B16"]["targets"][tgt]
        if t16.get("status") == "complete":
            rows = t16["rows"]
            R["B16"] = PE.retrieval_block({s: rows[s]["retrieval"]["type_ranking"] for s in ids}, gt, ids, c.tax)
            direct = [PE.correct(classify_pred(c, rows[s]["retrieval"]["top1"]), gt[s]) for s in ids]
            final = [PE.correct(t16["pred"][s], gt[s]) for s in ids]
            cov = [gt[s]["type"] in U.as_eval_types(rows[s]["retrieval"]["candidates"], c.tax) for s in ids]
            corr = PE.correction(direct, final)
            corr["pred_source"] = dict(Counter(rows[s].get("pred_source") for s in ids))
            out["correction"].setdefault(tgt, {})["B16"] = corr
            out["table_e"].setdefault(tgt, {})["B16"] = {"direct_L2": corr["direct_acc"], **PE.candidate_split(final, cov), "final_L2": corr["final_acc"],
                                                         "corrected": corr["corrected"], "corrupted": corr["corrupted"], "net_gain": corr["net_gain"],
                                                         "candidates": "5 distinct types of the CLIP-kNN memory"}
        # ---- B17 G2D: CLIP top 1, adaptive-K shortlist, confidence routes
        t17 = M["B17"]["targets"][tgt]
        if t17.get("status") == "complete":
            rows = t17["rows"]
            R["B17"] = PE.retrieval_block({s: rows[s]["clip"]["ranking"] for s in ids}, gt, ids, c.tax)
            direct = [PE.correct(classify_pred(c, rows[s]["clip"]["top1"]), gt[s]) for s in ids]
            final = [PE.correct(t17["pred"][s], gt[s]) for s in ids]
            cov = [gt[s]["type"] in U.as_eval_types([x[0] for x in rows[s]["clip"]["candidates"]], c.tax) for s in ids]
            corr = PE.correction(direct, final)
            out["correction"].setdefault(tgt, {})["B17"] = corr
            out["table_e"].setdefault(tgt, {})["B17"] = {"direct_L2": corr["direct_acc"], **PE.candidate_split(final, cov), "final_L2": corr["final_acc"],
                                                         "corrected": corr["corrected"], "corrupted": corr["corrupted"], "net_gain": corr["net_gain"],
                                                         "candidates": "adaptive-K CLIP shortlist (Route B only reaches the VLM)"}
            routes = Counter(rows[s]["route"] for s in ids)
            stages = Counter(((rows[s].get("verifier") or {}).get("projection") or {}).get("stage") if rows[s].get("verifier") else "route_A" for s in ids)
            out["g2d"][tgt] = {"routes": dict(routes), "direct_route_ratio": round(routes.get("A", 0) / len(ids), 6) if ids else None,
                               "projection_stages": dict(stages),
                               "top1_prob": np.percentile([rows[s]["clip"]["top1_prob"] for s in ids], [5, 25, 50, 75, 95]).round(4).tolist(),
                               "entropy": np.percentile([rows[s]["clip"]["entropy"] for s in ids], [5, 25, 50, 75, 95]).round(4).tolist(),
                               "K": dict(sorted(Counter(rows[s]["clip"]["K"] for s in ids).items())),
                               "vlm_calls": int(sum(rows[s].get("vlm_calls", 0) for s in ids))}
        # ---- B09 / B10 candidate coverage (what the VLM was given)
        for b in ("B09", "B10"):
            t = M[b]["targets"][tgt]
            if t.get("status") != "complete":
                continue
            rows = t["rows"]
            if b == "B09":
                cands = {s: [kb_text_type(d.get("instrument_type_id")) for d in (rows[s].get("retrieval") or {}).get("docs") or []] for s in ids}
                what = "BM25 top-5 type cards"
            else:
                cands = {s: [g["type_id"] for g in (rows[s].get("retrieval") or {}).get("groups") or []] for s in ids}
                R[b] = PE.retrieval_block({s: [x["type_id"] for x in rows[s]["retrieval"]["type_ranking_top5"]] for s in ids}, gt, ids, c.tax, ks=(1, 3, 5))
                what = "DINOv2 top-1 reference group"
            final = [PE.correct(t["pred"][s], gt[s]) for s in ids]
            cov = [gt[s]["type"] in U.as_eval_types([x for x in cands[s] if x], c.tax) for s in ids]
            out["coverage_other"].setdefault(tgt, {})[b] = {**PE.candidate_split(final, cov), "candidates": what, "final_L2": round(float(np.mean(final)), 6)}
    return out


def efficiency(c: Ctx, M: dict) -> dict:
    out = {}
    for b in ORDER:
        e, t = M[b], M[b]["targets"]["hospi"]
        if t.get("status") != "complete":
            continue
        r = {"vlm_calls_per_image": 0}
        if b in ("B01", "B02", "B03", "B04"):
            metas = [v["meta"] for v in e["seeds_raw"].values()]
            lat = [x.get("latency_ms") for v in e["seeds_raw"].values() for x in v["hospi"].values() if x.get("latency_ms") is not None]
            r.update(trainable_params=metas[0].get("trainable_params"), total_params=metas[0].get("total_params"),
                     source_training_seconds_mean=round(float(np.mean([m["train_seconds"] for m in metas])), 1),
                     online_latency_ms=round(float(np.mean(lat)), 2) if lat else None,
                     peak_gpu_memory_mb=max((m.get("peak_gpu_memory_mb") or 0) for m in metas) or None, hardware=metas[0].get("gpu"),
                     batch_size=1, cache="none")
        elif b in ("B12", "B13", "B14", "B15"):
            hm = read_json(resolve_path(c.cfg3["reuse"]["hospi_run"]) / "manifest.json")
            r.update(trainable_params=0, timing=hm.get("timing"), hardware=(hm.get("query_features", {}).get("siglip2") or {}).get("device"),
                     cache="frozen rankings (reused)")
        elif b in RUNNER:
            rows = list(t["rows"].values())
            lat = [x.get("latency_ms") for x in rows if x.get("latency_ms") is not None and not (x.get("inference_cache") or {}).get("hit")]
            calls = {"B09": 2}.get(b, 1)
            meta = t["meta"]
            r.update(trainable_params=0, online_latency_ms=round(float(np.mean(lat)), 1) if lat else None, vlm_calls_per_image=calls,
                     vlm_calls=calls * len(rows), hardware=f"API ({rows[0].get('model_version') or rows[0].get('model')})" if b == "B08" else meta.get("gpu"), batch_size=(meta.get("generation") or {}).get("batch_size", 1),
                     input_tokens_mean=round(float(np.mean([x["input_tokens"] for x in rows if x.get("input_tokens")])), 1)
                     if any(x.get("input_tokens") for x in rows) else None,
                     cost_usd=round(sum(x.get("cost_usd") or 0 for x in rows), 4) if b == "B08" else None, cache=meta.get("inference_cache"))
        else:
            meta = t["meta"]
            if b in ("B05", "B06"):
                r.update(trainable_params=0, online_latency_ms=(meta.get("timing") or {}).get("latency_ms_per_pair"), hardware=meta.get("gpu"),
                         total_params=(meta.get("encoder") or {}).get("n_params"), batch_size=1)
            else:
                rows = list(t["rows"].values())
                calls = sum(x.get("vlm_calls", 0) for x in rows)
                vl = [((x.get("vlm") or (x.get("verifier") or {}).get("vlm") or {})) for x in rows]
                lat = [v["latency_ms"] for v in vl if v.get("latency_ms") is not None and not (v.get("cache") or {}).get("hit")]
                r["online_latency_ms"] = round(float(np.mean(lat)), 1) if lat else None
                r["latency_note"] = "mean VLM call latency of fresh calls (Route-A G2D images need no call)"
                r.update(trainable_params=0, vlm_calls=calls, vlm_calls_per_image=round(calls / len(rows), 3), timing=meta.get("timing"),
                         hardware=(meta.get("model") or {}).get("device") or None, cache="results/_vlm_input_cache_hospi3")
        out[b] = r
    return out


# ----------------------------------------------------------------------------------------------- reports
def write_reports(c: Ctx, M: dict, res: dict, a) -> None:
    A, SUP, X, RR, STAT, EFF = res["table_a"], res["supervised_source"], res["cross_domain"], res["rr"], res["statistics"], res["efficiency"]
    unblind = ("HOSPI is partially unblinded: the phase-2 retrieval results (B12-B15 on G1 + G2) and the amendment-1 single-instrument "
               "selection were seen before this phase; phase 3 is a supplementary external comparison of frozen methods, not a fully "
               "blinded confirmatory study.")
    L = ["# HOSPI G1 full benchmark (phase 3) - results", "", f"Generated {utc_now()} by scripts/eval_hospi_g1_benchmark.py ({PE.VERSION}).", "",
         f"> {unblind}", "",
         f"HOSPI G1 = {len(c.ids)} single-instrument images ({len(c.shared_types)} L2 types, {len(set(c.folder.values()))} capture folders); "
         "every method sees one image. Scoring: the frozen HOSPI evaluator (hospi_eval_v1 L1 / L2 rules; generative answers through the "
         "frozen alias map; Unknown / Unmapped / Invalid count as wrong). Supervised models: mean ± SD over seeds 42 / 123 / 2026.", "",
         "## Table A - Full HOSPI G1 benchmark (Protocol A, original vocabularies)", "",
         "| ID | Method | Task training | External KB | Status | L1 Acc | L2 Acc | L2 Macro-F1 | L1 Macro-F1 | Macro Recall | Folder-macro L2 |",
         "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for b in ORDER:
        s = A.get(b)
        st = M[b]["targets"]["hospi"].get("status")
        if s is None:
            L.append(f"| {b} | {SHORT[b]} | {TRAIN.get(b, '0')} | {'Yes' if b in EXT_KB else 'No'} | {st} | - | - | - | - | - | - |")
            continue
        if "summary" in s:
            g = s["summary"]
            fm = [m.get("folder_macro_L2_acc") for m in s["seeds"].values()]
            L.append(f"| {b} | {SHORT[b]} | UFG | No | complete | {pct(g['L1_acc']['mean'], g['L1_acc']['sd'])} | {pct(g['L2_acc']['mean'], g['L2_acc']['sd'])} | "
                     f"{pct(g['L2_macro_f1']['mean'], g['L2_macro_f1']['sd'])} | {pct(g['L1_macro_f1']['mean'], g['L1_macro_f1']['sd'])} | "
                     f"{pct(g['macro_recall']['mean'], g['macro_recall']['sd'])} | {pct(float(np.mean(fm)))} |")
        else:
            L.append(f"| {b} | {SHORT[b]} | 0 | {'Yes' if b in EXT_KB else 'No'} | complete | {pct(s['L1_acc'])} | {pct(s['L2_acc'])} | {pct(s['L2_macro_f1'])} | "
                     f"{pct(s['L1_macro_f1'])} | {pct(s['macro_recall'])} | {pct(s.get('folder_macro_L2_acc'))} |")
    L += ["", "Generative answers that do not map to a type (map status) per method:", ""]
    for b in ORDER:
        s = A.get(b)
        if s and "map_status" in s and set(s["map_status"]) - {"mapped"}:
            L.append(f"- {b}: {s['map_status']}")
    L += ["", "Per-seed L2 accuracy (supervised):", ""]
    for b in ("B01", "B02", "B03", "B04"):
        if A.get(b):
            L.append(f"- {b}: " + ", ".join(f"seed {k} {pct(v)}" for k, v in A[b]["summary"]["L2_acc"]["seeds"].items()))
    # duplicates
    L += ["", "## Images, unique images and capture folders (G1, L2 accuracy)", "",
          "| ID | All images | Unique images (sha256) | Folder-macro |", "|---|---:|---:|---:|"]
    for b in ORDER:
        if res["unique"].get(b):
            u = res["unique"][b]
            L.append(f"| {b} {SHORT[b]} | {pct(u['all'])} | {pct(u['unique'])} | {pct(u['folder_macro'])} |")
    L += ["", f"Unique images: {res['n_unique']} of {len(c.ids)}. No reliable instrument-entity id exists, so images are not treated as "
          "independent instruments: inference resamples capture folders (primary), classes and near-duplicate groups (sensitivity).", ""]
    # Table C
    L += ["## Table C - Vocabulary sensitivity (Protocol B: dev_v2-seen types, HOSPI G1 L2)", "",
          f"Source-seen vocabulary = the {len(c.seen)} dev_v2-seen KB types (the supervised heads' class space; fixed from the source domain). "
          "Restriction happens before ranking (R14: both branches restricted and re-ranked, then RRF k = 60). Sensitivity analysis for "
          "six methods only, not a controlled comparison of all 17.", "",
          "| Method | Original vocabulary | Source-seen vocabulary | Difference | UFG TopCam original | UFG TopCam seen |", "|---|---:|---:|---:|---:|---:|"]
    for b in ("B05", "B06", "B12", "B13", "B14", "B15"):
        r = res["table_c"].get(b)
        if r:
            L.append(f"| {b} {SHORT[b]} | {pct(r['A'])} | {pct(r['B'])} | {pp(r['B'] - r['A'])} | {pct(r.get('ufg_A'))} | {pct(r.get('ufg_B'))} |")
        else:
            L.append(f"| {b} {SHORT[b]} | pending | | | | |")
    L += ["", "B01-B04 already predict only dev_v2-seen types (their heads); generative methods were not re-run with a restricted vocabulary.", ""]
    # Table D
    L += ["## Table D - Domain-specific results (G1 only)", "", "| Method | General Surgery L1 | General Surgery L2 | Orthopaedics L1 | Orthopaedics L2 |",
          "|---|---:|---:|---:|---:|"]
    for b in ORDER:
        d = res["table_d"].get(b)
        if d:
            L.append(f"| {b} {SHORT[b]} | {pct(d['GS']['L1'])} | {pct(d['GS']['L2'])} | {pct(d['Ortho']['L1'])} | {pct(d['Ortho']['L2'])} |")
    L += ["", f"G1 images: General Surgery {res['n_domain']['GS']}, Orthopaedics {res['n_domain']['Ortho']} (one Ortho type).", ""]
    # stats
    L += ["## Pre-registered comparisons (HOSPI G1, L2 accuracy)", "",
          "Difference = other - reference on per-image correctness (supervised: per-image mean over the 3 seeds, one value per image). "
          "95% CIs: capture-folder cluster bootstrap (primary), class and near-duplicate-group cluster bootstrap (sensitivity), "
          f"{c.cfg3['statistics']['bootstrap']['n_resamples']} resamples, seed {c.cfg3['statistics']['bootstrap']['seed']}; p: two-sided "
          "folder-level sign-flip test; Holm within each family. Not significant does not mean equivalent.", ""]
    for fam, blk in STAT.items():
        L += [f"### {fam}" + (" (incomplete: " + ", ".join(blk["missing"]) + " pending)" if blk["missing"] else ""), "",
              "| Comparison | Diff (pp) | 95% CI folder | 95% CI class | 95% CI near-dup | Gained / lost | p (sign-flip) | p Holm | L1 diff |",
              "|---|---:|---|---|---|---|---:|---:|---:|"]
        for k, v in blk["comparisons"].items():
            gl = "-" if v.get("gained") is None else f"{v['gained']} / {v['lost']}"
            L.append(f"| {k} | {pp(v['diff'])} | [{pp(v['ci_folder'][0])}, {pp(v['ci_folder'][1])}] | [{pp(v['ci_class'][0])}, {pp(v['ci_class'][1])}] | "
                     f"[{pp(v['ci_near_duplicate_group'][0])}, {pp(v['ci_near_duplicate_group'][1])}] | {gl} | {v['p_sign_flip']:.4f} | {v['p_holm']:.4f} | {pp(v['L1_diff'])} |")
        L.append("")
    # Table F
    L += ["## Table F - Efficiency", "", "Hardware, batch size and caches differ between methods; latencies are not algorithmic efficiency differences.", "",
          "| Method | Trainable parameters | Source training time (s, mean per seed) | Online latency (ms / image) | Peak GPU memory (MB) | VLM calls / image | Hardware |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for b in ORDER:
        f = EFF.get(b)
        if f:
            hw = f.get("hardware")
            hw = hw[0]["name"] if isinstance(hw, list) and hw else hw
            L.append(f"| {b} {SHORT[b]} | {f.get('trainable_params', '-')} | {f.get('source_training_seconds_mean', '-')} | {f.get('online_latency_ms', '-')} | "
                     f"{f.get('peak_gpu_memory_mb', '-')} | {f.get('vlm_calls_per_image', '-')} | {hw or '-'} |")
    L += ["", "## Runs", ""] + [f"- {b}: {res['runs'][b]}" for b in ORDER]
    Path(resolve_path(REPORTS["results"] + ".md")).write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- cross-domain report
    C = ["# HOSPI G1 - matched cross-domain analysis (phase 3)", "", f"Generated {utc_now()}.", "", f"> {unblind}", "",
         f"Shared types T_shared = HOSPI G1 types ∩ UFG-SIC test_v2 types = {len(c.shared_types)} types; UFG-SIC: {len(c.ufg_ids)} test_v2 records of "
         f"these types, TopCam image only; HOSPI: {len(c.ids)} single-instrument images. Same weights, vocabulary and scorer on both sides. "
         "Domain change = HOSPI - UFG; retention = HOSPI / UFG (undefined when UFG = 0; auxiliary only). CI: independent cluster bootstrap "
         "(UFG TopCam image, HOSPI capture folder). Macro recall over the shared types is the primary cross-domain quantity.", "",
         "## Table B - Matched cross-domain comparison (Protocol A)", "",
         "| Method | UFG single-view L2 | HOSPI L2 | Accuracy change [95% CI] | Retention | UFG Macro Recall | HOSPI Macro Recall | Macro Recall change |",
         "|---|---:|---:|---|---:|---:|---:|---:|"]
    for b in ORDER:
        r = (X.get(b) or {}).get("A")
        if not r:
            C.append(f"| {b} {SHORT[b]} | pending | | | | | | |")
            continue
        ret_s = "undefined" if r["retention"] is None else f"{r['retention']:.2f}"
        C.append(f"| {b} {SHORT[b]} | {pct(r['ufg_L2'])} | {pct(r['hospi_L2'])} | {pp(r['change'])} [{pp(r['change_ci'][0])}, {pp(r['change_ci'][1])}] | "
                 f"{ret_s} | {pct(r['ufg_macro_recall'])} | {pct(r['hospi_macro_recall'])} | "
                 f"{pp(r['macro_recall_change'])} |")
    C += ["", "## Protocol B (dev-seen vocabulary) cross-domain", "", "| Method | UFG L2 | HOSPI L2 | Change | UFG Macro Recall | HOSPI Macro Recall |",
          "|---|---:|---:|---:|---:|---:|"]
    for b in ORDER:
        r = (X.get(b) or {}).get("B")
        if r:
            C.append(f"| {b} {SHORT[b]} | {pct(r['ufg_L2'])} | {pct(r['hospi_L2'])} | {pp(r['change'])} | {pct(r['ufg_macro_recall'])} | {pct(r['hospi_macro_recall'])} |")
    C += ["", "## Supervised source-domain performance (UFG-SIC test_v2, TopCam only)", "",
          "| Method | Full test_v2 TopCam L2 (516) | Full L1 | Shared-type L2 | HOSPI L2 | Legacy dual-view control: HOSPI L2 |", "|---|---:|---:|---:|---:|---:|"]
    for b in ("B01", "B02", "B03", "B04"):
        s = SUP.get(b)
        if not s:
            C.append(f"| {b} {SHORT[b]} | pending | | | | |")
            continue
        f, sh = s["ufg_test_topcam_full"], s["ufg_shared_topcam"]
        leg = (s.get("legacy_dual_view_control") or {}).get("hospi")
        C.append(f"| {b} {SHORT[b]} | {pct(f['L2_acc']['mean'], f['L2_acc']['sd'])} | {pct(f['L1_acc']['mean'], f['L1_acc']['sd'])} | "
                 f"{pct(sh['L2_acc']['mean'], sh['L2_acc']['sd'])} | {pct(A[b]['summary']['L2_acc']['mean'], A[b]['summary']['L2_acc']['sd']) if A.get(b) else '-'} | "
                 f"{pct(leg['L2_acc']['mean'], leg['L2_acc']['sd']) if leg else 'not run'} |")
    C += ["", "Legacy control: the frozen BP1 dual-view model with the single image's feature in both slots (forward_single, 2 x f, the "
          "fixed scale of the fused feature); never a primary result.", "",
          "## Per-class domain change (L2 recall, HOSPI - UFG, pp; Protocol A)", ""]
    cols = [b for b in ORDER if (X.get(b) or {}).get("A")]
    C += ["| Type | UFG n | HOSPI n | " + " | ".join(cols) + " |", "|---|---:|---:|" + "---:|" * len(cols)]
    nu = Counter(c.gt["ufg"][s]["type"] for s in c.ufg_ids)
    nh = Counter(c.gt["hospi"][s]["type"] for s in c.ids)
    for t in c.shared_types:
        C.append(f"| {c.ename.get(t, t)} | {nu[t]} | {nh[t]} | " + " | ".join(pp(X[b]["A"]["per_class_change"][t]) for b in cols) + " |")
    Path(resolve_path(REPORTS["cross"])).write_text("\n".join(C) + "\n", encoding="utf-8")

    # ---- retrieval-recognition report
    R = ["# HOSPI G1 - retrieval-recognition analysis (phase 3)", "", f"Generated {utc_now()}.", "", f"> {unblind}", "",
         "Coverage = share of images whose GT evaluation type is among the candidates actually given to the VLM. In-candidate / "
         "out-of-candidate accuracy are conditional on a retrieval-selected subset and are not a measure of the VLM's own contribution. "
         "Correction / corruption use each method's own direct top 1 (SurgIR-V: SurgIR-R; RAR: its CLIP-kNN top 1; G2D: its CLIP top 1). "
         "Net gain = (corrected - corrupted) / N = final - direct accuracy.", ""]
    for tgt, title in (("hospi", "HOSPI G1"), ("ufg", "UFG-SIC TopCam, shared types")):
        R += [f"## Table E - {title}", "", "| Method | Direct L2 | Candidate coverage | In-candidate Acc (n) | Out-of-candidate Acc (n) | Final L2 | Corrected | Corrupted | Net gain |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for b in ("B16", "B17", "B11"):
            r = (RR["table_e"].get(tgt) or {}).get(b)
            if not r:
                R.append(f"| {SHORT[b]} | pending | | | | | | | |")
                continue
            R.append(f"| {SHORT[b]} | {pct(r['direct_L2'])} | {pct(r['coverage'])} | {pct(r['in_candidate_acc'])} ({r['correct_in']}/{r['n_in']}) | "
                     f"{pct(r['out_of_candidate_acc'])} ({r['correct_out']}/{r['n_out']}) | {pct(r['final_L2'])} | {r['corrected']} | {r['corrupted']} | {pp(r['net_gain'])} |")
        for b, r in (RR["coverage_other"].get(tgt) or {}).items():
            R.append(f"| {SHORT[b]} ({r['candidates']}) | - | {pct(r['coverage'])} | {pct(r['in_candidate_acc'])} ({r['correct_in']}/{r['n_in']}) | "
                     f"{pct(r['out_of_candidate_acc'])} ({r['correct_out']}/{r['n_out']}) | {pct(r['final_L2'])} | | | |")
        R += ["", f"### Retrieval R@k ({title}; evaluation-type level, KB-type level in the JSON)", "", "| Method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |", "|---|---:|---:|---:|---:|---:|---:|"]
        for b, blk in (RR["retrieval"].get(tgt) or {}).items():
            e = blk["eval_type"]
            R.append(f"| {b} {SHORT[b]} | " + " | ".join(pct(e.get(f"R@{k}")) for k in (1, 3, 5, 10, 20)) + f" | {pct(e.get('MRR', next((v for k, v in e.items() if k.startswith('MRR')), None)))} |")
        if "B10" in (RR["retrieval"].get(tgt) or {}):
            R.append("\nB10 stores only its top-5 types: R@10 / R@20 are not available and its MRR is truncated at rank 5.")
        cb = (RR["correction"].get(tgt) or {}).get("B11")
        if cb:
            R += ["", f"### SurgIR-V vs SurgIR-R ({title})", "", "| Direct retrieval | VLM correct | VLM incorrect |", "|---|---:|---:|",
                  f"| Correct | Retained {cb['retained']} | Corrupted {cb['corrupted']} |", f"| Incorrect | Corrected {cb['corrected']} | Unresolved {cb['unresolved']} |", "",
                  f"Correction rate {pct(cb['correction_rate'])}, corruption rate {pct(cb['corruption_rate'])}, net VLM gain {pp(cb['net_gain'])} "
                  f"(check final - direct: {cb['net_gain_check']}); candidate lists differing from the frozen R14 top 5: {cb['candidate_mismatch_with_B15_top5']}.",
                  f"Position of the SurgIR-V answer in its candidate list (evaluation types): {cb['chosen_candidate_rank']}.", "",
                  "| Group | n | Direct | Final | Corrected | Corrupted | Net gain |", "|---|---:|---:|---:|---:|---:|---:|"]
            for name, groups in cb["by"].items():
                for g, v in groups.items():
                    R.append(f"| {name}: {g} | {v['n']} | {pct(v['direct_acc'])} | {pct(v['final_acc'])} | {v['corrected']} | {v['corrupted']} | {pp(v['net_gain'])} |")
        g = RR["g2d"].get(tgt)
        if g:
            R += ["", f"### G2D routing ({title})", "", f"- routes {g['routes']} (direct-route ratio {pct(g['direct_route_ratio'])}); projection stages {g['projection_stages']}",
                  f"- top-1 probability percentiles 5/25/50/75/95: {g['top1_prob']}; full-distribution entropy: {g['entropy']}", f"- adaptive K: {g['K']}; VLM calls {g['vlm_calls']}"]
        R.append("")
    Path(resolve_path(REPORTS["rr"])).write_text("\n".join(R) + "\n", encoding="utf-8")

    # ---- CSV
    with open(resolve_path(REPORTS["results"] + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "method", "status", "n", "L1_acc", "L1_sd", "L2_acc", "L2_sd", "L2_macro_f1", "L1_macro_f1", "macro_recall",
                    "ufg_shared_L2", "domain_change", "retention", "macro_recall_change"])
        for b in ORDER:
            s, x = A.get(b), (X.get(b) or {}).get("A") or {}
            if s is None:
                w.writerow([b, SHORT[b], M[b]["targets"]["hospi"].get("status")] + [""] * 12)
                continue
            if "summary" in s:
                g = s["summary"]
                vals = [g["L1_acc"]["mean"], g["L1_acc"]["sd"], g["L2_acc"]["mean"], g["L2_acc"]["sd"], g["L2_macro_f1"]["mean"], g["L1_macro_f1"]["mean"],
                        g["macro_recall"]["mean"]]
            else:
                vals = [s["L1_acc"], None, s["L2_acc"], None, s["L2_macro_f1"], s["L1_macro_f1"], s["macro_recall"]]
            w.writerow([b, SHORT[b], "complete", len(c.ids)] + vals + [x.get("ufg_L2"), x.get("change"), x.get("retention"), x.get("macro_recall_change")])


def thumb(path: Path, size: int = 170) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cases_page(c: Ctx, M: dict, root: Path, per_cat: int) -> dict:
    ids, gt = c.ids, c.gt["hospi"]
    ok = {}
    for b in ORDER:
        corr = correctness(c, M[b], "hospi", ids)
        if corr is not None:
            ok[b] = dict(zip(ids, corr))
    sup = [b for b in ("B01", "B02", "B03", "B04") if b in ok]
    sup_ok = {s: float(np.mean([ok[b][s] for b in sup])) for s in ids} if sup else {}
    fam_ok = {s: PE.correct(M["B11"]["targets"]["hospi"]["pred"][s], gt[s], "L1") for s in ids} if "B11" in ok else {}
    ufg_rec = {}
    for b in sup:
        t = M[b]["targets"]["ufg"]
        if t.get("status") == "complete":
            for ty in c.shared_types:
                v = [np.mean([PE.correct(p[s], c.gt["ufg"][s]) for s in c.ufg_ids if c.gt["ufg"][s]["type"] == ty]) for p in t["seed_pred"].values()]
                ufg_rec.setdefault(ty, []).append(float(np.mean(v)))
    ufg_rec = {t: float(np.mean(v)) for t, v in ufg_rec.items()}
    have = lambda *bs: all(b in ok for b in bs)  # noqa: E731
    cats = {
        "1 supervised correct, SurgIR-V wrong": [s for s in ids if sup and have("B11") and sup_ok[s] >= 0.5 and not ok["B11"][s]],
        "2 SurgIR-V correct, supervised wrong": [s for s in ids if sup and have("B11") and sup_ok[s] < 0.5 and ok["B11"][s]],
        "3 I2I wrong, I2T correct": [s for s in ids if not ok["B13"][s] and ok["B14"][s]],
        "4 I2T wrong, R14 correct": [s for s in ids if not ok["B14"][s] and ok["B15"][s]],
        "5 I2T correct, R14 wrong": [s for s in ids if ok["B14"][s] and not ok["B15"][s]],
        "6 R14 correct, VLM changed it to wrong": [s for s in ids if have("B11") and ok["B15"][s] and not ok["B11"][s]],
        "7 R14 wrong, VLM corrected": [s for s in ids if have("B11") and not ok["B15"][s] and ok["B11"][s]],
        "8 same-family fine-grained confusion (SurgIR-V: L1 right, L2 wrong)": [s for s in ids if have("B11") and fam_ok[s] and not ok["B11"][s]],
        "9 supervised cross-domain failure (all supervised models wrong; type recalled >= 80% on UFG TopCam)":
            [s for s in ids if sup and sup_ok[s] == 0 and ufg_rec.get(gt[s]["type"], 0) >= 0.8],
    }
    counts = {k: len(v) for k, v in cats.items()}
    if root is None:
        return counts
    show = [b for b in ("B02", "B04", "B05", "B07", "B11", "B13", "B14", "B15", "B16", "B17") if b in ok]

    def label(b, s):
        t = M[b]["targets"]["hospi"]
        if "seed_pred" in t:
            p = Counter(v[s]["pred_type"] for v in t["seed_pred"].values()).most_common(1)[0][0]
        else:
            p = t["pred"][s]["pred_type"]
        return c.ename.get(p, p or "(none)")
    H_ = ["<!doctype html><meta charset='utf-8'><title>HOSPI G1 phase-3 cases (local)</title>",
          "<style>body{font:13px sans-serif;margin:20px}td{vertical-align:top;padding:4px;border-bottom:1px solid #ddd}.ok{color:#176a2c}.no{color:#a11}</style>",
          "<h1>HOSPI G1 phase-3 cases</h1><p>Local only: embeds HOSPI images. Observed facts only (predictions vs GT); explanations are not "
          "generated here and must be labelled as possible explanation or unverified hypothesis when written up. Cases never change a model.</p>"]
    import random
    rng = random.Random(0)
    for k, v in cats.items():
        pick = sorted(rng.sample(v, min(per_cat, len(v))))
        H_.append(f"<h2>{html.escape(k)} ({len(v)})</h2><table>")
        for s in pick:
            r = c.rows[s]
            cells = "".join(f"<div class='{'ok' if ok[b][s] >= 0.5 else 'no'}'>{b} {html.escape(label(b, s))}</div>" for b in show)
            top5 = ", ".join(c.names.get(t, t) for t in M["B15"]["targets"]["hospi"]["rankings"][s][:5])
            H_.append(f"<tr><td><img src='{thumb(root / r['image_path'])}'></td><td><b>{html.escape(s)}</b><br>GT: {html.escape(c.ename.get(gt[s]['type'], gt[s]['type']))} "
                      f"({html.escape(gt[s]['L1'])})<br>folder {html.escape(c.folder[s])}<br>R14 top 5: {html.escape(top5)}</td><td>{cells}</td></tr>")
        H_.append("</table>")
    Path(resolve_path(REPORTS["cases"])).write_text("\n".join(H_), encoding="utf-8")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=PHASE3)
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT"))
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--cases-per-category", type=int, default=12)
    ap.add_argument("--results-root", default="results", help="where the phase-3 runs are (default results/)")
    ap.add_argument("--report-dir", help="dry runs only: write the reports here instead of reports/")
    ap.add_argument("--allow-mock", action="store_true", help="dry runs only: accept mock-backend runs (never for reported results)")
    a = ap.parse_args()
    OPT.update(results=resolve_path(a.results_root), allow_mock=a.allow_mock)
    if a.report_dir:
        for k, v in REPORTS.items():
            REPORTS[k] = str(Path(a.report_dir) / Path(v).name)
    elif a.allow_mock:
        raise SystemExit("--allow-mock needs --report-dir: mock runs never reach reports/")
    c = Ctx(a)
    M = collect(c)
    res = {"created_at": utc_now(), "version": PE.VERSION, "partially_unblinded": True, "n_hospi": len(c.ids), "n_ufg_shared": len(c.ufg_ids),
           "shared_types": c.shared_types, "seen_vocabulary": len(c.seen), "ufg_gt_l1_mismatch": c.l1_mismatch,
           "inputs_manifest_sha256": sha256_file(c.inputs / "phase3_inputs.json")}
    res["status"] = {b: {t: M[b]["targets"][t].get("status") for t in TARGETS} for b in ORDER}
    res["runs"] = {b: {t: (M[b]["targets"][t].get("run") or M[b]["targets"][t].get("runs") or M[b]["targets"][t].get("source")) for t in TARGETS} for b in ORDER}
    res["table_a"] = {b: s for b in ORDER if (s := score_target(c, M[b], "hospi", c.ids)) is not None}
    uniq = E.unique_ids([c.rows[s] for s in c.ids])
    res["n_unique"] = len(uniq)
    res["unique"] = {}
    for b in ORDER:
        corr = correctness(c, M[b], "hospi", c.ids)
        if corr is None:
            continue
        cm = dict(zip(c.ids, corr))
        per = defaultdict(list)
        for s in c.ids:
            per[c.folder[s]].append(cm[s])
        res["unique"][b] = {"all": float(np.mean(corr)), "unique": float(np.mean([cm[s] for s in uniq])),
                            "folder_macro": float(np.mean([np.mean(v) for v in per.values()]))}
    res["table_c"] = {}
    for b in ("B05", "B06", "B12", "B13", "B14", "B15"):
        ca, cb = correctness(c, M[b], "hospi", c.ids), correctness(c, M[b], "hospi", c.ids, key="pred_seen")
        if ca is None or cb is None:
            continue
        r = {"A": float(np.mean(ca)), "B": float(np.mean(cb))}
        ua, ub = correctness(c, M[b], "ufg", c.ufg_ids), correctness(c, M[b], "ufg", c.ufg_ids, key="pred_seen")
        if ua is not None and ub is not None:
            r.update(ufg_A=float(np.mean(ua)), ufg_B=float(np.mean(ub)))
        res["table_c"][b] = r
    gs = [s for s in c.ids if c.rows[s]["speciality"] == "General_Surgery"]
    orth = [s for s in c.ids if c.rows[s]["speciality"] == "Orthopaedics"]
    res["n_domain"] = {"GS": len(gs), "Ortho": len(orth)}
    res["table_d"] = {}
    for b in ORDER:
        if correctness(c, M[b], "hospi", c.ids) is None:
            continue
        res["table_d"][b] = {k: {lv: float(np.mean(correctness(c, M[b], "hospi", ids, lv))) if ids else None for lv in ("L1", "L2")}
                             for k, ids in (("GS", gs), ("Ortho", orth))}
    res["supervised_source"] = supervised_source(c, M)
    res["cross_domain"] = cross_domain(c, M)
    res["rr"] = retrieval_recognition(c, M)
    res["statistics"] = statistics(c, M)
    res["efficiency"] = efficiency(c, M)
    root = None if a.no_html else resolve_path(a.dataset_root or c.hproto["dataset"]["root"])
    res["case_counts"] = cases_page(c, M, root, a.cases_per_category)
    write_reports(c, M, res, a)
    write_json(resolve_path(REPORTS["results"] + ".json"), json.loads(json.dumps(res, default=str)))
    print(json.dumps({"status": res["status"], "L2": {b: (v.get("L2_acc")) for b, v in res["table_a"].items()}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
