#!/usr/bin/env python3
"""HOSPI G3 benchmark evaluator (docs/hospi_g3_benchmark_protocol.md sections 7-11). The only script that reads G3 GT.

  python scripts/eval_hospi_g3_benchmark.py                          # every method whose outputs exist
  python scripts/eval_hospi_g3_benchmark.py --cases-per-category 8   # case page size (--no-cases skips it)

Inputs
* Mac retrieval methods B12-B15, B18-B22: retrieval/hospi_g3/Bxx/rankings.jsonl.
* Server methods under the results root (default results/): B01-B04 (HOSPI_G3_supervised, 3 seeds), B05 / B06 and
  B16 / B17 (HOSPI_G3_Bxx/hospi_g3/<run>), B07-B11 (HOSPI_G3_Bxx/<backend>/<model>/<run>). A run is used only if it
  completed, is not a smoke or mock run, covers all 5,531 images and records the hashes of the local G3 package
  (g3_inputs.json, protocol, sample list or benchmark question set, overlay); otherwise the evaluation stops (protocol
  section 12). Missing methods are reported as '-' (not run); structurally inapplicable cells as N/A.
Scoring (protocol section 7)
* GT: pool row -> G3 type (g3_target_types.jsonl), L1 = HOSPI canonical L1 (checked against the G3 benchmark L1).
* Closed-set predictions (base KB types or g3: ids) are read as evaluation types; base types take the frozen evaluator
  L1 (bp1 taxonomy), G3 types their benchmark L1, exactly as in phase 3.
* Generative answers (B07-B11): the frozen unified_type_v1 mapping (configs/answer_aliases.json + bp1 name index) with
  only the canonical names and verified aliases of the 31 G3 types added (g3_vocabulary.json). A form shared with an
  existing type would become ambiguous (none is: recorded under generative_mapping). Family-level answers stay unmapped.
* Protocol B (112 indexed types): B05 / B06 take the first indexed type of their stored 125-name ranking; B12-B15 already
  rank the 112 types (identical to protocol A). Generative methods are not re-run ('-'); B01-B04 are N/A.
* Supervised B01-B04: every metric is the mean over the 3 seeds (all seeds reported); per-image correctness for the
  statistics is the seed mean.
Outputs: reports/hospi_g3_eval.json, reports/hospi_g3_tables.md, reports/hospi_g3_cases.html (all local, ignored by
git), ../reports/hospi_g3_results.csv (aggregated).
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.dataset import hospi_taxonomy as ht  # noqa: E402
from surgir_bench.evaluation.normalization import l2_canonical, load_aliases  # noqa: E402
from surgir_bench.evaluation.paired import paired_bootstrap  # noqa: E402
from surgir_bench.hospi import phase3_eval as PE  # noqa: E402

VERSION = "hospi_g3_eval_v2"
HPROTO = "configs/hospi_external/protocol.yaml"
BP1 = "configs/benchmark_phase1/protocol.yaml"
CFG = "configs/hospi_external/benchmark_g3/g3.yaml"
PROTOCOL = BENCH / "docs" / "hospi_g3_benchmark_protocol.md"
RET = "retrieval/hospi_g3"
NB, SEED = 10000, 0
SEEDS = (42, 123, 2026)
NAMES = {"B01": "EfficientNet-B7 LP", "B02": "EfficientNet-B7 FT", "B03": "ViT-B/16 LP", "B04": "ViT-B/16 FT", "B05": "CLIP Zero-shot",
         "B06": "SigLIP2 Zero-shot", "B07": "Qwen3.5-9B Zero-shot", "B08": "qwen4-max Zero-shot", "B09": "Text RAG", "B10": "FineG-RAG (Adapted)",
         "B11": "SurgIR-V", "B12": "DINOv2 Retrieval", "B13": "SigLIP2 I2I", "B14": "SigLIP2 I2T (LLM Clean)", "B15": "SurgIR-R (LLM Clean)",
         "B16": "RAR (Adapted)", "B17": "G2D (Adapted)", "B18": "Name + Alias RRF", "B19": "Disc. attr. + Top-3 I2T (A07)",
         "B20": "Disc. attr. + Top-3 RRF (F-A07)", "B21": "SurgIR-R (Rules Clean)", "B22": "SigLIP2 I2T (Rules Clean)"}
ORDER = [f"B{i:02d}" for i in range(1, 23)]
SUP = ("B01", "B02", "B03", "B04")
ZS = ("B05", "B06")
RUNNER = ("B07", "B08", "B09", "B10", "B11")
OWN = ("B16", "B17")
RETRIEVAL = ("B12", "B13", "B14", "B15", "B18", "B19", "B20", "B21", "B22")
PROTO_B = ("B05", "B06", "B12", "B13", "B14", "B15")
TRAIN = {b: ("UFG" if b in SUP else "0") for b in NAMES}
EXT_KB = {b: ("No" if b in ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B17") else "Yes") for b in NAMES}
FAMILIES = {"knowledge_vs_names": [("B15", "B06"), ("B18", "B06"), ("B20", "B06")],
            "llm_vs_rules": [("B15", "B21"), ("B14", "B22")],
            "phase8_transfer": [("B19", "B14"), ("B20", "B15"), ("B18", "B15")],
            "complementarity": [("B15", "B13"), ("B15", "B14")],
            "vlm": [("B11", "B15")],
            "baselines": [("B15", "B12"), ("B15", "B05"), ("B11", "B07"), ("B11", "B09"), ("B11", "B10"), ("B11", "B16"), ("B11", "B17")]}
SUMMARY_KEYS = ("L1_acc", "L2_acc", "L1_macro_f1", "L2_macro_f1", "macro_recall", "folder_macro_L2_acc")


class Ctx:
    def __init__(self, results: Path):
        self.results = results
        hp = load_yaml(resolve_path(HPROTO))
        man_dir = resolve_path(hp["outputs"]["manifests"])
        fr = read_json(man_dir / "hospi_freeze.json")
        self.tax = T.load(resolve_path(hp["taxonomy"]["frozen_taxonomy"]), fr["inputs"]["frozen_taxonomy"]["sha256"])
        self.l1map = ht.eval_l1_map(self.tax, load_yaml(resolve_path(hp["taxonomy"]["mapping_table"])))
        pool = read_jsonl(BENCH / "data" / "manifests" / "hospi_g3_pool.jsonl")
        am = read_json(BENCH / "configs" / "hospi_external" / "amendment_g3_single_instrument.json")
        drop = {x["sample_id"] for x in am["excluded"]}
        self.rows = {r["sample_id"]: r for r in pool if r["sample_id"] not in drop}
        inf = read_jsonl(resolve_path(RET) / "inputs" / "hospi_g3_inference.jsonl")
        self.ids = [r["sample_id"] for r in inf]
        if sorted(self.ids) != sorted(self.rows) or len(self.ids) != 5531:
            raise SystemExit("the inference manifest differs from the frozen G3 test set")
        targets = read_jsonl(ROOT / "data" / "manifests" / "g3_target_types.jsonl")
        self.h2g = {t["hospi_canonical_type_id"]: t["proposed_type_id"] for t in targets}
        self.g3_l1 = {t["proposed_type_id"]: t["benchmark_l1"] for t in targets}
        self.g3_name = {t["proposed_type_id"]: t["canonical_type_name"] for t in targets}
        man = read_json(BENCH / "knowledge" / "g3_llm_clean_v1" / "kb_extension_manifest.json")
        self.formal, self.cov_status = set(man["formal_types"]), man["coverage_status"]
        self.gt = {}
        for s in self.ids:
            r = self.rows[s]
            g = self.h2g[r["canonical_type_id"]]
            if self.g3_l1[g] != r["canonical_l1"]:
                raise SystemExit(f"{s}: GT L1 {r['canonical_l1']} differs from the G3 benchmark L1 {self.g3_l1[g]}")
            self.gt[s] = {"type": g, "L1": r["canonical_l1"]}
        self.folder = {s: self.rows[s]["collection_group_id"] for s in self.ids}
        self.neardup = {s: self.rows[s].get("near_duplicate_group_id") or s for s in self.ids}
        self.spec = {s: self.rows[s]["speciality"] for s in self.ids}
        cov = [s for s in self.ids if self.gt[s]["type"] in self.formal]
        self.pops = {"G3-All": self.ids, "G3-Covered": cov, "Uncovered": [s for s in self.ids if self.gt[s]["type"] not in self.formal],
                     "General Surgery": [s for s in self.ids if self.spec[s] == "General_Surgery"],
                     "Orthopaedics": [s for s in self.ids if self.spec[s] == "Orthopaedics"]}
        # ---- the G3 package every server run must have used (hashes)
        self.cfg = load_yaml(resolve_path(CFG))
        self.inputs = resolve_path(self.cfg["inputs"]["root"])
        pin_path = self.inputs / "g3_inputs.json"
        pin = read_json(pin_path)
        for rel, sha in pin["files"].items():
            if sha256_file(self.inputs / rel) != sha:
                raise SystemExit(f"G3 input {rel} changed after it was built")
        self.protocol_sha = sha256_file(PROTOCOL)
        if (pin.get("protocol") or {}).get("sha256") not in (None, self.protocol_sha):
            raise SystemExit("g3_inputs.json records another protocol version than docs/hospi_g3_benchmark_protocol.md")
        self.pin = {"path": rel_to_bench(pin_path), "sha256": sha256_file(pin_path)}
        self.sample_list_sha = sha256_file(self.inputs / "hospi_g3.json")
        if sorted(read_json(self.inputs / "hospi_g3.json")["sample_ids"]) != sorted(self.ids):
            raise SystemExit("data/hospi/g3/hospi_g3.json differs from the frozen G3 test set")
        self.bench_hash = read_json(self.inputs / "benchmark_g3" / "benchmark_manifest.json")["content_hash"]
        bp1 = load_yaml(resolve_path(BP1))
        if self.tax["sha256"] != bp1["taxonomy"]["sha256"]:
            raise SystemExit("the HOSPI frozen taxonomy is not the bp1 taxonomy")
        self.al = load_aliases(resolve_path(bp1["evaluation"]["aliases"]))
        voc_path = self.inputs / "g3_vocabulary.json"
        self.voc = read_json(voc_path)
        self.vocabulary = {"path": rel_to_bench(voc_path), "sha256": sha256_file(voc_path)}
        g3_indexed = {t["type_id"] for t in self.voc["types"] if t["indexed"]}
        if g3_indexed != self.formal:
            raise SystemExit("g3_vocabulary.json indexed types differ from the LLM Clean formal types")
        self.indexed = {t["type_id"] for t in self.tax["types"]} | g3_indexed
        if len(self.indexed) != 112:
            raise SystemExit(f"{len(self.indexed)} indexed types, expected 112")
        # ---- generative mapping: frozen name index + G3 canonical names and verified aliases only
        forms = defaultdict(set)
        for t in self.voc["types"]:
            for n in [t["canonical_name"], *t["verified_aliases"]]:
                f = l2_canonical(n, self.al)
                if f:
                    forms[f].add(t["type_id"])
        idx, coll = dict(self.tax["name_index"]), []
        for f, ts in sorted(forms.items()):
            if f in idx or len(ts) > 1:
                coll.append({"form": f, "g3_types": sorted(ts), "base": idx.get(f)})
                idx[f] = T.AMBIGUOUS
            else:
                idx[f] = next(iter(ts))
        self.tax_gen = {**self.tax, "name_index": idx}
        self.name_ext = {"aliases_version": self.al.version, "aliases_sha256": self.al.sha256, "base_forms": len(self.tax["name_index"]),
                         "g3_forms_added": len(forms), "collisions": coll,
                         "rule": "G3 canonical names + verified aliases (g3_vocabulary.json) added to the frozen bp1 name index; "
                                 "a form shared with another type is ambiguous"}

    def pred_of(self, t: str | None) -> dict:
        if t is None:
            return {"pred_type": None, "pred_L1": None, "map_status": "none"}
        if t.startswith("g3:"):
            return {"pred_type": t, "pred_L1": self.g3_l1.get(t), "map_status": "mapped"}
        return PE.with_eval_l1(U.classifier_prediction(t, self.tax), self.l1map)

    def gen_pred(self, row: dict | None) -> dict:
        p = U.generative_prediction(row, self.tax_gen, self.al)
        t = p.get("pred_type")
        p["pred_L1"] = (self.g3_l1.get(t) if t.startswith("g3:") else self.l1map.get(t)) if t else None
        return p

    def eval_type(self, t: str) -> str:
        return t if t.startswith("g3:") else self.tax["eval_type"].get(t, t)

    def type_name(self, t: str | None) -> str:
        if not t:
            return "-"
        return self.g3_name.get(t) or self.tax["type_name"].get(t) or t


# ----------------------------------------------------------------------------------------------- run loading
def _stop(d: Path, why: str) -> None:
    raise SystemExit(f"{rel_to_bench(d)}: {why} (protocol section 12: the run does not match the local G3 package)")


def _check_own(c: Ctx, d: Path, meta: dict) -> None:
    if (meta.get("g3_inputs") or {}).get("sha256") != c.pin["sha256"]:
        _stop(d, "g3_inputs.json hash differs")
    if (meta.get("protocol") or {}).get("sha256") != c.protocol_sha:
        _stop(d, "protocol hash differs")
    if (meta.get("sample_list") or {}).get("sha256") != c.sample_list_sha:
        _stop(d, "sample list hash differs")
    if (meta.get("vocabulary") or {}).get("sha256") not in (None, c.vocabulary["sha256"]):
        _stop(d, "vocabulary hash differs")
    if meta.get("ground_truth_read") is not False:
        _stop(d, "the run does not record ground_truth_read = false")


def own_run(c: Ctx, pattern: str) -> tuple[Path, dict, dict] | None:
    """Latest completed, non-smoke run under results/<pattern> covering every G3 image."""
    best = None
    for p in sorted(c.results.glob(pattern + "/metadata.json")):
        meta = read_json(p)
        if meta.get("status") != "completed" or meta.get("smoke"):
            continue
        _check_own(c, p.parent, meta)
        rows = {r["sample_id"]: r for r in read_jsonl(p.parent / "predictions.jsonl")}
        if all(s in rows for s in c.ids):
            best = (p.parent, meta, rows)
    return best


def runner_run(c: Ctx, b: str) -> tuple[Path, dict, dict] | None:
    best = None
    for p in sorted(c.results.glob(f"HOSPI_G3_{b}/*/*/*/experiment_metadata.json")):
        meta = read_json(p)
        if meta.get("status") != "completed" or (meta.get("model") or {}).get("backend") == "mock":
            continue
        rows = {r["sample_id"]: r for r in read_jsonl(p.parent / "predictions.jsonl", tolerant=True)}
        if not all(s in rows for s in c.ids):
            continue
        if (meta.get("benchmark") or {}).get("content_hash") != c.bench_hash:
            _stop(p.parent, "G3 question-set content hash differs")
        if meta.get("input_mode") != "single_view":
            _stop(p.parent, f"input mode {meta.get('input_mode')}")
        for ov in meta.get("config_overlays") or []:
            if sha256_file(resolve_path(ov["path"])) != ov["sha256"]:
                _stop(p.parent, f"overlay {ov['path']} changed")
        best = (p.parent, meta, rows)
    return best


def file_info(p: Path) -> dict:
    return {"path": rel_to_bench(p), "sha256": sha256_file(p)}


def collect(c: Ctx) -> dict:
    M = {}
    for b in RETRIEVAL:
        p = resolve_path(RET) / b / "rankings.jsonl"
        if p.exists():
            rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
            M[b] = {"kind": "retrieval", "rank": rk, "pred": {s: c.pred_of(rk[s][0]) for s in c.ids}, "files": [file_info(p)]}
    for b in SUP:
        seeds = {}
        for p in sorted(c.results.glob(f"HOSPI_G3_supervised/HOSPI_G3_{b}/hospi_g3/*/metadata.json")):
            meta = read_json(p)
            if meta.get("status") != "completed" or meta.get("smoke"):
                continue
            _check_own(c, p.parent, meta)
            if meta.get("retraining") or meta.get("hospi_used_for_training_or_selection"):
                _stop(p.parent, "supervised run trained or selected on HOSPI")
            rows = {r["sample_id"]: r for r in read_jsonl(p.parent / "predictions.jsonl")}
            if all(s in rows for s in c.ids):
                seeds[meta["seed"]] = (p.parent, meta, rows)
        if set(seeds) == set(SEEDS):
            M[b] = {"kind": "supervised", "seed_pred": {sd: {s: c.pred_of(v[2][s]["pred_type"]) for s in c.ids} for sd, v in sorted(seeds.items())},
                    "seed_rows": {sd: v[2] for sd, v in sorted(seeds.items())}, "meta": {sd: v[1] for sd, v in sorted(seeds.items())},
                    "files": [file_info(v[0] / "predictions.jsonl") for _, v in sorted(seeds.items())]}
        elif seeds:
            print(f"{b}: only seeds {sorted(seeds)} complete - not scored")
    for b in ZS + OWN:
        got = own_run(c, f"HOSPI_G3_{b}/hospi_g3/*")
        if not got:
            continue
        d, meta, rows = got
        M[b] = {"kind": "zeroshot" if b in ZS else "own", "rows": rows, "meta": meta, "files": [file_info(d / "predictions.jsonl")],
                "pred": {s: c.pred_of(rows[s].get("pred_type")) for s in c.ids}}
        if b in ZS:
            rk = {s: [t for t, _ in rows[s]["topk"]] for s in c.ids}
            if any(len(v) != 125 for v in rk.values()):
                _stop(d, "a stored ranking does not hold all 125 names")
            M[b]["rank"] = rk
            M[b]["rank_B"] = {s: [t for t in rk[s] if t in c.indexed] for s in c.ids}
            M[b]["pred_B"] = {s: c.pred_of(M[b]["rank_B"][s][0]) for s in c.ids}
    for b in RUNNER:
        got = runner_run(c, b)
        if not got:
            continue
        d, meta, rows = got
        M[b] = {"kind": "generative", "rows": rows, "meta": meta, "files": [file_info(d / "predictions.jsonl")],
                "pred": {s: c.gen_pred(rows[s]) for s in c.ids}}
    for b in ("B12", "B13", "B14", "B15"):
        if b in M:
            if any(t not in c.indexed for s in c.ids for t in M[b]["rank"][s]):
                raise SystemExit(f"{b}: ranking outside the 112 indexed types")
            M[b]["pred_B"], M[b]["rank_B"] = M[b]["pred"], M[b]["rank"]
    return M


# ----------------------------------------------------------------------------------------------- scoring
def retrieval_metrics(c: Ctx, rk: dict, ids: list[str], ks=(1, 3, 5, 10, 20)) -> dict:
    ranks = []
    for s in ids:
        seen = []
        for t in (c.eval_type(x) for x in rk[s] if x):      # evaluation-type ranking (merged types count once)
            if t not in seen:
                seen.append(t)
        ranks.append(seen.index(c.gt[s]["type"]) + 1 if c.gt[s]["type"] in seen else None)
    depth = min(len(rk[s]) for s in ids)
    out = {f"R@{k}": round(float(np.mean([r is not None and r <= k for r in ranks])), 6) for k in ks if k <= depth}
    out["MRR" if depth >= 94 else f"MRR@{depth}"] = round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 6)
    out["candidate_coverage"] = round(float(np.mean([r is not None for r in ranks])), 6)
    return out


def population(c: Ctx, m: dict, ids: list[str], key: str = "pred") -> dict:
    if m["kind"] == "supervised":
        per = {}
        for sd, p in m["seed_pred"].items():
            q = PE.population(p, c.gt, ids, c.folder)
            per[sd] = {k: q.get(k) for k in (*SUMMARY_KEYS, "map_status")}
        summ = PE.seed_summary(per, keys=SUMMARY_KEYS)
        return {"n": len(ids), **{k: v["mean"] for k, v in summ.items()}, "sd": {k: v["sd"] for k, v in summ.items()},
                "seeds": {str(sd): {k: v.get(k) for k in SUMMARY_KEYS} for sd, v in per.items()}, "map_status": per[SEEDS[0]]["map_status"],
                "n_folders": len({c.folder[s] for s in ids}), "aggregation": "mean of 3 seeds (42, 123, 2026)"}
    p = PE.population(m[key], c.gt, ids, c.folder)
    p.pop("per_family", None)
    return p


def correctness(c: Ctx, m: dict, ids: list[str], key: str = "pred") -> list[float]:
    if m["kind"] == "supervised":
        return PE.seed_mean_correct(m["seed_pred"], c.gt, ids)
    return [float(PE.correct(m[key][s], c.gt[s])) for s in ids]


def ok(c: Ctx, M: dict, b: str, s: str) -> bool:
    return b in M and "pred" in M[b] and PE.correct(M[b]["pred"][s], c.gt[s])


def statistics(c: Ctx, M: dict) -> dict:
    stats = {}
    for pop in ("G3-All", "G3-Covered"):
        ids = c.pops[pop]
        folders, classes = [c.folder[s] for s in ids], [c.gt[s]["type"] for s in ids]
        fams = {}
        for fam, pairs in FAMILIES.items():
            block, missing = {}, []
            for oth, ref in pairs:
                if oth not in M or ref not in M:
                    missing.append(f"{oth} - {ref}")
                    continue
                a, b = correctness(c, M[ref], ids), correctness(c, M[oth], ids)
                r = PE.paired(a, b, folders, classes, NB, SEED)
                nd = paired_bootstrap(a, b, [c.neardup[s] for s in ids], n_resamples=NB, seed=SEED)
                r["ci_near_duplicate_group"] = [nd["ci_low"], nd["ci_high"]]
                block[f"{oth} - {ref}"] = r
            if block:
                adj = U.holm({k: v["p_sign_flip"] for k, v in block.items()})
                for k in block:
                    block[k]["p_holm"] = adj[k]
            fams[fam] = {"comparisons": block, "missing": missing, "family_complete": not missing}
        stats[pop] = fams
    return stats


def ev_list(c: Ctx, types: list) -> list[str]:
    out = []
    for t in types:
        if t and c.eval_type(t) not in out:
            out.append(c.eval_type(t))
    return out


def kb_text_type(doc_type: str | None) -> str | None:
    """Text-KB card ids as type ids: 'type.g3_x' -> 'g3:x' (G3 cards), 'type.x' -> 'type:x'."""
    if not doc_type or not doc_type.startswith("type."):
        return doc_type
    rest = doc_type.split(".", 1)[1]
    return "g3:" + rest[3:] if rest.startswith("g3_") else "type:" + rest


def retrieval_recognition(c: Ctx, M: dict) -> dict:
    """Table C: candidates given to the VLM, accuracy inside / outside them, corrections against the generator's top 1."""
    out = {"retrieval_stage": {}, "table_c": {}, "correction": {}, "coverage_other": {}, "g2d": {}}
    ids, gt = c.ids, c.gt

    def groups(direct, final, extra=None):
        keyfns = {"gt_rank_in_B15": lambda s: PE.rank_bucket(extra[s]) if extra else None,
                  "knowledge_coverage": lambda s: "G3-Covered" if gt[s]["type"] in c.formal else "Uncovered",
                  "speciality": lambda s: "General Surgery" if c.spec[s] == "General_Surgery" else "Orthopaedics",
                  "L1": lambda s: gt[s]["L1"]}
        by = {}
        for name, fn in keyfns.items():
            if name == "gt_rank_in_B15" and not extra:
                continue
            g = defaultdict(list)
            for i, s in enumerate(ids):
                g[fn(s)].append(i)
            by[name] = {k: PE.correction([direct[i] for i in ix], [final[i] for i in ix]) for k, ix in sorted(g.items())}
        return by

    def table_row(corr, final, cov, what):
        return {"direct_L2": corr["direct_acc"], **PE.candidate_split(final, cov), "final_L2": corr["final_acc"], "corrected": corr["corrected"],
                "corrupted": corr["corrupted"], "net": corr["corrected"] - corr["corrupted"], "net_gain": corr["net_gain"],
                "correction_rate": corr["correction_rate"], "corruption_rate": corr["corruption_rate"], "candidates": what}

    if "B11" in M and "B15" in M:
        rows, b15 = M["B11"]["rows"], M["B15"]["rank"]
        cand = {s: (rows[s].get("candidates") or {}).get("types") or [] for s in ids}
        direct = [PE.correct(M["B15"]["pred"][s], gt[s]) for s in ids]
        final = [PE.correct(M["B11"]["pred"][s], gt[s]) for s in ids]
        cov = [gt[s]["type"] in ev_list(c, cand[s]) for s in ids]
        corr = PE.correction(direct, final)
        corr["candidate_mismatch_with_B15_top5"] = sum(cand[s] != b15[s][:5] for s in ids)
        chosen = []
        for s in ids:
            p = M["B11"]["pred"][s].get("pred_type")
            seq = ev_list(c, cand[s])
            chosen.append(seq.index(p) + 1 if p in seq else ("no type (unmapped / unknown / invalid)" if p is None else "outside the candidates"))
        corr["chosen_candidate_rank"] = {str(k): v for k, v in sorted(Counter(chosen).items(), key=lambda x: (isinstance(x[0], str), str(x[0])))}
        rank15 = {s: (ev_list(c, b15[s]).index(gt[s]["type"]) + 1 if gt[s]["type"] in ev_list(c, b15[s]) else None) for s in ids}
        corr["by"] = groups(direct, final, rank15)
        out["correction"]["B11"] = corr
        out["table_c"]["B11"] = table_row(corr, final, cov, "B15 SurgIR-R (R14, LLM Clean) top 5")
    if "B16" in M:
        rows = M["B16"]["rows"]
        out["retrieval_stage"]["B16"] = retrieval_metrics(c, {s: rows[s]["retrieval"]["type_ranking"] for s in ids}, ids)
        direct = [PE.correct(c.pred_of(rows[s]["retrieval"]["top1"]), gt[s]) for s in ids]
        final = [PE.correct(M["B16"]["pred"][s], gt[s]) for s in ids]
        cov = [gt[s]["type"] in ev_list(c, rows[s]["retrieval"]["candidates"]) for s in ids]
        corr = PE.correction(direct, final)
        corr["pred_source"] = dict(Counter(rows[s].get("pred_source") for s in ids))
        corr["by"] = groups(direct, final)
        out["correction"]["B16"] = corr
        out["table_c"]["B16"] = table_row(corr, final, cov, "5 distinct types of the CLIP-kNN memory (430 references)")
    if "B17" in M:
        rows = M["B17"]["rows"]
        out["retrieval_stage"]["B17"] = retrieval_metrics(c, {s: rows[s]["clip"]["ranking"] for s in ids}, ids)
        direct = [PE.correct(c.pred_of(rows[s]["clip"]["top1"]), gt[s]) for s in ids]
        final = [PE.correct(M["B17"]["pred"][s], gt[s]) for s in ids]
        cov = [gt[s]["type"] in ev_list(c, [x[0] for x in rows[s]["clip"]["candidates"]]) for s in ids]
        corr = PE.correction(direct, final)
        corr["by"] = groups(direct, final)
        out["correction"]["B17"] = corr
        out["table_c"]["B17"] = table_row(corr, final, cov, "adaptive-K CLIP shortlist over 125 names (Route B only reaches the VLM)")
        routes = Counter(rows[s]["route"] for s in ids)
        stages = Counter(((rows[s].get("verifier") or {}).get("projection") or {}).get("stage") if rows[s].get("verifier") else "route_A" for s in ids)
        out["g2d"] = {"routes": dict(routes), "projection_stages": dict(stages),
                      "top1_prob_percentiles_5_25_50_75_95": np.percentile([rows[s]["clip"]["top1_prob"] for s in ids], [5, 25, 50, 75, 95]).round(4).tolist(),
                      "K": dict(sorted(Counter(rows[s]["clip"]["K"] for s in ids).items())),
                      "vlm_calls": int(sum(rows[s].get("vlm_calls", 0) for s in ids))}
    for b in ("B09", "B10"):
        if b not in M:
            continue
        rows = M[b]["rows"]
        if b == "B09":
            cands = {s: [kb_text_type(d.get("instrument_type_id")) for d in (rows[s].get("retrieval") or {}).get("docs") or []] for s in ids}
            what = "BM25 top-5 type / variant cards (Text KB 1.0 + G3 documents)"
        else:
            cands = {s: [g["type_id"] for g in (rows[s].get("retrieval") or {}).get("groups") or []] for s in ids}
            out["retrieval_stage"]["B10"] = retrieval_metrics(c, {s: [x["type_id"] for x in rows[s]["retrieval"]["type_ranking_top5"]] for s in ids},
                                                              ids, ks=(1, 3, 5))
            what = "DINOv2 top-1 reference group (FineG KB v1 + 57 G3 references)"
        final = [PE.correct(M[b]["pred"][s], gt[s]) for s in ids]
        cov = [gt[s]["type"] in ev_list(c, cands[s]) for s in ids]
        n_g3 = sum(any(t and t.startswith("g3:") for t in cands[s]) for s in ids)
        out["coverage_other"][b] = {**PE.candidate_split(final, cov), "candidates": what, "final_L2": round(float(np.mean(final)), 6),
                                    "images_with_a_g3_candidate": n_g3}
    return out


def generative_mapping(c: Ctx, M: dict) -> dict:
    out = {}
    for b in RUNNER:
        if b not in M:
            continue
        rows, pred = M[b]["rows"], M[b]["pred"]
        st = Counter(pred[s]["map_status"] for s in c.ids)
        out[b] = {"map_status": dict(sorted(st.items())), "run_status": dict(Counter(rows[s].get("status") for s in c.ids)),
                  "predicted_g3_type": sum(bool(pred[s].get("pred_type") and pred[s]["pred_type"].startswith("g3:")) for s in c.ids),
                  "predicted_base_type": sum(bool(pred[s].get("pred_type") and not pred[s]["pred_type"].startswith("g3:")) for s in c.ids),
                  "top_unmapped_L2": Counter((pred[s].get("l2_text") or "").strip() for s in c.ids
                                             if pred[s]["map_status"] in ("unmapped", "ambiguous")).most_common(15)}
    return out


def per_type(c: Ctx, M: dict) -> dict:
    labels = sorted({c.gt[s]["type"] for s in c.ids})
    gt = [c.gt[s]["type"] for s in c.ids]
    prf = {}
    for b, m in M.items():
        if m["kind"] == "supervised":
            per = [U.metrics(gt, [p[s].get("pred_type") for s in c.ids], labels)["per_class"] for p in m["seed_pred"].values()]
            prf[b] = {t: {k: round(float(np.mean([x[t][k] for x in per])), 6) for k in ("precision", "recall", "f1")} for t in labels}
        else:
            prf[b] = {t: {k: v[k] for k in ("precision", "recall", "f1", "predicted")} for t, v in U.metrics(gt, [m["pred"][s].get("pred_type") for s in c.ids], labels)["per_class"].items()}
    out = {}
    for t in labels:
        n = sum(g == t for g in gt)
        out[t] = {"name": c.g3_name[t], "n": n, "status": c.cov_status[t], "indexed": t in c.formal,
                  "speciality": Counter(c.spec[s] for s in c.ids if c.gt[s]["type"] == t).most_common(1)[0][0],
                  "recall": {b: prf[b][t]["recall"] for b in M}, "precision": {b: prf[b][t]["precision"] for b in M},
                  "f1": {b: prf[b][t]["f1"] for b in M}}
    return out


def efficiency(c: Ctx, M: dict) -> dict:
    out = {}
    man = read_json(resolve_path(RET) / "manifest.json")
    tm = man.get("timing") or {}
    for b in ORDER:
        if b not in M:
            continue
        m = M[b]
        r = {"task_training_in_g3": 0, "vlm_calls_per_image": 0}
        if m["kind"] == "supervised":
            inf = [x["inference"] for x in m["meta"].values()]
            r.update(online_latency_ms=round(1000 * float(np.mean([i["seconds"] / i["images"] for i in inf])), 2), hardware=m["meta"][SEEDS[0]].get("gpu"),
                     batch_size=inf[0].get("batch_size"), precision=inf[0].get("precision"),
                     note="phase-3 TopCam checkpoints (3 seeds), prediction only; mean wall time per image incl. loading")
        elif m["kind"] == "retrieval":
            r.update(online_latency_ms=round(1000 * tm.get("encode_s_total", 0) / len(c.ids), 2) if tm else None, hardware=tm.get("device"),
                     rank_ms_per_image_all_methods=tm.get("rank_ms_per_image_all_methods"),
                     note="Mac: query encoding shared by all Mac retrieval methods (per image) + ranking")
        elif m["kind"] == "zeroshot":
            t = m["meta"].get("timing") or {}
            r.update(online_latency_ms=t.get("latency_ms_per_image"), hardware=m["meta"].get("gpu"), total_params=(m["meta"].get("encoder") or {}).get("n_params"))
        elif m["kind"] == "generative":
            rows = list(m["rows"].values())
            fresh = [x for x in rows if not (x.get("inference_cache") or {}).get("hit")]
            calls = 2 if b == "B09" else 1
            r.update(online_latency_ms=round(float(np.mean([x["latency_ms"] for x in fresh if x.get("latency_ms") is not None])), 1) if fresh else None,
                     vlm_calls_per_image=calls, vlm_calls=calls * len(rows), fresh_calls=calls * len(fresh), cache_hits=len(rows) - len(fresh),
                     input_tokens_mean=round(float(np.mean([x["input_tokens"] for x in rows if x.get("input_tokens")])), 1) if any(x.get("input_tokens") for x in rows) else None,
                     output_tokens_mean=round(float(np.mean([x["output_tokens"] for x in rows if x.get("output_tokens")])), 1) if any(x.get("output_tokens") for x in rows) else None,
                     hardware=(f"API ({rows[0].get('model_version') or rows[0].get('model')})" if b == "B08"
                               else ", ".join(sorted({g.get("name", "?") for g in (m["meta"].get("gpu") or []) if isinstance(g, dict)}))))
            if b == "B08":
                billed = []
                for p in sorted(c.results.glob("HOSPI_G3_B08/*/*/*/predictions.jsonl")):
                    rr = list(read_jsonl(p, tolerant=True))
                    paid = [x for x in rr if x.get("cost_usd") and not (x.get("inference_cache") or {}).get("hit")]
                    billed.append({"run": rel_to_bench(p.parent), "rows": len(rr), "billed_requests": len(paid),
                                   "cost_usd": round(sum(x["cost_usd"] for x in paid), 4),
                                   "input_tokens": int(sum(x.get("input_tokens") or 0 for x in paid)),
                                   "output_tokens": int(sum(x.get("output_tokens") or 0 for x in paid))})
                r.update(api_runs=billed, api_cost_usd_all_runs=round(sum(x["cost_usd"] for x in billed), 4),
                         api_billed_requests_all_runs=sum(x["billed_requests"] for x in billed),
                         api_cost_usd_scored_run=round(sum(x.get("cost_usd") or 0 for x in fresh), 4),
                         price_note="cost_usd as recorded by the client with the configured price (1.5 / 4.5 USD per 1M input / output tokens); "
                                    "the provider invoice was not checked")
        else:
            rows = list(m["rows"].values())
            calls = sum(x.get("vlm_calls", 0) for x in rows)
            vl = [x.get("vlm") or (x.get("verifier") or {}).get("vlm") or {} for x in rows]
            lat = [v["latency_ms"] for v in vl if v.get("latency_ms") is not None and not (v.get("cache") or {}).get("hit")]
            t = m["meta"].get("timing") or {}
            r.update(vlm_calls=calls, vlm_calls_per_image=round(calls / len(rows), 4), vlm_latency_ms=round(float(np.mean(lat)), 1) if lat else None,
                     online_latency_ms=round(1000 * t["inference_seconds"] / t["records"], 1) if t.get("records") else None,
                     hardware=(m["meta"].get("model") or {}).get("device"), note="online latency = run wall time / images (CLIP + VLM)")
        out[b] = r
    return out


# ----------------------------------------------------------------------------------------------- outputs
def pct(x, nd: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{nd}f}"


def thumb(path: Path, size: int = 200) -> str | None:
    from PIL import Image
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=72)
    except OSError:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cases_page(c: Ctx, M: dict, per_cat: int, path: Path) -> dict:
    show = [b for b in ("B06", "B08", "B10", "B11", "B14", "B15", "B16", "B17") if b in M]
    cov = lambda s: c.gt[s]["type"] in c.formal  # noqa: E731
    cats = [("B11 corrected B15 (B15 wrong, B11 right)", lambda s: not ok(c, M, "B15", s) and ok(c, M, "B11", s)),
            ("B11 corrupted B15 (B15 right, B11 wrong)", lambda s: ok(c, M, "B15", s) and not ok(c, M, "B11", s)),
            ("RRF loses the I2T answer (B14 right, B15 wrong)", lambda s: ok(c, M, "B14", s) and not ok(c, M, "B15", s)),
            ("qwen4-max zero-shot right, SurgIR-V wrong", lambda s: ok(c, M, "B08", s) and not ok(c, M, "B11", s)),
            ("covered type, every shown method wrong", lambda s: cov(s) and not any(ok(c, M, b, s) for b in show)),
            ("uncovered type (no formal index)", lambda s: not cov(s))]
    parts, counts = [], {}
    alias_dir = resolve_path(c.cfg["targets"]["hospi_g3"]["alias_dir"])
    for title, fn in cats:
        pool = [s for s in c.ids if fn(s)]
        counts[title] = len(pool)
        pick = sorted(random.Random(f"{SEED}:{title}").sample(pool, min(per_cat, len(pool))))
        cells = []
        for s in pick:
            img = thumb(alias_dir / f"{s}.jpg")
            lines = []
            for b in show:
                p = M[b]["pred"][s]
                mark = "✓" if PE.correct(p, c.gt[s]) else "✗"
                extra = f" <i>({html.escape(str(p.get('l2_text') or ''))[:60]})</i>" if M[b]["kind"] == "generative" else ""
                lines.append(f"<div>{mark} <b>{b}</b> {html.escape(c.type_name(p.get('pred_type')))}{extra}</div>")
            cells.append(f"<div class='case'>{f'<img src={img!r}>' if img else '<div class=noimg>image missing</div>'}"
                         f"<div class='gt'>GT: {html.escape(c.g3_name[c.gt[s]['type']])} <small>({html.escape(c.spec[s])}, "
                         f"{'indexed' if cov(s) else 'not indexed'})</small></div>{''.join(lines)}<div class='sid'>{s}</div></div>")
        parts.append(f"<h2>{html.escape(title)} <small>{len(pool)} images, {len(pick)} shown</small></h2><div class='grid'>{''.join(cells)}</div>")
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>HOSPI G3 cases (local)</title><style>"
            "body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222}h2{margin-top:28px;font-size:17px}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}"
            ".case{border:1px solid #ddd;border-radius:6px;padding:8px;font-size:12px;line-height:1.45}"
            ".case img{width:100%;border-radius:4px}.gt{font-weight:600;margin:4px 0}.sid{color:#888;font-size:11px;margin-top:4px}"
            ".noimg{height:120px;background:#eee}</style></head><body><h1>HOSPI G3 benchmark: cases</h1>"
            "<p>Local page (embeds HOSPI images; not committed). Random sample per category (seeded). ✓ / ✗ = L2 correct under protocol A; "
            "generative answers show the raw L2 text in italics.</p>" + "".join(parts) + "</body></html>")
    path.write_text(page)
    return counts


def tables_md(c: Ctx, M: dict, res: dict) -> str:
    meth = res["methods"]
    L = ["# HOSPI G3 tables (generated by scripts/eval_hospi_g3_benchmark.py; local)", ""]
    L += ["## Table A (protocol A)", "", "| ID | Method | Train | Ext KB | All L1 | All L2 | Cov L1 | Cov L2 | Unc L1 | L2 Macro-F1 | Macro R | Folder-macro L2 |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in ORDER:
        blk = meth.get(b)
        if not blk:
            L.append(f"| {b} | {NAMES[b]} | {TRAIN[b]} | {EXT_KB[b]} | - | - | - | - | - | - | - | - |")
            continue
        a, cv, un = blk["G3-All"], blk["G3-Covered"], blk["Uncovered"]
        sd = (lambda k: f" ± {pct(a['sd'][k])}" if a.get("sd") and a["sd"].get(k) is not None else "")
        L.append(f"| {b} | {NAMES[b]} | {TRAIN[b]} | {EXT_KB[b]} | {pct(a['L1_acc'])}{sd('L1_acc')} | {pct(a['L2_acc'])} | {pct(cv['L1_acc'])} | "
                 f"{pct(cv['L2_acc'])} | {pct(un['L1_acc'])} | {pct(a['L2_macro_f1'])} | {pct(a['macro_recall'])} | {pct(a.get('folder_macro_L2_acc'))} |")
    L += ["", "## Protocol B (112 indexed types)", "", "| ID | All L2 A | All L2 B | Cov L2 A | Cov L2 B | All L1 B | Macro-F1 B |", "|---|---:|---:|---:|---:|---:|---:|"]
    for b in PROTO_B:
        if b in meth and "protocol_B" in meth[b]:
            A, B = meth[b], meth[b]["protocol_B"]
            L.append(f"| {b} | {pct(A['G3-All']['L2_acc'])} | {pct(B['G3-All']['L2_acc'])} | {pct(A['G3-Covered']['L2_acc'])} | {pct(B['G3-Covered']['L2_acc'])} | "
                     f"{pct(B['G3-All']['L1_acc'])} | {pct(B['G3-All']['L2_macro_f1'])} |")
    L += ["", "## Ranking metrics (G3-All, protocol A)", "", "| ID | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | candidate coverage |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b in ORDER:
        a = (meth.get(b) or {}).get("G3-All") or {}
        if "R@1" in a:
            L.append(f"| {b} | {pct(a['R@1'])} | {pct(a.get('R@3'))} | {pct(a['R@5'])} | {pct(a.get('R@10'))} | {pct(a.get('R@20'))} | {a.get('MRR', 0):.3f} | {pct(a['candidate_coverage'])} |")
    for b, r in res["rr"]["retrieval_stage"].items():
        mrr = next((v for k, v in r.items() if k.startswith("MRR")), None)
        L.append(f"| {b} (retrieval stage) | {pct(r['R@1'])} | {pct(r.get('R@3'))} | {pct(r.get('R@5'))} | {pct(r.get('R@10'))} | {pct(r.get('R@20'))} | "
                 f"{mrr:.3f} | {pct(r['candidate_coverage'])} |")
    L += ["", "## Table C (retrieval -> recognition, G3-All)", "",
          "| ID | candidates | direct L2 | coverage | in-cand acc (n) | out-cand acc (n) | final L2 | corrected | corrupted | net | net gain |",
          "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|"]
    for b, t in res["rr"]["table_c"].items():
        L.append(f"| {b} | {t['candidates']} | {pct(t['direct_L2'])} | {pct(t['coverage'])} | {pct(t['in_candidate_acc'])} ({t['n_in']}) | "
                 f"{pct(t['out_of_candidate_acc'])} ({t['n_out']}) | {pct(t['final_L2'])} | {t['corrected']} | {t['corrupted']} | {t['net']:+d} | {100 * t['net_gain']:+.1f} |")
    for b, t in res["rr"]["coverage_other"].items():
        L.append(f"| {b} | {t['candidates']} | - | {pct(t['coverage'])} | {pct(t['in_candidate_acc'])} ({t['n_in']}) | {pct(t['out_of_candidate_acc'])} ({t['n_out']}) | "
                 f"{pct(t['final_L2'])} | - | - | - | - |")
    L += ["", "## Statistics (L2 difference, pp; folder-cluster CI; near-duplicate CI; Holm within family)", ""]
    for pop in ("G3-All", "G3-Covered"):
        L += [f"### {pop}", "", "| family | comparison | diff | folder CI | near-dup CI | class CI | p sign-flip | p Holm | gained / lost |",
              "|---|---|---:|---|---|---|---:|---:|---|"]
        ci_s = lambda x: f"[{100 * x[0]:+.1f}, {100 * x[1]:+.1f}]"  # noqa: E731
        for fam, f in res["statistics"][pop].items():
            for k, v in f["comparisons"].items():
                L.append(f"| {fam} | {k} | {100 * v['diff']:+.1f} | {ci_s(v['ci_folder'])} | {ci_s(v['ci_near_duplicate_group'])} | {ci_s(v['ci_class'])} | "
                         f"{v['p_sign_flip']:.4f} | {v['p_holm']:.4f} | {v.get('gained')} / {v.get('lost')} |")
        L.append("")
    L += ["## Specialities (L2 / L1)", "", "| ID | GS L2 | Ortho L2 | GS L1 | Ortho L1 |", "|---|---:|---:|---:|---:|"]
    for b in ORDER:
        if b in meth:
            g, o = meth[b]["General Surgery"], meth[b]["Orthopaedics"]
            L.append(f"| {b} | {pct(g['L2_acc'])} | {pct(o['L2_acc'])} | {pct(g['L1_acc'])} | {pct(o['L1_acc'])} |")
    show = [b for b in ("B05", "B06", "B07", "B08", "B09", "B10", "B11", "B13", "B14", "B15", "B16", "B17", "B18", "B20") if b in M]
    L += ["", "## Per-type recall (%)", "", "| type | N | status | " + " | ".join(show) + " |", "|---|---:|---|" + "---:|" * len(show)]
    for t, v in sorted(res["per_type"].items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {v['name']} | {v['n']} | {v['status']} | " + " | ".join(f"{100 * v['recall'][b]:.0f}" for b in show) + " |")
    L += ["", "## Generative mapping", "", "| ID | mapped | unmapped | ambiguous | unknown | invalid | G3 type predicted | base type predicted |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b, g in res["generative_mapping"].items():
        st = g["map_status"]
        L.append(f"| {b} | {st.get('mapped', 0)} | {st.get('unmapped', 0)} | {st.get('ambiguous', 0)} | {st.get('unknown', 0)} | {st.get('invalid', 0)} | "
                 f"{g['predicted_g3_type']} | {g['predicted_base_type']} |")
    L += ["", "## Efficiency", "", "| ID | latency ms / image | VLM calls / image | hardware | notes |", "|---|---:|---:|---|---|"]
    for b, e in res["efficiency"].items():
        note = e.get("note") or ""
        if b == "B08":
            note = f"API cost all runs US${e['api_cost_usd_all_runs']} ({e['api_billed_requests_all_runs']} billed requests)"
        L.append(f"| {b} | {e.get('online_latency_ms')} | {e.get('vlm_calls_per_image')} | {e.get('hardware')} | {note} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="results root holding the copied server outputs")
    ap.add_argument("--cases-per-category", type=int, default=8)
    ap.add_argument("--no-cases", action="store_true")
    a = ap.parse_args()
    c = Ctx(resolve_path(a.results))
    M = collect(c)
    res = {"version": VERSION, "created_at": utc_now(), "n": len(c.ids), "populations": {k: len(v) for k, v in c.pops.items()},
           "inputs": {"g3_inputs": c.pin, "protocol_sha256": c.protocol_sha, "vocabulary": c.vocabulary, "benchmark_content_hash": c.bench_hash},
           "generative_name_index": c.name_ext, "status": {b: ("complete" if b in M else "not run / not synced") for b in ORDER},
           "runs": {b: M[b]["files"] for b in ORDER if b in M}, "methods": {}}
    for b in ORDER:
        if b not in M:
            continue
        m, blk = M[b], {}
        for pop, ids in c.pops.items():
            p = population(c, m, ids)
            if "rank" in m:
                p.update(retrieval_metrics(c, m["rank"], ids))
            blk[pop] = p
        if "pred_B" in m:
            blk["protocol_B"] = {}
            for pop in ("G3-All", "G3-Covered", "Uncovered"):
                p = population(c, m, c.pops[pop], key="pred_B")
                p.update(retrieval_metrics(c, m["rank_B"], c.pops[pop]))
                blk["protocol_B"][pop] = p
        blk["knowledge_coverage"] = round(len(c.pops["G3-Covered"]) / len(c.ids), 6)
        blk["uncovered_error_rate"] = round(1 - blk["Uncovered"]["L2_acc"], 6)
        res["methods"][b] = blk
    if "B13" in M and "B14" in M:
        res["oracle_B13_B14"] = {pop: round(float(np.mean([ok(c, M, "B13", s) or ok(c, M, "B14", s) for s in ids])), 6) for pop, ids in c.pops.items()}
    res["statistics"] = statistics(c, M)
    res["rr"] = retrieval_recognition(c, M)
    res["generative_mapping"] = generative_mapping(c, M)
    res["per_type"] = per_type(c, M)
    res["efficiency"] = efficiency(c, M)
    out = BENCH / "reports"
    out.mkdir(exist_ok=True)
    if not a.no_cases:
        res["cases"] = {"page": "SurgIR_Bench/reports/hospi_g3_cases.html (local)",
                        "counts": cases_page(c, M, a.cases_per_category, out / "hospi_g3_cases.html")}
    write_json(out / "hospi_g3_eval.json", res)
    (out / "hospi_g3_tables.md").write_text(tables_md(c, M, res))
    with open(ROOT / "reports" / "hospi_g3_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "name", "protocol", "population", "n", "L1_acc", "L2_acc", "L1_macro_f1", "L2_macro_f1", "macro_recall", "folder_macro_L2",
                    "L2_acc_seed_sd", "R@1", "R@5", "R@20", "MRR", "candidate_coverage"])
        for b, blk in res["methods"].items():
            for proto, pops in (("A", {k: v for k, v in blk.items() if isinstance(v, dict) and k != "protocol_B"}), ("B", blk.get("protocol_B") or {})):
                for pop, p in pops.items():
                    w.writerow([b, NAMES[b], proto, pop, p["n"], p["L1_acc"], p["L2_acc"], p["L1_macro_f1"], p["L2_macro_f1"], p["macro_recall"],
                                p.get("folder_macro_L2_acc"), (p.get("sd") or {}).get("L2_acc"), p.get("R@1"), p.get("R@5"), p.get("R@20"),
                                p.get("MRR"), p.get("candidate_coverage")])
    print(json.dumps({b: {pop: round(100 * blk[pop]["L2_acc"], 1) for pop in ("G3-All", "G3-Covered")} | {"L1": round(100 * blk["G3-All"]["L1_acc"], 1)}
                      for b, blk in res["methods"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
