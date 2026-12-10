#!/usr/bin/env python3
"""HOSPI G3 benchmark evaluator (docs/hospi_g3_benchmark_protocol.md sections 8-11). The only script that reads G3 GT.

  python scripts/eval_hospi_g3_benchmark.py

Scores every method whose outputs exist: the Mac retrieval methods (retrieval/hospi_g3/Bxx/rankings.jsonl) now; server
methods once their prediction files are placed under results/HOSPI_G3_<B>/ (same formats as phase 3). Missing methods are
reported as '-' (not run) and structurally inapplicable cells as N/A.
GT: pool row -> G3 type (g3_target_types.jsonl), L1 = HOSPI canonical L1 (checked against the G3 benchmark L1). Base-type
predictions are scored through the frozen bp1 taxonomy (evaluation types, evaluator L1), exactly as in phase 3.
Outputs: reports/hospi_g3_eval.json (local), ../reports/hospi_g3_benchmark_results.md + hospi_g3_results.csv (aggregated).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, utc_now, write_json  # noqa: E402
from surgir_bench.dataset import hospi_taxonomy as ht  # noqa: E402
from surgir_bench.evaluation.paired import paired_bootstrap  # noqa: E402
from surgir_bench.hospi import phase3_eval as PE  # noqa: E402

HPROTO = "configs/hospi_external/protocol.yaml"
RET = "retrieval/hospi_g3"
NB, SEED = 10000, 0
NAMES = {"B01": "EfficientNet-B7 LP", "B02": "EfficientNet-B7 FT", "B03": "ViT-B/16 LP", "B04": "ViT-B/16 FT", "B05": "CLIP Zero-shot",
         "B06": "SigLIP2 Zero-shot", "B07": "Qwen3.5-9B Zero-shot", "B08": "qwen4-max Zero-shot", "B09": "Text RAG", "B10": "FineG-RAG (Adapted)",
         "B11": "SurgIR-V", "B12": "DINOv2 Retrieval", "B13": "SigLIP2 I2I", "B14": "SigLIP2 I2T (LLM Clean)", "B15": "SurgIR-R (LLM Clean)",
         "B16": "RAR (Adapted)", "B17": "G2D (Adapted)", "B18": "Name + Alias RRF", "B19": "Disc. attr. + Top-3 I2T (A07)",
         "B20": "Disc. attr. + Top-3 RRF (F-A07)", "B21": "SurgIR-R (Rules Clean)", "B22": "SigLIP2 I2T (Rules Clean)"}
TRAIN = {**{b: "UFG" for b in ("B01", "B02", "B03", "B04")}, **{b: "0" for b in NAMES if b not in ("B01", "B02", "B03", "B04")}}
EXT_KB = {b: ("No" if b in ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B17") else "Yes") for b in NAMES}
RETRIEVAL = ("B12", "B13", "B14", "B15", "B18", "B19", "B20", "B21", "B22")
FAMILIES = {"knowledge_vs_names": [("B15", "B06"), ("B18", "B06"), ("B20", "B06")],
            "llm_vs_rules": [("B15", "B21"), ("B14", "B22")],
            "phase8_transfer": [("B19", "B14"), ("B20", "B15"), ("B18", "B15")],
            "complementarity": [("B15", "B13"), ("B15", "B14")],
            "vlm": [("B11", "B15")],
            "baselines": [("B15", "B12"), ("B15", "B05"), ("B11", "B07"), ("B11", "B09"), ("B11", "B10"), ("B11", "B16"), ("B11", "B17")]}


class Ctx:
    def __init__(self):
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

    def pred_of(self, t: str | None) -> dict:
        if t is None:
            return {"pred_type": None, "pred_L1": None, "map_status": "none"}
        if t.startswith("g3:"):
            return {"pred_type": t, "pred_L1": self.g3_l1.get(t), "map_status": "mapped"}
        return PE.with_eval_l1(U.classifier_prediction(t, self.tax), self.l1map)

    def eval_type(self, t: str) -> str:
        return t if t.startswith("g3:") else self.tax["eval_type"].get(t, t)


def retrieval_metrics(c: Ctx, rk: dict, ids: list[str]) -> dict:
    ranks = []
    for s in ids:
        ev = [c.eval_type(t) for t in rk[s]]
        seen, pos = [], None
        for t in ev:                                     # evaluation-type ranking (merged types count once)
            if t not in seen:
                seen.append(t)
        pos = seen.index(c.gt[s]["type"]) + 1 if c.gt[s]["type"] in seen else None
        ranks.append(pos)
    out = {f"R@{k}": round(float(np.mean([r is not None and r <= k for r in ranks])), 6) for k in (1, 3, 5, 10, 20)}
    out["MRR"] = round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 6)
    out["candidate_coverage"] = round(float(np.mean([r is not None for r in ranks])), 6)
    return out


def main() -> int:
    c = Ctx()
    M = {}
    for b in RETRIEVAL:
        p = resolve_path(RET) / b / "rankings.jsonl"
        if p.exists():
            rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
            M[b] = {"kind": "retrieval", "rank": rk, "pred": {s: c.pred_of(rk[s][0]) for s in c.ids}}
    res = {"created_at": utc_now(), "n": len(c.ids), "populations": {k: len(v) for k, v in c.pops.items()}, "methods": {}}
    for b, m in M.items():
        blk = {}
        for pop, ids in c.pops.items():
            if not ids:
                continue
            p = PE.population(m["pred"], c.gt, ids, c.folder)
            p.pop("per_family", None)
            if m["kind"] == "retrieval":
                p.update(retrieval_metrics(c, m["rank"], ids))
            blk[pop] = p
        blk["knowledge_coverage"] = round(len(c.pops["G3-Covered"]) / len(c.ids), 6)
        blk["uncovered_error_rate"] = round(1 - blk["Uncovered"]["L2_acc"], 6) if "Uncovered" in blk else None
        res["methods"][b] = blk
    # oracle B13 / B14 top-1 (complementarity)
    if "B13" in M and "B14" in M:
        res["oracle_B13_B14"] = {pop: round(float(np.mean([PE.correct(M["B13"]["pred"][s], c.gt[s]) or PE.correct(M["B14"]["pred"][s], c.gt[s])
                                                           for s in ids])), 6) for pop, ids in c.pops.items() if ids}
    # statistics (pre-registered families; Holm within each over the available comparisons)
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
                a = [float(PE.correct(M[ref]["pred"][s], c.gt[s])) for s in ids]
                b = [float(PE.correct(M[oth]["pred"][s], c.gt[s])) for s in ids]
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
    res["statistics"] = stats
    # per-type recall (Table E)
    res["per_type"] = {}
    for t in sorted(set(c.gt[s]["type"] for s in c.ids)):
        ids = [s for s in c.ids if c.gt[s]["type"] == t]
        res["per_type"][t] = {"name": c.g3_name[t], "n": len(ids), "status": c.cov_status[t], "indexed": t in c.formal,
                              **{b: round(float(np.mean([PE.correct(M[b]["pred"][s], c.gt[s]) for s in ids])), 4) for b in M}}
    (BENCH / "reports").mkdir(exist_ok=True)
    write_json(BENCH / "reports" / "hospi_g3_eval.json", res)
    with open(ROOT / "reports" / "hospi_g3_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "name", "population", "n", "L1_acc", "L2_acc", "L1_macro_f1", "L2_macro_f1", "macro_recall", "folder_macro_L2",
                    "R@1", "R@5", "R@20", "MRR", "candidate_coverage"])
        for b, blk in res["methods"].items():
            for pop, p in blk.items():
                if isinstance(p, dict):
                    w.writerow([b, NAMES[b], pop, p["n"], p["L1_acc"], p["L2_acc"], p["L1_macro_f1"], p["L2_macro_f1"], p["macro_recall"],
                                p.get("folder_macro_L2_acc"), p.get("R@1"), p.get("R@5"), p.get("R@20"), p.get("MRR"), p.get("candidate_coverage")])
    print(json.dumps({b: {pop: (blk[pop]["L2_acc"], blk[pop].get("MRR")) for pop in ("G3-All", "G3-Covered")} for b, blk in res["methods"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
