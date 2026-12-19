#!/usr/bin/env python3
"""Phase 12.1: V2K failure analysis on the Mac (docs/phase12_1_protocol.md, configs/phase12_1.yaml).

Existing caches only (Qwen descriptions, knowledge index, frozen candidates, local text encoders): no Qwen call, no training,
no KB change, no fusion-weight search, no test_v2 / HOSPI run. GT is read for evaluation and diagnosis only.

  python scripts/phase12_1_diagnose.py --results results/phase12v2k/main --review11a2 <P03.json> <P05.json> [--no-html]
  -> results/phase12v2k/main/match/<encoder>/{V03F,V01D}/   fixed-candidate re-matching (the Phase 12 runs are not rewritten)
  -> ../reports/phase12_1_diagnosis.{json,md}              aggregates
  -> reports/phase12_1_local.json, reports/phase12_1_cases.html   per record (local, never committed)
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave import evaluate as KE  # noqa: E402
from surgir_bench.v2k import describe as D  # noqa: E402
from surgir_bench.v2k import diagnose as G  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402
from surgir_bench.v2k import pipeline as PL  # noqa: E402
from surgir_bench.v2k import vocab as V  # noqa: E402

import eval_phase12v2k as EVV  # noqa: E402
import phase12v2k_match as MM  # noqa: E402

CONFIG = "configs/phase12_1.yaml"
SEM = ("M02", "M03", "M04", "M05", "K00", "K01", "K02")
FUSED = ("M06", "M07", "M08", "M09")
KEY_ATTRS = {("working_end", "tip_teeth"), ("working_end", "fenestration"), ("working_end", "serration_extent"), ("working_end", "curvature"),
             ("working_end", "type"), ("working_end", "jaw_surface")}
SHOWN = ("M00", "M03", "M04", "M05", "M06", "M07", "M08", "M09")
BACKGROUND = ("background", "surface", "blue", "towel", "drape", "table", "positioned", "diagonal", "resting", "lying", "placed")


def r4(x):
    return None if x is None else round(float(x), 4)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return r4(np.mean(xs)) if xs else None


class Ctx:
    def __init__(self, a):
        self.c1 = load_yaml(resolve_path(CONFIG))
        self.c = load_yaml(resolve_path(self.c1["base_config"]))
        c = self.c
        self.d = resolve_path(a.results)
        self.out = resolve_path(self.c1["outputs"]["dir"])
        self.man = read_json(resolve_path(c["outputs"]["manifest"]))
        self.C = read_json(resolve_path(c["outputs"]["candidates"]))
        self.idx = read_json(resolve_path(c["outputs"]["index_local"]))
        self.tax = bp1tax.load(resolve_path(c["knowledge"]["taxonomy"]))
        dev_gt_p = resolve_path("benchmark/dev_v2_ground_truth.jsonl")
        if sha256_file(dev_gt_p) != read_json(resolve_path("benchmark/dev_v2_ground_truth.manifest.json"))["sha256"]:
            raise SystemExit("dev GT does not match its manifest")
        self.gt = {r["sample_id"]: r for r in read_jsonl(dev_gt_p)}
        self.A = sorted(s for s, r in self.man["records"].items() if "A" in r["stages"])
        self.B = sorted(s for s, r in self.man["records"].items() if "B" in r["stages"])
        self.gt.update({r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl")) if r["sample_id"] in set(self.A)})
        self.gtl = {s: U.gt_labels(self.gt[s], self.tax) for s in self.A + self.B if s in self.gt}
        self.g = {s: v["type"] for s, v in self.gtl.items()}
        self.calls = {(r["call"], r["image_key"]): r["parsed"] for r in read_jsonl(self.d / "descriptions.jsonl") if r["status"] == "success"}
        evals = sorted(set(self.tax["eval_type"].values()))
        members = defaultdict(list)
        for kb, e in self.tax["eval_type"].items():
            members[e].append(kb)
        self.members = {e: sorted(members[e]) for e in evals} | self.C["members"]
        self.kn = {e: KI.eval_knowledge(self.idx, e, m) for e, m in self.members.items()}
        self.T = {e: KI.texts(k) for e, k in self.kn.items()}
        self.nfacts = {e: sum(KI.matchable(f) for f in k["facts"]) for e, k in self.kn.items()}
        self.mock = a.mock_encoder
        self._enc, self._tr = {}, {}

    def name(self, e):
        return self.tax["type_name"].get(e, e)

    def family(self, e):
        return self.tax["type_l1"].get(e, "?")

    def enc(self, kind):
        if kind not in self._enc:
            self._enc[kind] = MM.encoder(kind, self.c, self.out / "text_cache", self.mock)
        return self._enc[kind]

    def traces(self, ek, mode):
        k = (ek, mode)
        if k not in self._tr:
            self._tr[k] = {t["sample_id"]: t for t in read_jsonl(self.d / "match" / ek / mode / "traces.jsonl")}
        return self._tr[k]

    def rankings(self, ek, mode, m):
        return {r["sample_id"]: r["ranking"] for r in read_jsonl(self.d / "match" / ek / mode / f"{m}.jsonl")}

    def merged(self, s, mode):
        rec = self.man["records"][s]
        spec = self.c["input_modes"].get(mode) or self.c1["fixed_candidate_modes"][mode]
        cl = {"top": self.calls.get(("top", rec["top"]))}
        if "crop" in spec["calls"]:
            cl["crop"] = self.calls.get(("crop", rec["top"]))
        if "side" in spec["calls"] and rec.get("side"):
            cl["side"] = self.calls.get(("side", "side:" + rec["side"]))
        return D.merge(spec.get("merge", mode), cl)

    def save(self):
        for e in self._enc.values():
            e.save()


# ============================================================================================ 1. baseline consistency
def evaluate_run(x: Ctx, ek: str, mode: str, ids_by_stage: dict) -> dict:
    tr = x.traces(ek, mode)
    out = {}
    for stage, ids0 in ids_by_stage.items():
        ids = [s for s in ids0 if s in tr and s in x.gtl]
        cor, per = {}, {}
        for m in ("M00",) + SEM + FUSED:
            met, ps = EVV.metrics(x.rankings(ek, mode, m), ids, x.gtl, x.gt, x.tax, x.c["evaluation"]["ks"])
            cor[m] = {s: ps[s]["correct"] for s in ids}
            per[m] = {"n": met["n"], "L1": r4(met["L1_acc"]), "L2": r4(met["L2_acc"]), "macro_f1": r4(met["L2_macro_f1"]), "MRR": r4(met["MRR"]),
                      "correct": int(sum(cor[m].values()))}
            if m != "M00":
                cmp = KE.compare(cor["M00"], cor[m])
                per[m]["corrected"], per[m]["broken"] = cmp["second_only_correct"], cmp["first_only_correct"]
        out[stage] = per
    return out


def sec_baseline(x: Ctx) -> tuple[dict, dict]:
    pub, loc = {}, {"stage_A": {}}
    src = {}
    for k, v in x.C["sources"].items():
        p = resolve_path(v["path"])
        src[k] = {"path": v["path"], "sha256": v["sha256"][:16], "unchanged_since_prepare": p.exists() and sha256_file(p) == v["sha256"]}
    pub["candidate_sources"] = src
    raw = {}
    for setting in ("top", "dual"):
        for split in ("dev", "test"):
            raw[(setting, split)] = {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(x.C["sources"][f"{setting}/F-T02/{split}"]["path"]))}
    rebuilt = Counter()
    for s, r in x.C["records"].items():
        rec = x.man["records"][s]
        for setting in ("top", "dual"):
            if setting in r:
                rebuilt[f"{setting}_checked"] += 1
                rebuilt[f"{setting}_differs"] += U.as_eval_types(raw[(setting, rec["split"])][s], x.tax) != r[setting]["full"]
    pub["candidates_rebuilt_from_source"] = dict(rebuilt)
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(x.c["inputs"]["questions"]))}
    bad, bad11 = 0, 0
    for s, rec in x.man["records"].items():
        v = {im["view"]: im["sha256"] for im in qs[s]["images"]}
        bad += v.get("topCam") != rec["top"] or (bool(rec["side"]) and v.get("sideView") != rec["side"])
    m11 = read_json(resolve_path(x.c["stages"]["A"]["manifest"]))
    for it in m11["items"]:
        v = {im["view"]: im["sha256"] for im in qs[it["sample_id"]]["images"]}
        bad11 += v.get("topCam") != it["top"]["sha256"] or ((it.get("side") or {}).get("ok") and v.get("sideView") != it["side"]["sha256"])
    pub["pairing"] = {"records": len(x.man["records"]), "topcam_sideview_pair_differs_from_questions": int(bad),
                      "stage_A_11B_manifest_pair_differs": int(bad11), "stage_A_with_sideview": sum(bool(x.man["records"][s]["side"]) for s in x.A)}
    evals = set(x.tax["eval_type"].values())
    pub["join_and_mapping"] = {"gt_type_outside_taxonomy": sum(x.g[s] not in evals for s in x.g),
                               "trace_ids_without_gt": {f"{ek}/{m}": sum(s not in x.gtl for s in x.traces(ek, m)) for ek in x.c1["encoders"] for m in ("V01", "V02", "V03")},
                               "trace_candidates_differ_from_frozen_top10": {f"{ek}/{m}": sum(t["candidates"] != x.C["records"][s][x.c["input_modes"][m]["setting"]]["top_k"]
                                                                               for s, t in x.traces(ek, m).items()) for ek in x.c1["encoders"] for m in ("V01", "V02", "V03")}}
    # first stage of each setting on stage A / B
    fs = {}
    for stage, ids in (("A", x.A), ("B", x.B)):
        for setting in ("top", "dual"):
            rk = [G.rank_of(x.C["records"][s][setting]["full"], x.g[s]) for s in ids]
            w = [x.C["records"][s][setting]["top_k"][0] for s in ids]
            fs[f"{stage}/{setting}"] = {"n": len(ids), "top1_correct": sum(r == 1 for r in rk), "gt_in_top10": sum(r is not None and r <= 10 for r in rk),
                                        "mean_gt_rank": mean(rk), "top1_concentration": G.concentration(w),
                                        "most_frequent_top1": [[x.name(e), n] for e, n in Counter(w).most_common(3)]}
        both = Counter()
        for s in ids:
            t1 = x.C["records"][s]["top"]["top_k"][0] == x.g[s]
            d1 = x.C["records"][s]["dual"]["top_k"][0] == x.g[s]
            both[f"top_{'ok' if t1 else 'wrong'}__dual_{'ok' if d1 else 'wrong'}"] += 1
        fs[f"{stage}/agreement"] = dict(both)
    pub["first_stage"] = fs
    # identical TopCam rankings across the frozen files (stage A + B records)
    same = Counter()
    t5top = {sp: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(f"retrieval/phase10b0_test_v2/{sp}/rankings/T05__top.jsonl"))} for sp in ("dev", "test")}
    for s, rec in x.man["records"].items():
        a0 = raw[("top", rec["split"])].get(s)
        b0 = t5top[rec["split"]].get(s)
        if a0 is not None and b0 is not None:
            same["compared"] += 1
            same["top10_identical"] += U.as_eval_types(a0, x.tax)[:10] == U.as_eval_types(b0, x.tax)[:10]
    pub["topcam_file_vs_10B0_T05_top"] = dict(same)
    # re-derive the reported dev_v2 first-stage L2 from the frozen ranking files
    dev_ids = [s for s in x.B if s in x.gtl]
    rep = {}
    for key, want in x.c1["reported_dev_L2"].items():
        setting = key.split("/")[0]
        met, _ = EVV.metrics(raw[(setting, "dev")], dev_ids, x.gtl, x.gt, x.tax, x.c["evaluation"]["ks"])
        rep[key] = {"recomputed_L2": r4(met["L2_acc"]), "reported_L2": want, "match": abs(met["L2_acc"] - want) < 0.0006}
    pub["reported_first_stage_dev"] = rep
    for s in x.A:
        loc["stage_A"][s] = {"split": x.man["records"][s]["split"], "gt": x.g[s], "side": bool(x.man["records"][s]["side"]),
                             "top_rank": G.rank_of(x.C["records"][s]["top"]["full"], x.g[s]), "dual_rank": G.rank_of(x.C["records"][s]["dual"]["full"], x.g[s]),
                             "top_top1": x.C["records"][s]["top"]["top_k"][0], "dual_top1": x.C["records"][s]["dual"]["top_k"][0]}
    # fixed-candidate re-matching (2 x 2: descriptions x candidates), new folders only
    runs, fixed = {}, {}
    for ek in x.c1["encoders"]:
        enc = x.enc(ek)
        for mode, spec in x.c1["fixed_candidate_modes"].items():
            fixed[f"{ek}/{mode}"] = MM.run_mode(x.d / "match" / ek / mode, mode, spec, x.man, x.C, x.calls, {e: x.kn[e] for e in x.C["members"]}, enc, x.c["matching"])
        for mode in ("V01", "V03", "V03F", "V01D"):
            runs[f"{ek}/{mode}"] = evaluate_run(x, ek, mode, {"A": x.A, "B": x.B})
    write_json(x.out / "fixed_candidate_manifest.json", {"created_at": utc_now(), "git": git_info(), "config_sha256": sha256_file(resolve_path(CONFIG)),
                                                         "runs": fixed})
    pub["two_by_two"] = {"design": {"V01": "TopCam descriptions x TopCam F-T02 top 10", "V03F": "TopCam+SideView descriptions x TopCam F-T02 top 10",
                                    "V01D": "TopCam descriptions x dual F-T02 top 10", "V03": "TopCam+SideView descriptions x dual F-T02 top 10 (Phase 12 run)"},
                         "runs": runs}
    return pub, loc


# ============================================================================================ 1b. evaluator fix (merged types)
def sec_evaluator_fix(x: Ctx) -> dict:
    """Effect of the Phase 12.1 evaluator fix (eval_phase12v2k.kb_view) on every Phase 12 run: L2 correct before / after."""
    out = {"bug": "eval_phase12v2k (commit 1bc5b90) passed evaluation-type rankings to the bp1 evaluator, whose top-1 mapping "
                  "(classifier_prediction) rejects the merged evaluation id 'merged:standard_dressing_forceps+standard_tissue_forceps_toothed'; "
                  "a correct merged top-1 was scored wrong (L1 / L2 / Macro-F1; ranks and MRR were right)",
           "fix": "eval_phase12v2k.kb_view: merged evaluation id -> its first member KB type before scoring (round trip checked on every ranking)",
           "pre_fix_results_kept": ["reports/phase12v2k_results_prefix.json", "reports/phase12v2k_results_prefix.md"], "runs": {}}
    changed = 0
    for ek in x.c1["encoders"]:
        for mode in ("V01", "V02", "V03"):
            tr = x.traces(ek, mode)
            for stage, ids0 in (("A", x.A), ("B", x.B)):
                ids = [s for s in ids0 if s in tr and s in x.gtl]
                row = {}
                for m in ("M00",) + SEM + FUSED:
                    rk = x.rankings(ek, mode, m)
                    a0, _ = EVV.metrics(rk, ids, x.gtl, x.gt, x.tax, x.c["evaluation"]["ks"], fixed=False)
                    a1, _ = EVV.metrics(rk, ids, x.gtl, x.gt, x.tax, x.c["evaluation"]["ks"], fixed=True)
                    b0, b1 = round(a0["L2_acc"] * len(ids)), round(a1["L2_acc"] * len(ids))
                    if b0 != b1 or abs(a0["L2_macro_f1"] - a1["L2_macro_f1"]) > 1e-9:
                        row[m] = {"L2_correct_before": b0, "L2_correct_after": b1, "macro_f1_before": r4(a0["L2_macro_f1"]), "macro_f1_after": r4(a1["L2_macro_f1"])}
                        changed += 1
                out["runs"][f"{ek}/{mode}/{stage}"] = row
    out["method_runs_changed"] = changed
    return out


# ============================================================================================ 2. engineering
def tokenizers(x: Ctx):
    from transformers import AutoTokenizer
    e = x.c["text_encoders"]["bge"]
    bdir = MM.bge_model_dir(e["model_id"], e["revision"])
    bt = AutoTokenizer.from_pretrained(bdir, local_files_only=True)
    sig = x.enc("siglip2")
    sig._load()
    return bdir, bt, sig._model.processor.tokenizer


def sec_engineering(x: Ctx) -> dict:
    pub = {}
    ek = "bge"
    enc = x.enc(ek)
    bdir, bt, st = tokenizers(x)
    pool = json.loads((Path(bdir) / "1_Pooling" / "config.json").read_text()) if (Path(bdir) / "1_Pooling" / "config.json").exists() else {}
    tr = x.traces("bge", "V01")
    queries = [tr[s]["query"]["flat"] for s in x.B]
    qv = enc.encode(queries, query=True)
    orig = Path(resolve_path(x.c["outputs"]["cache"])) / "text" / "text_emb_bge.npz"
    diff = None
    if orig.exists() and not x.mock:
        z = np.load(orig, allow_pickle=False)
        oc = dict(zip(z["keys"].tolist(), z["vecs"]))
        ks = [MM.MT.tsha(MM.MT.BGE_QUERY_PREFIX + q) for q in queries]
        pairs = [(oc[k], v) for k, v in zip(ks, qv) if k in oc]
        diff = {"compared": len(pairs), "max_abs_difference": r4(max(float(np.max(np.abs(a - b))) for a, b in pairs)) if pairs else None}
    pub["encoder"] = {"model": x.c["text_encoders"]["bge"]["model_id"], "revision": x.c["text_encoders"]["bge"]["revision"][:8],
                      "model_card_pooling_cls": pool.get("pooling_mode_cls_token"), "code_pooling": "CLS (last_hidden_state[:, 0])",
                      "l2_norm_min_max": [r4(np.linalg.norm(qv, axis=1).min()), r4(np.linalg.norm(qv, axis=1).max())],
                      "query_prefix_on_queries_only": True, "similarity": "dot product of L2-normalised vectors (cosine)",
                      "phase12_cache_vs_fresh_encoding": diff}
    # sort direction, candidate mapping
    viol = Counter()
    for (ek2, mode) in [("bge", "V01"), ("bge", "V02"), ("bge", "V03"), ("siglip2", "V01")]:
        for s, t in x.traces(ek2, mode).items():
            c = t["candidates"]
            for m in ("M02", "M03", "K00", "K01", "K02", "M04"):
                if t["signal"][m]:
                    sc = [t["scores"][m][c.index(e)] for e in t["orders"][m]]
                    sc = [v if v is not None else float("-inf") for v in sc]
                    viol[f"{m}_order_not_score_descending"] += any(sc[i] < sc[i + 1] for i in range(len(sc) - 1))
                    viol["ties_at_trace_rounding"] += G.sem_order(c, t["scores"][m]) != t["orders"][m]
            if t["signal"]["M05"]:
                sc = t["scores"]["M05"]
                viol["M05_top1_not_max_S03"] += sc[c.index(t["orders"]["M05"][0])] < max(sc) - 1e-9
            viol["records_checked"] += 1
    pub["order_checks"] = dict(viol)
    pub["member_mapping_errors"] = sum(x.tax["eval_type"].get(m) != e for e, ms in x.C["members"].items() for m in ms)
    # text format, length, truncation
    cand_types = sorted(x.C["members"])
    docs = [x.T[e]["K02"] for e in cand_types if x.T[e]["K02"]]
    blen = [len(bt(MM.MT.BGE_QUERY_PREFIX + q)["input_ids"]) for q in queries]
    slen = [len(st(q.lower())["input_ids"]) for q in queries]
    dblen = [len(bt(d)["input_ids"]) for d in docs]
    dslen = [len(st(d.lower())["input_ids"]) for d in docs]
    desc_chars, phr_chars, unk = [], [], 0
    bg = 0
    for s in x.B:
        m = x.merged(s, "V01")
        dtext = " ".join(m[p]["description"] for p in V.PARTS if m[p]["description"])
        ptext = "; ".join(V.render(p, a, v["value"]) for p in V.PARTS for a, v in m[p]["attributes"].items() if D.definitive(v["value"]))
        desc_chars.append(len(dtext))
        phr_chars.append(len(ptext))
        unk += ("unknown" in tr[s]["query"]["flat"]) or ("not applicable" in tr[s]["query"]["flat"])
        bg += any(w in dtext.lower() for w in BACKGROUND)
    pub["text"] = {"query_tokens_bge": {"mean": mean(blen), "max": max(blen), "over_512": sum(v > 512 for v in blen)},
                   "query_tokens_siglip2": {"mean": mean(slen), "max": max(slen), "over_64": sum(v > 64 for v in slen),
                                            "mean_share_seen": mean([min(1.0, 64 / v) for v in slen])},
                   "knowledge_K02_tokens_bge": {"docs": len(dblen), "mean": mean(dblen), "max": max(dblen), "over_512": sum(v > 512 for v in dblen)},
                   "knowledge_K02_tokens_siglip2": {"mean": mean(dslen), "max": max(dslen), "over_64": sum(v > 64 for v in dslen)},
                   "query_free_text_share_of_characters": mean([dc / max(1, dc + pc) for dc, pc in zip(desc_chars, phr_chars)]),
                   "knowledge_free_text_share": 0.0,
                   "queries_with_unknown_phrase": unk, "descriptions_mentioning_background": bg, "records": len(x.B),
                   "format_note": "query = lower-cased free-text part descriptions + template attribute phrases; knowledge = template phrases only"}
    # missing knowledge, score scales, knowledge-amount bias, hubs, part baselines
    tb = [tr[s] for s in x.B]
    scal, bias, hub = {}, {}, {}
    for m in SEM:
        rng, sd, xs, ys, win = [], [], [], [], []
        for t in tb:
            sc = [v for v in t["scores"][m] if v is not None]
            if t["signal"][m] and len(sc) >= 2:
                rng.append(max(sc) - min(sc))
                sd.append(float(np.std(sc)))
                win.append(t["orders"][m][0])
            for c, v in zip(t["candidates"], t["scores"][m]):
                if v is not None:
                    xs.append(x.nfacts[c])
                    ys.append(v)
        scal[m] = {"records_with_signal": sum(t["signal"][m] for t in tb), "mean_within_record_range": mean(rng), "mean_within_record_std": mean(sd)}
        bias[m] = G.corr(xs, ys)
        hub[m] = {**G.concentration(win), "most_frequent": [[x.name(e), n, x.nfacts[e]] for e, n in Counter(win).most_common(3)]}
    pub["score_scale"] = scal
    pub["corr_score_vs_candidate_fact_count"] = bias
    pub["semantic_top1_hubs"] = hub
    pub["mean_matchable_facts_per_candidate"] = mean([x.nfacts[c] for t in tb for c in t["candidates"]])
    pub["candidates_without_K02"] = mean([sum(not x.T[c]["K02"] for c in t["candidates"]) / len(t["candidates"]) for t in tb])
    s02_fill = []
    part_base = defaultdict(list)
    win_parts = Counter()
    for t in tb:
        scored_parts = {c: [p for p in t["s02_comparable_parts"] if t["s02_per_part"][p][i] is not None] for i, c in enumerate(t["candidates"])}
        s02_fill.append(sum(not v for v in scored_parts.values()) / len(t["candidates"]))
        for p, vs in t["s02_per_part"].items():
            part_base[p] += [v for v in vs if v is not None]
        if t["signal"]["M04"]:
            win_parts[",".join(scored_parts[t["orders"]["M04"][0]]) or "(median fill)"] += 1
    ov_win, ov_all = [], []
    for t in tb:
        if t["signal"]["M04"] and "overall" in t["s02_comparable_parts"]:
            has = {c: t["s02_per_part"]["overall"][i] is not None for i, c in enumerate(t["candidates"])}
            ov_win.append(has[t["orders"]["M04"][0]])
            ov_all.append(float(np.mean(list(has.values()))))
    pub["s02_overall_part_bias"] = {"records_with_overall_comparable": len(ov_win), "winner_has_overall_knowledge": mean(ov_win),
                                    "candidates_with_overall_knowledge": mean(ov_all)}
    pub["s02"] = {"mean_share_of_candidates_median_filled": mean(s02_fill),
                  "mean_cosine_per_part": {p: mean(v) for p, v in part_base.items()},
                  "winner_scored_on_parts": dict(win_parts.most_common(8))}
    fus = {}
    for m in FUSED:
        fus[m] = {"top1_changed": r4(np.mean([t["orders"][m][0] != t["orders"]["M00"][0] for t in tb])),
                  "mean_position_change": mean([G.displacement(t["orders"]["M00"], t["orders"][m]) for t in tb])}
    fus["selective_applied"] = r4(np.mean([t["selective"]["applied"] for t in tb]))
    pub["fusion_rank_change"] = fus
    pub["self_retrieval"] = {ek2: self_retrieval(x, ek2) for ek2 in x.c1["encoders"]}
    pub["attribute_contrast"] = attribute_contrast(x)
    return pub


def self_retrieval(x: Ctx, ek: str) -> dict:
    """Engineering sanity only (never a recognition result): knowledge texts retrieving themselves."""
    enc = x.enc(ek)
    types = [e for e in sorted(x.T) if x.T[e]["K02"]]
    docs = [x.T[e]["K02"] for e in types]
    dv = enc.encode(docs)
    qv = enc.encode(docs, query=True)
    sim = qv @ dv.T
    top1 = [types[int(np.argmax(sim[i]))] == types[i] for i in range(len(types))]
    dup = Counter(docs)
    # vocab phrases only (type-level facts, rendered) as the query
    ph = {}
    for e in types:
        p = sorted({f["text"] for f in x.kn[e]["facts"] if KI.matchable(f) and f["vocab"] and f["level"] != "variant"})
        if p:
            ph[e] = "; ".join(p)
    pt = sorted(ph)
    pv = enc.encode([ph[e] for e in pt], query=True)
    psim = pv @ dv.T
    prank = [int((psim[i] > psim[i, types.index(e)]).sum()) + 1 for i, e in enumerate(pt)]
    pc = Counter(ph.values())
    uniq = [r for e, r in zip(pt, prank) if pc[ph[e]] == 1]
    # within the frozen top 10 of every dev record: each candidate's own text as the query
    tr = x.traces("bge", "V01")
    wr = []
    for s in x.B:
        cs = [c for c in tr[s]["candidates"] if x.T[c]["K02"]]
        if len(cs) < 2:
            continue
        cv = enc.encode([x.T[c]["K02"] for c in cs])
        cq = enc.encode([x.T[c]["K02"] for c in cs], query=True)
        sm = cq @ cv.T
        wr += [int(np.argmax(sm[i])) == i for i in range(len(cs))]
    return {"types_with_text": len(types), "identical_texts_shared_by_types": sum(v for v in dup.values() if v > 1),
            "own_text_top1": r4(np.mean(top1)), "phrase_only_query": {"types": len(pt), "top1": r4(np.mean([r == 1 for r in prank])), "mean_rank": mean(prank),
                                  "types_with_a_unique_phrase_set": len(uniq), "unique_top1": r4(np.mean([r == 1 for r in uniq])) if uniq else None,
                                  "unique_mean_rank": mean(uniq)},
            "within_top10_own_text_top1": r4(np.mean(wr)) if wr else None, "note": "engineering sanity only, not a recognition result"}


def attribute_contrast(x: Ctx) -> dict:
    """Can the encoder tell the key visual attribute values apart? (a) phrase vs phrase with only the value changed;
    (b) in context: for every observed definitive attribute and candidate pair (A documents the observed value, B documents
    only another value): is A's knowledge text closer than B's, with the single phrase as the query and with the real query."""
    out = {}
    for ek in x.c1["encoders"]:
        enc = x.enc(ek)
        ps, ex = [], {}
        for p, atts in V.SCHEMA.items():
            for a, vals in atts.items():
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        u, w = enc.encode([V.render(p, a, vals[i]), V.render(p, a, vals[j])])
                        ps.append(float(u @ w))
                        if (p, a) in KEY_ATTRS:
                            ex[f"{p}.{a}: {vals[i]} vs {vals[j]}"] = r4(float(u @ w))
        tr = x.traces(ek, "V01")
        single, full, n = [], [], 0
        for s in x.B:
            t = tr[s]
            cs = t["candidates"]
            st = {c: KI.structured(x.kn[c]) for c in cs}
            obs = {tuple(k.split(".", 1)): v for k, v in t["observed"].items()}
            for key, val in obs.items():
                sup = [c for c in cs if st[c].get(key, {}).get(val)]
                oth = [c for c in cs if st[c].get(key) and not st[c][key].get(val)]
                if not sup or not oth:
                    continue
                q = V.render(key[0], key[1], val)
                qv = enc.encode([q], query=True)[0]
                for A in sup:
                    for Bc in oth:
                        if not x.T[A]["K02"] or not x.T[Bc]["K02"]:
                            continue
                        da, db = enc.encode([x.T[A]["K02"], x.T[Bc]["K02"]])
                        single.append(float(qv @ da) > float(qv @ db))
                        fa, fb = t["scores"]["M03"][cs.index(A)], t["scores"]["M03"][cs.index(Bc)]
                        if fa is not None and fb is not None:
                            full.append(fa > fb)
                        n += 1
        out[ek] = {"value_swapped_phrase_cosine": {"pairs": len(ps), "mean": mean(ps), "min": r4(min(ps)), "max": r4(max(ps)), "key_attributes": ex},
                   "in_context_pairs": n, "single_phrase_query_prefers_supporting_candidate": mean(single),
                   "real_query_prefers_supporting_candidate": mean(full)}
    return out


# ============================================================================================ 3. descriptions
def sec_descriptions(x: Ctx) -> dict:
    pub = {}
    enc = x.enc("bge")
    seen, keys = set(), []
    for s in x.B:
        k = x.man["records"][s]["top"]
        if k not in seen and ("top", k) in x.calls:
            seen.add(k)
            keys.append((k, s))
    lab = [x.g[s] for _, s in keys]
    grp = [x.gt[s]["folder"] for _, s in keys]
    fam = [x.family(x.g[s]) for _, s in keys]
    merged = [D.merge("V01", {"top": x.calls[("top", k)]}) for k, _ in keys]
    variants = {"full": [D.query_texts(m)["flat"] for m in merged],
                "description_only": [D.query_texts(G.strip(m, attributes=False))["flat"] for m in merged],
                "phrases_only": [D.query_texts(G.strip(m, descriptions=False))["flat"] for m in merged],
                "working_end_only": [D.query_texts(m)["parts"].get("working_end", "") for m in merged]}
    chance = sum((v / len(lab)) ** 2 for v in Counter(lab).values())
    sims = {}
    for vk, texts in variants.items():
        vecs = enc.encode(texts)
        sims[vk] = {"pair_similarity": G.pair_similarity(vecs, lab, grp, fam), "nn_class_accuracy_other_instrument": G.nn_accuracy(vecs, lab, grp),
                    "nn_family_accuracy_other_instrument": G.nn_accuracy(vecs, fam, grp)}
    pub["images"] = len(keys)
    pub["classes"] = len(set(lab))
    pub["nn_chance_class"] = r4(chance)
    pub["nn_chance_family"] = r4(sum((v / len(fam)) ** 2 for v in Counter(fam).values()))
    pub["embedding"] = sims
    att = {}
    general_obs, all_obs = 0, 0
    for p in V.PARTS:
        for a in V.SCHEMA[p]:
            vals = [m[p]["attributes"].get(a, {}).get("value", "unknown") for m in merged]
            cnt = Counter(vals)
            maj = cnt.most_common(1)[0]
            dfn = [v for v in vals if D.definitive(v)]
            att[f"{p}.{a}"] = {"values": dict(cnt), "majority_share": r4(maj[1] / len(vals)), "unknown_share": r4(cnt["unknown"] / len(vals)),
                               "nmi_class": r4(G.nmi(vals, lab)), "nmi_family": r4(G.nmi(vals, fam)), "general": maj[1] / len(vals) >= 0.8}
            all_obs += len(dfn)
            general_obs += len(dfn) if maj[1] / len(vals) >= 0.8 else 0
    pub["attributes"] = att
    pub["general_attribute_share_of_definitive_observations"] = r4(general_obs / max(1, all_obs))
    pub["attributes_general"] = sorted(k for k, v in att.items() if v["general"])
    pub["attributes_top_nmi_class"] = [[k, v["nmi_class"]] for k, v in sorted(att.items(), key=lambda kv: -kv[1]["nmi_class"])[:6]]
    tr = x.traces("bge", "V01")
    ev = [len(tr[s]["s03_evidence"]) for s in x.B]
    pub["records_with_a_discriminative_observation"] = r4(np.mean([e > 0 for e in ev]))
    pub["mean_discriminative_observations"] = mean(ev)
    pub["mean_definitive_observations"] = mean([len(tr[s]["observed"]) for s in x.B])
    res = read_json(resolve_path(x.c["outputs"]["public_results"]))
    pub["unknown_rate_by_call"] = {k: r4(v["unknown"] / max(1, v["attributes"])) for k, v in res["description_audit"].items()}
    pub["controls"] = res["controls"]
    fa = defaultdict(Counter)
    for k, v in (res.get("faithfulness_stage_A") or {}).items():
        fa[k.split(":")[0]].update(v)
    pub["faithfulness_stage_A_by_condition"] = {k: dict(v) for k, v in sorted(fa.items())}
    cons = res.get("consistency_same_instrument") or {}
    pub["same_instrument_agreement"] = r4(sum(v["agree"] for v in cons.values()) / max(1, sum(v["pairs"] for v in cons.values())))
    return pub


# ============================================================================================ 4. knowledge
def sec_knowledge(x: Ctx) -> tuple[dict, dict]:
    pub, loc = {}, {}
    tr = x.traces("bge", "V01")
    prof = [G.knowledge_profile(tr[s]["candidates"], x.kn, {tuple(k.split(".", 1)): v for k, v in tr[s]["observed"].items()}) for s in x.B]
    agg = {k: mean([p[k] for p in prof]) for k in prof[0] if k != "n_facts"}
    pub["per_record_mean"] = agg
    lv = Counter()
    for s in x.B:
        for e in tr[s]["s03_evidence"]:
            for v in e["support"]:
                if v:
                    lv["type" if v >= 1 else "variant"] += 1
    pub["s03_support_by_level"] = dict(lv)
    lev = Counter(f["level"] for e in x.C["members"] for f in x.kn[e]["facts"])
    pub["facts_by_level_in_candidate_types"] = dict(lev)
    pub["product_or_manufacturer_facts_in_K02"] = sum(any(f["level"] in ("product", "manufacturer") and f["text"] in x.T[e]["K02"].split("; ") and not
                                                          any(KI.matchable(g2) and g2["text"] == f["text"] for g2 in x.kn[e]["facts"]) for f in x.kn[e]["facts"])
                                                      for e in x.C["members"])
    # knowledge amount and the S03 / S01 winners (GT-free)
    most = []
    for s in x.B:
        t = tr[s]
        if t["signal"]["M05"]:
            nk = {c: len(KI.structured(x.kn[c])) for c in t["candidates"]}
            most.append(nk[t["orders"]["M05"][0]] == max(nk.values()))
    pub["s03_top1_is_candidate_with_most_documented_attributes"] = mean(most)
    # GT-based diagnosis (evaluation only)
    gtr, wmore, gmiss = [], [], []
    for s in x.B:
        t = tr[s]
        g = x.g[s]
        if g not in t["candidates"]:
            continue
        nf = sorted((x.nfacts[c] for c in t["candidates"]), reverse=True)
        gtr.append(nf.index(x.nfacts[g]) + 1)
        w = t["orders"]["M05"][0]
        if t["signal"]["M05"] and w != g:
            wmore.append(len(KI.structured(x.kn[w])) > len(KI.structured(x.kn[g])))
        stg = KI.structured(x.kn[g])
        for e in t["s03_evidence"]:
            key = tuple(e["attribute"].split(".", 1))
            gmiss.append(not stg.get(key))
    pub["gt_based"] = {"gt_fact_count_rank_in_top10_mean": mean(gtr), "wrong_s03_winner_documents_more_attributes_than_gt": mean(wmore),
                       "discriminative_observations_gt_undocumented": mean(gmiss)}
    # level effect probe: re-score with type-level knowledge only (diagnostic, not adopted)
    enc = x.enc("bge")
    kt = {e: G.type_only(k) for e, k in x.kn.items()}
    ok = defaultdict(list)
    for s in x.B:
        t = tr[s]
        res = PL.record(t["candidates"], {c: kt[c] for c in t["candidates"]}, x.merged(s, "V01"), enc, x.c["matching"])
        for m in SHOWN:
            ok[m].append(res["orders"][m][0] == x.g[s])
        loc[s] = {m: res["orders"][m][0] == x.g[s] for m in SHOWN}
    pub["probe_type_level_knowledge_L2"] = {m: r4(np.mean(v)) for m, v in ok.items()}
    return pub, loc


# ============================================================================================ 5. oracle
def sec_oracle(x: Ctx, reviews: list[str]) -> tuple[dict, dict]:
    E11 = __import__("eval_phase11b")
    import phase11a2_prepare as PP
    human = E11.human_records(PP.cfg(), reviews)
    m11 = read_json(resolve_path(x.c["stages"]["A"]["manifest"]))
    id2 = {it["id"]: it for it in m11["items"]}
    enc = x.enc("bge")
    setting = x.c1["oracle"]["setting"]
    pub, loc = {"label": x.c1["oracle"]["label"], "setting": setting, "mapped_attributes": sorted(EVV.HUMAN_MAP)}, {}
    for cond, spec in x.c1["oracle"]["conditions"].items():
        agg = defaultdict(lambda: defaultdict(list))
        nobs = []
        for iid, rec in sorted((human.get(cond) or {}).items()):
            it = id2.get(iid)
            if not it:
                continue
            s = it["sample_id"]
            r = x.man["records"][s]
            cands = x.C["records"][s][setting]["top_k"]
            H = G.human_merged(rec.get("obs"), EVV.HUMAN_MAP)
            hk = G.observed_keys(H)
            nobs.append(len(hk))
            if spec["qwen"] == "side_only":
                sc = x.calls.get(("side", "side:" + (r["side"] or "")))
                Q = D.merge("V01", {"top": sc}) if sc else D.merge("V01", {})
            else:
                Q = x.merged(s, spec["qwen"])
            variants = {"human": H, "qwen_same_attributes": G.strip(Q, descriptions=False, keys=hk), "qwen_phrases": G.strip(Q, descriptions=False), "qwen_full": Q}
            row = {"sample_id": s, "pair": it["pair"], "human_observed": {f"{p}.{a}": v for (p, a), v in D.observed(H).items()},
                   "qwen_same_attributes": {f"{p}.{a}": v for (p, a), v in D.observed(variants["qwen_same_attributes"]).items()}}
            for vk, mq in variants.items():
                res = PL.record(cands, {c: x.kn[c] for c in cands}, mq, enc, x.c["matching"])
                for m in SHOWN:
                    agg[vk][m].append(res["orders"][m][0] == x.g[s])
                agg[vk]["_signal_M05"].append(res["trace"]["signal"]["M05"])
                row[vk] = {m: res["orders"][m][0] for m in SHOWN}
            loc[f"{cond}:{iid}"] = row
        out = {"items": len(nobs), "items_with_a_human_definitive_mapped_attribute": sum(n > 0 for n in nobs)}
        pairs = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        for k, row in loc.items():
            if not k.startswith(cond + ":"):
                continue
            g = x.g[row["sample_id"]]
            b0 = row["human"]["M00"] == g
            for vk in ("human", "qwen_same_attributes"):
                for m in ("M05", "M08", "M09"):
                    c1 = row[vk][m] == g
                    z = pairs[f"{row['pair']}/{vk}"][m]
                    z[0] += c1
                    z[1] += (not b0) and c1
                    z[2] += b0 and not c1
        out["by_pair"] = {k: {m: {"correct": v[0], "corrected": v[1], "broken": v[2]} for m, v in d.items()} | {"M00": sum(
            1 for kk, row in loc.items() if kk.startswith(cond + ":") and row["pair"] == k.split("/")[0] and row["human"]["M00"] == x.g[row["sample_id"]])}
                          for k, d in sorted(pairs.items())}
        for vk, d in agg.items():
            base = d["M00"]
            out[vk] = {m: {"correct": int(sum(v)), "corrected": int(sum((not b) and c for b, c in zip(base, v))), "broken": int(sum(b and (not c) for b, c in zip(base, v)))}
                       for m, v in d.items() if not m.startswith("_")}
            out[vk]["s03_signal"] = int(sum(d["_signal_M05"]))
        pub[cond] = out
    return pub, loc


# ============================================================================================ 6. candidate scores and corrections
def sec_scores(x: Ctx) -> tuple[dict, dict]:
    pub, loc = {}, {}
    for ek, mode in (("bge", "V01"), ("bge", "V02"), ("bge", "V03F"), ("siglip2", "V01")):
        tr = x.traces(ek, mode)
        ids = [s for s in x.B if s in tr]
        cands = [tr[s]["candidates"] for s in ids]
        gts = [x.g[s] for s in ids]
        run = {"n": len(ids), "gt_in_top10": sum(g in c for c, g in zip(cands, gts)), "random_order_top1": r4(G.random_top1(cands, gts)),
               "M00_top1": r4(np.mean([c[0] == g for c, g in zip(cands, gts)]))}
        for m in SEM:
            rk, rnd, gp, ok = [], [], [], []
            for s in ids:
                t = tr[s]
                g = x.g[s]
                if g not in t["candidates"] or not t["signal"][m]:
                    continue
                rk.append(G.rank_of(G.sem_order(t["candidates"], t["scores"][m]), g))
                rnd.append((len(t["candidates"]) + 1) / 2)
                gp.append(G.gap(t["candidates"], t["scores"][m], g))
                ok.append(t["orders"][m][0] == g)
            run[m] = {"records": len(rk), "gt_mean_semantic_rank": mean(rk), "random_mean_rank": mean(rnd), "gt_semantic_top1": mean(ok),
                      "mean_gap_gt_minus_best_wrong": mean(gp), "gap_positive": mean([v > 0 for v in gp if v is not None])}
        parts = {}
        for p in V.PARTS:
            dif, top = [], []
            for s in ids:
                t = tr[s]
                g = x.g[s]
                vs = t["s02_per_part"].get(p)
                if not vs or g not in t["candidates"] or vs[t["candidates"].index(g)] is None:
                    continue
                gi = t["candidates"].index(g)
                wr = [v for i, v in enumerate(vs) if i != gi and v is not None]
                if wr:
                    dif.append(vs[gi] - float(np.mean(wr)))
                    top.append(vs[gi] >= max(wr))
            parts[p] = {"records": len(dif), "gt_minus_mean_wrong": mean(dif), "gt_highest": mean(top)}
        run["s02_parts"] = parts
        pub[f"{ek}/{mode}"] = run
    # corrected / broken of the fused methods (primary run) and who gets broken
    tr = x.traces("bge", "V01")
    med = float(np.median([x.nfacts[x.g[s]] for s in x.B]))
    sub = {}
    for m in FUSED:
        cb = {"corrected": [], "broken": []}
        grp = defaultdict(lambda: [0, 0])
        for s in x.B:
            t = tr[s]
            g = x.g[s]
            o0, o1 = t["orders"]["M00"][0] == g, t["orders"][m][0] == g
            if not o0 and o1:
                cb["corrected"].append(s)
            if o0:
                broke = not o1
                if broke:
                    cb["broken"].append(s)
                for k, v in (("gt_facts_le_median", x.nfacts[g] <= med), ("gt_facts_gt_median", x.nfacts[g] > med),
                             ("gt_without_working_end_knowledge", "working_end" not in x.T[g]["K03"]), ("gt_with_working_end_knowledge", "working_end" in x.T[g]["K03"]),
                             ("no_discriminative_observation", not t["s03_evidence"]), ("with_discriminative_observation", bool(t["s03_evidence"]))):
                    if v:
                        grp[k][0] += broke
                        grp[k][1] += 1
        sub[m] = {"corrected": len(cb["corrected"]), "broken": len(cb["broken"]),
                  "broken_rate_among_M00_correct": {k: {"broken": a, "n": n, "rate": r4(a / n) if n else None} for k, (a, n) in sorted(grp.items())}}
        loc[m] = cb
    pub["fused_corrections_bge_V01"] = sub
    pub["gt_fact_count_median"] = med
    return pub, loc


# ============================================================================================ 7. probes (query variants)
def sec_probes(x: Ctx) -> dict:
    enc = x.enc("bge")
    tr = x.traces("bge", "V01")
    out = {}
    for vk, kw in (("phrases_only", {"descriptions": False}), ("description_only", {"attributes": False})):
        ok = defaultdict(list)
        for s in x.B:
            t = tr[s]
            res = PL.record(t["candidates"], {c: x.kn[c] for c in t["candidates"]}, G.strip(x.merged(s, "V01"), **kw), enc, x.c["matching"])
            for m in SHOWN:
                ok[m].append(res["orders"][m][0] == x.g[s])
        out[vk] = {m: r4(np.mean(v)) for m, v in ok.items()}
    out["as_run"] = {m: r4(np.mean([tr[s]["orders"][m][0] == x.g[s] for s in x.B])) for m in SHOWN}
    return out


# ============================================================================================ page
def thumb(img, w=300):
    im = img.copy()
    im.thumbnail((w, w))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=80)
    return f"<img src='data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}'>"


def page(x: Ctx, root: Path, local: dict, path: Path) -> None:
    from surgir_bench.kave import inputs as IN
    esc = lambda v: html.escape(str(v if v is not None else ""))  # noqa: E731
    tr = x.traces("bge", "V01")
    trf = x.traces("bge", "V03F")
    body = []
    for s in x.A + [s for s in x.B if s not in set(x.A)]:
        t = tr[s]
        g = x.g[s]
        rec = x.man["records"][s]
        im = x.man["images"][rec["top"]]
        top = IN.load_clean(root / im["top"]["path"])
        pics = [thumb(top)]
        if (im.get("crop") or {}).get("box"):
            pics.append(thumb(IN.make_crop(top, im["crop"]["box"], 1000)[0]))
        if rec.get("side"):
            pics.append(thumb(IN.load_clean(root / x.man["images"]["side:" + rec["side"]]["side"]["path"])))
        c = t["candidates"]
        rows = []
        for i, e in enumerate(c):
            pp = {p: v[i] for p, v in t["s02_per_part"].items()}
            rows.append(f"<tr class='{'gt' if e == g else ''}'><td>{i + 1}</td><td>{esc(x.name(e))}</td><td>{x.nfacts[e]}</td>"
                        f"<td>{'<br>'.join(f'<b>{esc(p)}</b>: {esc(v)}' for p, v in x.T[e]['K03'].items())}</td>"
                        f"<td>{esc(t['scores']['M03'][i])}</td><td>{esc(pp)}</td><td>{esc(t['scores']['M04'][i])}</td><td>{esc(t['scores']['M05'][i])}</td>"
                        + "".join(f"<td>{t['orders'][m].index(e) + 1}</td>" for m in SHOWN[1:]) + "</tr>")
        diag = {"GT M00 rank": G.rank_of(c, g), **{f"GT {m} semantic rank": G.rank_of(G.sem_order(c, t["scores"][m]), g) for m in ("M03", "M04", "M05")},
                "S01 gap (GT - best wrong)": r4(G.gap(c, t["scores"]["M03"], g)), "definitive observations": len(t["observed"]),
                "discriminative observations (S03)": len(t["s03_evidence"]), "S02 comparable parts": t["s02_comparable_parts"],
                **{f"{m} top-1": ("✓" if t["orders"][m][0] == g else "✗") for m in SHOWN}}
        if s in trf:
            diag["V03F (fixed TopCam candidates) M00 / M08 / M09 top-1"] = " / ".join("✓" if trf[s]["orders"][m][0] == g else "✗" for m in ("M00", "M08", "M09"))
        if s in local.get("baseline", {}).get("stage_A", {}):
            b = local["baseline"]["stage_A"][s]
            diag["dual F-T02 GT rank / top-1"] = f"{b['dual_rank']} / {x.name(b['dual_top1'])}"
        for k, v in sorted(local.get("oracle", {}).items()):
            if v["sample_id"] == s:
                diag[f"oracle {k.split(':')[0]} human {v['human_observed']} / Qwen {v['qwen_same_attributes']} -> M05 top-1"] = (
                    f"human {x.name(v['human']['M05'])} · Qwen same attrs {x.name(v['qwen_same_attributes']['M05'])}")
        q = t["query"]
        body.append(f"<section><h3>{esc(s)} · stage {'/'.join(rec['stages'])} · GT {esc(x.name(g))}</h3><div>{''.join(pics)}</div>"
                    f"<p><b>Query parts</b>:<br>{'<br>'.join(f'<b>{esc(p)}</b>: {esc(v)}' for p, v in q['parts'].items())}</p>"
                    f"<p><b>Diagnosis</b>: {' · '.join(f'{esc(k)}: {esc(v)}' for k, v in diag.items())}</p>"
                    f"<p><b>S03 evidence</b>: {esc(t['s03_evidence'])}</p>"
                    "<table><tr><th>#</th><th>candidate</th><th>facts</th><th>part knowledge (K03)</th><th>S01</th><th>S02 parts</th><th>S02</th><th>S03</th>"
                    + "".join(f"<th>{m}</th>" for m in SHOWN[1:]) + f"</tr>{''.join(rows)}</table></section>")
    css = ("body{font-family:-apple-system,sans-serif;margin:16px} img{max-width:300px;margin:2px} table{border-collapse:collapse;font-size:12px}"
           "td,th{border:1px solid #ccc;padding:3px;vertical-align:top} tr.gt{background:#eef8ee} section{border-top:2px solid #333;margin-top:18px}")
    path.write_text(f"<!doctype html><meta charset='utf-8'><title>Phase 12.1 V2K diagnosis</title><style>{css}</style>"
                    f"<h1>Phase 12.1 V2K failure analysis · bge · V01</h1><p>Local diagnostic page (dataset images, GT, knowledge): never committed. "
                    f"Stage A = 28 exposed items (historical diagnostic), then all dev_v2 records. Green row = GT.</p>{''.join(body)}")


# ============================================================================================ main
def md_report(res: dict) -> str:
    b = res["baseline"]
    f = res["evaluator_fix"]
    L = ["# Phase 12.1 V2K failure analysis (aggregates)", "", res["label"], "", "## 0. Program error found and fixed", "", f"Bug: {f['bug']}.", f"Fix: {f['fix']}.",
         f"Pre-fix results kept: {f['pre_fix_results_kept']}. Method runs whose L2 changed: {f['method_runs_changed']}.", "",
         "| run | method | L2 correct before | after | Macro-F1 before | after |", "|---|---|---|---|---|---|"]
    for run, row in f["runs"].items():
        for m, v in row.items():
            L.append(f"| {run} | {m} | {v['L2_correct_before']} | {v['L2_correct_after']} | {v['macro_f1_before']} | {v['macro_f1_after']} |")
    L += ["", "## 1. Baseline consistency", ""]
    L.append(f"Candidate sources unchanged since prepare: {all(v['unchanged_since_prepare'] for v in b['candidate_sources'].values())}; "
             f"rebuilt from source: {b['candidates_rebuilt_from_source']}; pairing: {b['pairing']}; join / mapping: {b['join_and_mapping']}.")
    L.append(f"Reported dev_v2 first-stage L2 re-derived: {b['reported_first_stage_dev']}.")
    L.append(f"TopCam ranking file vs 10B.0 T05__top (top 10 identical): {b['topcam_file_vs_10B0_T05_top']}.")
    L += ["", "| stage / setting | n | top-1 correct | GT in top 10 | mean GT rank | top-1 concentration | most frequent top-1 |", "|---|---|---|---|---|---|---|"]
    for k, v in b["first_stage"].items():
        if "agreement" in k:
            continue
        L.append(f"| {k} | {v['n']} | {v['top1_correct']} | {v['gt_in_top10']} | {v['mean_gt_rank']} | {v['top1_concentration']['top_share']} | {v['most_frequent_top1']} |")
    L.append("")
    L.append(f"Agreement of the two first stages: A {b['first_stage']['A/agreement']}; B {b['first_stage']['B/agreement']}.")
    L += ["", "2 x 2 (descriptions x candidates), L2 correct (corrected / broken vs M00):", "",
          "| encoder / mode | stage | n | M00 | M03 | M04 | M05 | M06 | M07 | M08 | M09 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run, per in b["two_by_two"]["runs"].items():
        for stage, v in per.items():
            cell = lambda m: f"{v[m]['correct']}" + (f" (+{v[m]['corrected']}/-{v[m]['broken']})" if m != "M00" else "")  # noqa: E731
            L.append(f"| {run} | {stage} | {v['M00']['n']} | " + " | ".join(cell(m) for m in SHOWN) + " |")
    e = res["engineering"]
    L += ["", "## 2. Text matching engineering", "", f"Encoder: {e['encoder']}.", f"Order checks: {e['order_checks']}; member mapping errors {e['member_mapping_errors']}.",
          f"Text: {e['text']}.", f"Score scale: {e['score_scale']}.", f"corr(score, candidate fact count): {e['corr_score_vs_candidate_fact_count']}.",
          f"Semantic top-1 hubs: {e['semantic_top1_hubs']}.", f"S02: {e['s02']}.", f"Fusion rank change: {e['fusion_rank_change']}.",
          f"Self-retrieval (sanity only): {e['self_retrieval']}.", f"Attribute contrast: {e['attribute_contrast']}."]
    d = res["descriptions"]
    L += ["", "## 3. VLM description discriminability (dev_v2 unique TopCam images)", "",
          f"Images {d['images']}, classes {d['classes']}; 1-NN chance class {d['nn_chance_class']}, family {d['nn_chance_family']}.", "",
          "| text | same instrument | same class, other instrument | same family, other class | other family | 1-NN class | 1-NN family |", "|---|---|---|---|---|---|---|"]
    for k, v in d["embedding"].items():
        ps = v["pair_similarity"]
        L.append(f"| {k} | " + " | ".join(str(ps.get(c, {}).get("mean")) for c in ("same_instrument", "same_class_other_instrument", "same_family_other_class", "other_family"))
                 + f" | {v['nn_class_accuracy_other_instrument']} | {v['nn_family_accuracy_other_instrument']} |")
    L += ["", f"General attributes (majority value >= 80 %): {d['attributes_general']}; share of definitive observations on them {d['general_attribute_share_of_definitive_observations']}.",
          f"Highest NMI with class: {d['attributes_top_nmi_class']}.", f"Records with a discriminative observation {d['records_with_a_discriminative_observation']}; "
          f"mean discriminative / definitive observations {d['mean_discriminative_observations']} / {d['mean_definitive_observations']}.",
          f"UNKNOWN rate by call: {d['unknown_rate_by_call']}; controls: {d['controls']}; same-instrument agreement {d['same_instrument_agreement']}.",
          f"Faithfulness vs the AI-assisted human review (stage A): {d['faithfulness_stage_A_by_condition']}."]
    k = res["knowledge"]
    L += ["", "## 4. Knowledge discriminability (frozen TopCam top 10, dev_v2)", "", f"Per record (mean): {k['per_record_mean']}.",
          f"S03 support by level: {k['s03_support_by_level']}; facts by level (candidate types): {k['facts_by_level_in_candidate_types']}.",
          f"S03 top-1 is the candidate with most documented attributes: {k['s03_top1_is_candidate_with_most_documented_attributes']}.",
          f"GT-based: {k['gt_based']}.", f"Probe, type-level knowledge only (L2): {k['probe_type_level_knowledge_L2']}."]
    o = res["oracle"]
    L += ["", "## 5. Human-observation oracle (stage A, fixed TopCam top 10)", "", o["label"], "",
          "| condition | query | items (with a mapped human value) | M00 | M03 | M05 | M06 | M08 | M09 |", "|---|---|---|---|---|---|---|---|---|"]
    for cond in ("E01", "E02", "E03", "E04"):
        v = o.get(cond) or {}
        for vk in ("human", "qwen_same_attributes", "qwen_phrases", "qwen_full"):
            if vk in v:
                cell = lambda m: f"{v[vk][m]['correct']} (+{v[vk][m]['corrected']}/-{v[vk][m]['broken']})"  # noqa: E731
                L.append(f"| {cond} | {vk} | {v['items']} ({v['items_with_a_human_definitive_mapped_attribute']}) | " + " | ".join(cell(m) for m in ("M00", "M03", "M05", "M06", "M08", "M09")) + " |")
    s = res["scores"]
    L += ["", "## 6. Candidate scores and corrections (dev_v2)", ""]
    for run, v in s.items():
        if "/" not in run:
            continue
        L.append(f"**{run}**: n {v['n']}, GT in top 10 {v['gt_in_top10']}, random-order top-1 {v['random_order_top1']}, M00 top-1 {v['M00_top1']}.")
        L.append("")
        L.append("| method | records | GT mean semantic rank | random mean rank | GT semantic top-1 | mean gap GT - best wrong | gap > 0 |")
        L.append("|---|---|---|---|---|---|---|")
        for m in SEM:
            w = v[m]
            L.append(f"| {m} | {w['records']} | {w['gt_mean_semantic_rank']} | {w['random_mean_rank']} | {w['gt_semantic_top1']} | {w['mean_gap_gt_minus_best_wrong']} | {w['gap_positive']} |")
        L.append(f"S02 per part (GT - mean wrong, GT highest): {v['s02_parts']}.")
        L.append("")
    L.append(f"Fused corrections (bge V01): {s['fused_corrections_bge_V01']}.")
    L += ["", "## 7. Probes (query variants, bge V01, dev_v2 L2; diagnostic only)", "", f"{res['probes']}."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--review11a2", nargs="*", default=[])
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--mock-encoder", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    a = ap.parse_args()
    a.results = a.results or load_yaml(resolve_path(CONFIG))["results"]
    random.seed(0)
    x = Ctx(a)
    x.out.mkdir(parents=True, exist_ok=True)
    res = {"schema": "phase12_1-diagnosis/v1", "created_at": utc_now(), "git": git_info(), "config_sha256": sha256_file(resolve_path(CONFIG)),
           "label": "Phase 12.1 failure analysis of V2K on existing caches: stage A = 28 exposed items (historical diagnostic); stage B = dev_v2. "
                    "No new Qwen call, no rule or weight selected; GT used for evaluation and diagnosis only.",
           "inputs": {"descriptions_sha256": sha256_file(x.d / "descriptions.jsonl"), "match_manifest_sha256": sha256_file(x.d / "match" / "match_manifest.json"),
                      "index_sha256": x.idx["index_sha256"], "candidates_sha256": sha256_file(resolve_path(x.c["outputs"]["candidates"]))}}
    local = {"contains_answer_key": True}
    res["evaluator_fix"] = sec_evaluator_fix(x)
    res["baseline"], local["baseline"] = sec_baseline(x)
    print("baseline done", flush=True)
    res["engineering"] = sec_engineering(x)
    print("engineering done", flush=True)
    res["descriptions"] = sec_descriptions(x)
    res["knowledge"], local["knowledge_type_level_probe"] = sec_knowledge(x)
    print("descriptions / knowledge done", flush=True)
    if a.review11a2:
        res["oracle"], local["oracle"] = sec_oracle(x, a.review11a2)
    res["scores"], local["fused_corrections"] = sec_scores(x)
    res["probes"] = sec_probes(x)
    x.save()
    write_json(resolve_path(x.c1["outputs"]["public"]), res)
    resolve_path(x.c1["outputs"]["public"]).with_suffix(".md").write_text(md_report(res))
    write_json(resolve_path(x.c1["outputs"]["local"]), local)
    if not a.no_html:
        p = resolve_path(x.c1["outputs"]["html"])
        page(x, resolve_path(a.dataset_root), local, p)
        print(f"-> {p} ({os.path.getsize(p) / 1e6:.1f} MB)")
    print(f"-> {resolve_path(x.c1['outputs']['public'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
