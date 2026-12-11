"""Phase 8 knowledge utilization (dev_v2, dual view; candidate spaces 94 and the 24-type sensitivity) and the HOSPI G3
benchmark (Phase 9B, 5,531 single-instrument frames).

G3: once the phase writes its standardized summary (G3_SUMMARY, all 22 methods scored), that summary is the only G3
source and this adapter adds nothing for G3. Without it, the adapter adds the interim Mac retrieval methods
(B12-B15 / B18-B22) and SERVER_RESULT_NOT_SYNCED placeholders for the server methods."""
from __future__ import annotations

import json
import re

from .. import metrics as MX
from ..common import SIGLIP2, SIGLIP2_TEXT, cand, ds, kb, train, view
from ..methods import R12B_COMP
from . import dig, num

P8_SRC = "wt:phase8-knowledge-utilization:SurgIR_Bench/reports/phase8_eval.json"
P8_MD = "wt:phase8-knowledge-utilization:reports/phase8_final_summary.md"
G3_SRC = "wt:phase8-knowledge-utilization:SurgIR_Bench/reports/hospi_g3_eval.json"
G3_MD = "git:research/hospi-g3-benchmark:reports/hospi_g3_benchmark_results.md"
G3_CSV = "git:research/hospi-g3-benchmark:reports/hospi_g3_results.csv"
G3_SUMMARY = "reports/hospi_g3_registry_summary.json"   # standardized summary (surgir-experiment-result/v1, phase G3)

KVER = {"K01": ("KB v1", False), "K02": ("KB v1 + KB v2", None), "K03": ("KB v1 + KB v3 pre_llm", False),
        "K04": ("KB v1 + KB v3 rules_baseline", False), "K05": ("KB v1 + KB v3 qwen4max", True),
        "K06": ("KB v1 + Text KB 1.0", True)}
TDESC = {"T01": "names only", "T02": "names + aliases", "T03": "names + aliases + global + local morphology",
         "T04": "names + aliases + function", "T05": "names + aliases + morphology + function",
         "T06": "names + aliases + discriminative attributes only", "T07": "T03 + contrast texts (one per same-family pair)",
         "M1": "names + aliases + global morphology only", "M2": "names + aliases + local morphology only"}
ADESC = {"A01": ("compact one-sentence description", "single embedding"), "A02": ("atomic attributes", "embedding mean"),
         "A03": ("atomic attributes", "similarity mean"), "A04": ("atomic attributes", "similarity max"),
         "A05": ("atomic attributes", "top-3 similarity mean"), "A06": ("discriminative attributes", "similarity mean"),
         "A07": ("discriminative attributes", "top-3 similarity mean"), "NP": ("name-preserving fusion", "0.5 S_name + 0.5 S_attr")}
IDESC = {"I-max": "max (R12b rule)", "I-top3": "top-3 mean", "I-mean": "similarity mean", "I-photo": "photographs only",
         "I-illus": "line drawings only"}


def _p8_arm(arm: str) -> dict:
    fused = arm.startswith("F-")
    base = arm[2:] if fused else arm
    canon = None
    fam = "text knowledge (I2T)" if not fused else "global retrieval (I2I + I2T RRF)"
    kbv, llm, desc, role = "KB v1", False, None, "ABLATION"
    comp: dict = {}
    if base in ("R12b", "R13", "R14", "K00") and not fused:
        canon = {"R12b": "SigLIP2 I2I + rotation (R12b)", "R13": "SigLIP2 I2T KB v1 texts (R13)", "R14": "SurgIR-R (R14)",
                 "K00": "SigLIP2 Zero-shot"}[base]
        role = "BASELINE"
    elif base == "K01":
        canon = "SigLIP2 I2T KB v1 texts (R13)" if not fused else "SurgIR-R (R14)"
        role = "BASELINE"
    elif base == "K00" and fused:
        desc, kbv = "SigLIP2 names-only I2T (K00)", "KB v1 (names only)"
    elif base == "T02":
        canon = "Name + Alias I2T (T02)" if not fused else "Name + Alias Global RRF (F-T02)"
        role = "MAIN_METHOD" if fused else "ABLATION"
    elif base == "A07" and fused:
        canon = "Discriminative-attribute Global RRF (F-A07)"
    m = re.match(r"^(CA-)?(K0[2-6])(m?)$", base)
    if canon is None and m:
        kbv, llm = KVER[m.group(2)]
        if m.group(1):
            desc = f"count control A for {m.group(2)}: repeated KB v1 texts, same number of added texts ({kbv} count)"
            kbv = "KB v1 (count-matched repetition)"
            role = "DIAGNOSTIC"
        elif m.group(3):
            desc = f"matched-knowledge control B: {kbv}, field intersection of K04 and K05"
            role = "DIAGNOSTIC"
        else:
            desc = f"{kbv} type texts"
            role = "NEGATIVE_RESULT" if m.group(2) in ("K02", "K03", "K06") else "ABLATION"
    elif canon is None and base in TDESC:
        desc = TDESC[base]
        kbv = "KB v1 names + KB v3 qwen4max claims" if base not in ("T01", "T02") else "KB v1 (names / aliases)"
        llm = base not in ("T01", "T02")
        role = "ABLATION"
    elif canon is None and base in ADESC:
        rep, agg = ADESC[base]
        desc = f"{rep}, aggregation {agg}"
        kbv, llm = "KB v1 names + KB v3 qwen4max claims", True
        comp = dict(text_representation=rep, text_aggregation=agg)
    elif canon is None and base in IDESC:
        desc = f"image aggregation diagnostic: reference {IDESC[base]}"
        fam, role = "global retrieval", "DIAGNOSTIC"
        if base == "I-max":
            canon = "SigLIP2 I2I + rotation (R12b)"
    out = dict(canon=canon, fused=fused, role=role)
    if canon is None:
        lab = (f"RRF(R12b, {desc})" if fused else desc) or arm
        out.update(label=lab, fam=fam, kbv=kbv, llm=llm,
                   comp=dict(SIGLIP2, **SIGLIP2_TEXT, **({} if base.startswith("I-") else dict(global_i2t=f"SigLIP2 I2T: {desc}")),
                             **(R12B_COMP if (fused or base.startswith("I-")) else {}), **comp,
                             **(dict(fusion_method="RRF(R12b, text arm)", rrf_k=60) if fused else {})))
    return out


def ingest(ctx) -> None:
    _phase8(ctx)
    _g3(ctx)


def _phase8(ctx) -> None:
    o = ctx.json(P8_SRC, "P8")
    if not o:
        return
    cmps = o.get("comparisons") or {}
    for space, summ in o["summaries"].items():
        for arm, blk in summ.items():
            meta = _p8_arm(arm)
            comps = ("i2i", "i2t") if (meta["fused"] or arm in ("R14",)) else (("i2i",) if arm.startswith("I-") or arm == "R12b" else ("i2t",))
            fields: dict = {}
            parts = []
            if meta["canon"] is None:
                fields.update(canonical_method_name=f"P8 {arm}: {meta['label']}", method_family=meta["fam"],
                              method_description=meta["label"], uses_llm=meta["llm"], uses_vlm=False)
                parts = [meta["comp"], kb("v1"), train("free")]
                fields["kb_version"] = meta["kbv"]
                fields["text_knowledge_type"] = meta["label"]
            parts.append(cand("kb94_eval") if space == "94" else cand("dev24"))
            role = meta["role"] if space == "94" else "SENSITIVITY"
            c = cmps.get(f"{arm}-vs-R14") or cmps.get(f"{arm}-vs-K01") or cmps.get(f"{arm}-vs-K00")
            if isinstance(c, dict) and space == "94":
                fields.update(p_value=num(c.get("p_mcnemar")), adjusted_p_value=num(c.get("holm_p")),
                              l2_ci_low=dig(c, "dL2_ci_dup", 0), l2_ci_high=dig(c, "dL2_ci_dup", 1),
                              corrected=num(c.get("gained")), corrupted=num(c.get("lost")),
                              comparison_baseline_id=[k for k in (f"{arm}-vs-R14", f"{arm}-vs-K01", f"{arm}-vs-K00") if k in cmps][0])
            ctx.add("P8", arm + ("" if space == "94" else "[24]"), *parts, ds("dev_v2"), view("dual", comps), canon=meta["canon"],
                    metrics=MX.flat(blk), src=P8_SRC, key=f"summaries/{space}/{arm}", experiment_role=role, metric_level="RECORD",
                    metric_type_basis="EVAL_TYPE", evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)",
                    evaluation_mode="UNIFIED", evaluator_version="phase8 unified evaluator", more_sources=[(P8_MD, None)],
                    report_file="reports/phase8_final_summary.md",
                    notes=None if space == "94" else "24-type candidate space sensitivity (ranking filtered to the dev_v2-seen types)",
                    **fields)
    for name, blk in (o.get("oracle") or {}).items():
        if num(blk.get("oracle_L2_acc")) is None:
            continue
        ctx.add("P8", f"ORACLE-{name}", ds("dev_v2"), view("dual", ("i2i", "i2t")), kb("v1"), train("free"), cand("kb94_eval"),
                metrics={"l2_accuracy": blk["oracle_L2_acc"], "extra_metrics": {"baseline_L2_acc": blk.get("baseline_L2_acc"),
                                                                                "R@5_ceiling": blk.get("R@5_ceiling"), "R@20_ceiling": blk.get("R@20_ceiling")}},
                src=P8_SRC, key=f"oracle/{name}", experiment_role="ORACLE", is_oracle=True, method_family="oracle",
                canonical_method_name=f"P8 oracle: best of {name}", metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED",
                leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE")


G3_ARMS = {
    "B12": ("DINOv2 direct retrieval (R2)", "R2, 373 + 57 references, 112 types", ("i2i",), "KB v1 + G3 extension (references)", False),
    "B13": ("SigLIP2 I2I + rotation (R12b)", "R12b with the extended references, 112 types", ("i2i",), "KB v1 + G3 extension (references)", False),
    "B14": ("SigLIP2 I2T KB v1 texts (R13)", "R13: frozen texts for base types, LLM Clean texts for G3 types", ("i2t",), "KB v1 + G3 extension (g3_llm_clean_v1 texts)", True),
    "B15": ("SurgIR-R (R14)", "R14 = RRF(B13, B14), G3 types with LLM Clean texts", ("i2i", "i2t"), "KB v1 + G3 extension (g3_llm_clean_v1 texts)", True),
    "B18": ("Name + Alias Global RRF (F-T02)", "Phase 8 F-T02: RRF(B13, names + verified aliases)", ("i2i", "i2t"), "KB v1 + G3 extension (names / aliases)", False),
    "B19": (None, "Phase 8 A07: names + discriminative attributes, top-3 similarity mean (I2T)", ("i2t",), "KB v1 + G3 extension (g3_llm_clean_v1 attributes)", True),
    "B20": ("Discriminative-attribute Global RRF (F-A07)", "Phase 8 F-A07: RRF(B13, B19)", ("i2i", "i2t"), "KB v1 + G3 extension (g3_llm_clean_v1 attributes)", True),
    "B21": ("SurgIR-R (R14)", "R14, G3 types with Rules Clean texts", ("i2i", "i2t"), "KB v1 + G3 extension (g3_rules_clean_v1 texts)", False),
    "B22": ("SigLIP2 I2T KB v1 texts (R13)", "R13, G3 types with Rules Clean texts", ("i2t",), "KB v1 + G3 extension (g3_rules_clean_v1 texts)", False),
}
G3_SERVER = {"B01": "EfficientNet-B7 LP (TopCam models; L1 only, L2 structurally 0)", "B02": "EfficientNet-B7 FT (L1 only)",
             "B03": "ViT-B/16 LP (L1 only)", "B04": "ViT-B/16 FT (L1 only)", "B05": "CLIP zero-shot, 125 names",
             "B06": "SigLIP2 zero-shot, 125 names", "B07": "Qwen3.5-9B zero-shot", "B08": "qwen4-max zero-shot (API, being piloted by the owner)",
             "B09": "Text RAG + G3 documents", "B10": "FineG-RAG + G3 references", "B11": "SurgIR-V on the extended R14 (LLM Clean) top 5",
             "B16": "RAR with 57 G3 reference images", "B17": "G2D with 125 names"}


def _g3_summary(ctx) -> str | None:
    """Location of a standardized G3 summary in any checkout, if one exists (it then replaces the interim records)."""
    for name, root in sorted(ctx.L.worktrees.items()):
        p = root / G3_SUMMARY
        if not p.is_file():
            continue
        try:
            o = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(o, dict) and o.get("schema") == "surgir-experiment-result/v1" and (o.get("phase") or {}).get("code") == "G3":
            return f"main:{G3_SUMMARY}" if name == "main" else f"wt:{name}:{G3_SUMMARY}"
    return None


def _g3(ctx) -> None:
    loc = _g3_summary(ctx)
    if loc:
        ctx.note("G3", f"standardized summary {loc} found: it is the only G3 source (all methods scored); the adapter's "
                       "interim Mac records and SERVER_RESULT_NOT_SYNCED placeholders are not added")
        return
    o = ctx.json(G3_SRC, "G3")
    pops = (o or {}).get("populations", {})
    for mid, (canon_parent, desc, comps, kbv, llm) in G3_ARMS.items():
        blk = dig(o, "methods", mid) if o else None
        if not isinstance(blk, dict):
            continue
        for pop, pb in blk.items():
            if not isinstance(pb, dict):
                continue
            subset = pop
            dsp = ds("hospi_g3", subset_name=subset, n_records=pops.get(pop), n_unique_images=pops.get(pop))
            mets = MX.flat(pb)
            mets.setdefault("extra_metrics", {})["knowledge_coverage"] = blk.get("knowledge_coverage")
            role = "MAIN_METHOD" if mid in ("B15", "B18") else ("ABLATION" if mid in ("B19", "B20", "B21", "B22") else "BASELINE")
            ctx.add("G3", mid, ds("hospi_g3"), dsp, view("single", comps), kb("g3ext", kb_version=kbv), train("free"),
                    cand("kb94_eval", candidate_space="G3_112", n_candidate_types=112,
                         evaluation_taxonomy_version="G3 extended taxonomy (94 + 18 indexed types; G3 eval types)",
                         candidate_vocab_hash=None, candidate_mapping_version="hospi g3 mapping"),
                    SIGLIP2 if mid != "B12" else {}, canonical_method_name=f"{canon_parent or 'SigLIP2 I2T discriminative attributes (A07)'} + G3 extension [{kbv.split('(')[-1].rstrip(')')}]",
                    parent_method=canon_parent, method_family="global retrieval", method_description=desc, uses_llm=llm,
                    uses_vlm=False, metrics=mets, src=G3_SRC, key=f"methods/{mid}/{pop}", experiment_role=role,
                    metric_level="RECORD", metric_type_basis="G3_TYPE", evaluation_protocol="hospi_g3 evaluator (G3 eval types)",
                    evaluation_mode="UNIFIED", evaluator_version="hospi_g3_eval", more_sources=[(G3_MD, None), (G3_CSV, None)],
                    prediction_file=f"wt:phase8-knowledge-utilization:SurgIR_Bench/retrieval/hospi_g3/{mid}",
                    report_file="reports/hospi_g3_benchmark_results.md", git_commit="5a74555",
                    notes="interim report (server methods pending); population " + pop)
    if o:
        for pop, val in (o.get("oracle_B13_B14") or {}).items():
            if num(val) is None:
                continue
            ctx.add("G3", "ORACLE-B13+B14", ds("hospi_g3", subset_name=pop, n_records=pops.get(pop), n_unique_images=pops.get(pop)),
                    view("single", ("i2i", "i2t")), kb("g3ext"), train("free"), cand("kb94_eval", candidate_space="G3_112", n_candidate_types=112),
                    metrics={"l2_accuracy": val}, src=G3_SRC, key=f"oracle_B13_B14/{pop}", experiment_role="ORACLE", is_oracle=True,
                    canonical_method_name="G3 oracle: best of SigLIP2 I2I / I2T", method_family="oracle", metric_level="RECORD",
                    metric_type_basis="G3_TYPE", evaluation_protocol="hospi_g3 evaluator (G3 eval types)", evaluation_mode="UNIFIED",
                    leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE")
    for mid, desc in G3_SERVER.items():
        space = dict(candidate_space="SUP24", n_candidate_types=24) if mid in ("B01", "B02", "B03", "B04") else (
            dict(candidate_space="G3_125", n_candidate_types=125) if mid in ("B05", "B06", "B17") else (
                dict(candidate_space="OPEN_GENERATIVE") if mid in ("B07", "B08", "B09", "B10") else dict(candidate_space="G3_112", n_candidate_types=112)))
        ctx.placeholder("G3", mid, ds("hospi_g3"), view("single", ()), space, status="SERVER_RESULT_NOT_SYNCED",
                        why="server / API method of the G3 benchmark: not run or not synced to this machine (SSH to the GPU servers fails; nothing was guessed).",
                        canonical_method_name=f"G3 {mid}: {desc}", method_description=desc, method_family="G3 server baseline",
                        experiment_role="BASELINE", verification_status="NOT_AVAILABLE", uses_vlm=mid in ("B07", "B08", "B09", "B10", "B11", "B16", "B17"),
                        notes="B08 pilot in progress by the owner" if mid == "B08" else None)
