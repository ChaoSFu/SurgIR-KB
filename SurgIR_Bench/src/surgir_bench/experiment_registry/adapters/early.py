"""Phases before Benchmark phase 1: E1-E4 (historical VLM baselines), retrieval diagnostics stages 1-3 (R0-R14), Phase 4
ADR, multimodal retrieval phases 1-3 (T / K controls, E4-New, P3), the test_v2 confirmation (TV2) and Next Generation
phases 1-6. Retrieval diagnostics are scored on the GT KB type over the 94-type space (KB_TYPE basis); VLM recognition
with the strict evaluator (answer aliases aliases_v2)."""
from __future__ import annotations

import re

from .. import metrics as MX
from ..common import DINOV2, DINOV3, QWEN35, QWEN4MAX, SIGLIP2, SIGLIP2_TEXT, cand, ds, kb, train, view
from ..methods import CANON, R12B_COMP, R13_COMP, _m
from . import dig, num, run_pred

R = "main:SurgIR_Bench/reports/"
STRICT = dict(evaluation_protocol="strict_v1 (aliases_v2 answer mapping)", evaluation_mode="STRICT",
              metric_type_basis="STRICT_ANSWER", evaluator_version="bench evaluation (aliases_v2, parser_v1)")
RANK = dict(evaluation_protocol="retrieval diagnostics (GT KB-type rank, 94 types)", evaluation_mode="RANKING",
            metric_type_basis="KB_TYPE", evaluator_version="eval_retrieval_diag / stage2 / stage3")

# ------------------------------------------------------------------------------------- extra canonical methods
_SV = dict(**QWEN35, **SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **R13_COMP, fusion_method="RRF(R12b, R13)", rrf_k=60,
           decoding_configuration="greedy, max_new_tokens 512", thinking_enabled=False)
_Q4C = dict(**QWEN4MAX, **SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **R13_COMP, fusion_method="RRF(R12b, R13)", rrf_k=60,
            decoding_configuration="temperature 0, max 512, enable_thinking false", thinking_enabled=False)
_Q4T = dict(_Q4C, decoding_configuration="temperature 0, max 512, enable_thinking true", thinking_enabled=True)
_Q4D = dict(_Q4C, decoding_configuration="provider default", thinking_enabled=True)
EXTRA_CANON = {
    "SurgIR-V top-20 (A20)": _m("candidate-assisted VLM", "R14 top-20 candidate names + Qwen3.5-9B (A20 / P1 / M2)", _SV, kbp="v1_r14", cd="topk",
                                vlm=True, candidate_top_k=20, candidate_generator="R14 (SurgIR-R)"),
    "SurgIR-V + KB v1 text (B)": _m("candidate-assisted VLM", "R14 top-5 names + KB v1 morphology text in the prompt", dict(_SV, text_representation="KB v1 type text in the prompt"),
                                    kbp="v1_r14", cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "SurgIR-V + text + images (C)": _m("candidate-assisted VLM", "R14 top-5 names + KB v1 text + fixed reference images", _SV, kbp="v1_r14", cd="topk",
                                       vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "SurgIR-V + fixed reference images (D0)": _m("candidate-assisted VLM", "R14 top-5 names + fixed reference images", _SV, kbp="v1_r14", cd="topk",
                                                 vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "SurgIR-V + query-conditioned images (D1)": _m("candidate-assisted VLM", "R14 top-5 names + query-conditioned reference images", _SV, kbp="v1_r14",
                                                   cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "SurgIR-V H4 candidates": _m("candidate-assisted VLM", "H4 (family-prior re-ranked R14) top-5 names + Qwen3.5-9B", _SV, kbp="v1_r14", cd="topk",
                                 vlm=True, candidate_top_k=5, candidate_generator="H4 (NG4)"),
    "qwen4-max controlled + R14 top-5": _m("candidate-assisted VLM", "R14 top-5 names + qwen4-max, controlled decoding, thinking off", _Q4C, kbp="v1_r14",
                                           cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max controlled + R14 top-20": _m("candidate-assisted VLM", "R14 top-20 names + qwen4-max, controlled", _Q4C, kbp="v1_r14", cd="topk", vlm=True,
                                            candidate_top_k=20, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max controlled + H4 top-5": _m("candidate-assisted VLM", "H4 top-5 names + qwen4-max, controlled", _Q4C, kbp="v1_r14", cd="topk", vlm=True,
                                          candidate_top_k=5, candidate_generator="H4 (NG4)"),
    "qwen4-max thinking + R14 top-5": _m("candidate-assisted VLM", "R14 top-5 names + qwen4-max, temperature 0, thinking on", _Q4T, kbp="v1_r14", cd="topk",
                                         vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max thinking + H4 top-5": _m("candidate-assisted VLM", "H4 top-5 names + qwen4-max, thinking on", _Q4T, kbp="v1_r14", cd="topk", vlm=True,
                                        candidate_top_k=5, candidate_generator="H4 (NG4)"),
    "qwen4-max controlled + R14 top-5 + D0 references": _m("candidate-assisted VLM", "R14 top-5 + fixed D0 reference images, thinking off", _Q4C,
                                                           kbp="v1_r14", cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max thinking + R14 top-5 + D0 references": _m("candidate-assisted VLM", "R14 top-5 + fixed D0 reference images, thinking on", _Q4T,
                                                         kbp="v1_r14", cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max provider default + R14 top-5": _m("candidate-assisted VLM", "R14 top-5 names + qwen4-max, provider-default decoding", _Q4D, kbp="v1_r14",
                                                 cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max provider default + R14 top-20": _m("candidate-assisted VLM", "R14 top-20 names + qwen4-max, provider default", _Q4D, kbp="v1_r14", cd="topk",
                                                  vlm=True, candidate_top_k=20, candidate_generator="R14 (SurgIR-R)"),
    "qwen4-max provider default + H4 top-5": _m("candidate-assisted VLM", "H4 top-5 names + qwen4-max, provider default", _Q4D, kbp="v1_r14", cd="topk",
                                                vlm=True, candidate_top_k=5, candidate_generator="H4 (NG4)"),
    "R14 top-1 (no VLM)": _m("global retrieval", "R14 rank 1 used as the answer (same as SurgIR-R)",
                             dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **R13_COMP, fusion_method="RRF(R12b, R13)", rrf_k=60), kbp="v1_r14"),
}
CANON.update({k: v for k, v in EXTRA_CANON.items() if k not in CANON})


def _vlm_view(comps=("i2i", "i2t", "cand")) -> dict:
    v = view("dual", comps)
    v["inference_input_view"] = "TopCam+SideView (both images in the prompt)"
    return v


def ingest(ctx) -> None:
    _e_series(ctx)
    _stages(ctx)
    _adr(ctx)
    _mg1(ctx)
    _mg2(ctx)
    _mg3(ctx)
    _tv2(ctx)
    _ng(ctx)


# ----------------------------------------------------------------------------------------------- E1-E4
E_RUNS = [  # (phase, arm, run, canon, role)
    ("E1", "E1", "results/E1/local/Qwen3.5-9B/20261127-085629_627c80eb", "Qwen3.5-9B Zero-shot", "BASELINE"),
    ("E1", "E1-API", "results/E1/api/qwen4-max/20261129-025900_52369b94", "qwen4-max Zero-shot (provider default)", "BASELINE"),
    ("E2", "E2", "results/E2/local/Qwen3.5-9B/20261128-143951_2d3f6ddd", "Text RAG (E2)", "BASELINE"),
    ("E3", "E3-47f53c7e", "results/E3/local/Qwen3.5-9B/20261127-085512_47f53c7e", "FineG-RAG (E3 47f53c7e)", "BASELINE"),
    ("E3", "E3-01500004", "results/E3/local/Qwen3.5-9B/20261127-101054_01500004", "FineG-RAG (adapted, E3 01500004)", "BASELINE"),
    ("E1", "E1-small30", "results/E1/local/Qwen3.5-9B/20261127-083819_627c80eb", "Qwen3.5-9B Zero-shot", "ENGINEERING_TEST"),
    ("E3", "E3-small30", "results/E3/local/Qwen3.5-9B/20261127-084152_47f53c7e", "FineG-RAG (E3 47f53c7e)", "ENGINEERING_TEST"),
]
E4_CANON = {}


def _e4_canon(arm: str) -> str:
    name = f"AD-VRAG {arm.replace('E4-', '')} (E4)"
    if name not in CANON:
        CANON[name] = _m("RAG VLM", f"E4 AD-VRAG variant '{arm}': FineG retrieval + adaptive evidence, Qwen3.5-9B",
                         dict(**QWEN35, **DINOV2, decoding_configuration="greedy"), kbp="fineg", cd="open", vlm=True)
    return name


def _md_overall(text: str) -> tuple[dict, dict]:
    """compare_runs Markdown: run label -> run path; 'Overall' table rows -> {label: {L1, L2, L3}}."""
    runs = dict(re.findall(r"\* \*\*([^*]+)\*\*: `([^`]+)`", text))
    out = {}
    sect = text.split("## Overall", 1)[-1].split("\n## ", 1)[0]
    for line in sect.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or cells[0] in ("run", "---") or cells[0].startswith("---"):
            continue

        def f(c):
            m_ = re.match(r"([0-9.]+) \((\d+)/(\d+)\)", c)
            return (float(m_.group(1)), int(m_.group(2)), int(m_.group(3))) if m_ else None
        out[cells[0]] = dict(L1=f(cells[1]), L2=f(cells[3]), L3=f(cells[4]))
    return runs, out


def _e_series(ctx) -> None:
    for phase, arm, run, canon, role in E_RUNS:
        loc = f"main:SurgIR_Bench/{run}/metrics.json"
        if not ctx.L.exists(loc):
            ctx.missing_asset(phase, loc, "run metrics.json not available locally")
            continue
        m = ctx.L.json(loc, used_by=phase)
        mets = MX.e_series_overall(m.get("overall"))
        dsp = ds("full_1130" if m.get("n_samples") == 1130 or dig(m, "overall", "n_samples") == 1130 else "dev30")
        meta = ctx.L.json(f"main:SurgIR_Bench/{run}/experiment_metadata.json", used_by=phase) or {}
        sp = cand("open")
        ctx.add(phase, arm, dsp, _vlm_view(("i2i",) if phase == "E3" else ()), sp, canon=canon, metrics=mets, src=loc,
                key="overall", experiment_role=role, metric_level="RECORD", **STRICT,
                prediction_file=run_pred(ctx, run), git_commit=dig(meta, "git", "commit_sha"),
                git_branch=dig(meta, "git", "branch"), run_date=(meta.get("started_at") or "")[:10] or None,
                status="COMPLETED", notes="full UFG-SIC dual-view benchmark (all 1,130 samples; pre-split)" if dsp["n_records"] == 1130 else
                "seeded 30-sample check (--limit 30)")
    # compare_runs reports on dev_v2 and the 30-sample E4 checks
    for f, dsname, phase_default in (("compare_dev_v2_all.md", "dev_v2", None), ("compare_e4_dev_v2.md", "dev_v2", "E4"),
                                     ("compare_e4_dev30_v2.md", "dev30", "E4")):
        loc = R + f
        text = ctx.L.text(loc)
        if text is None:
            ctx.missing_asset("E4", loc, "compare report missing")
            continue
        runs, rows = _md_overall(text)
        for label, vals in rows.items():
            if label.startswith("E4"):
                phase, canon, role = "E4", _e4_canon(label), "NEGATIVE_RESULT"
            elif label == "E1API":
                phase, canon, role = "E1", "qwen4-max Zero-shot (provider default)", "BASELINE"
            elif label in ("E1", "E2", "E3"):
                if phase_default == "E4":
                    continue          # E1 / E3 in the E4 reports duplicate compare_dev_v2_all
                phase, canon, role = label, {"E1": "Qwen3.5-9B Zero-shot", "E2": "Text RAG (E2)", "E3": "FineG-RAG (adapted, E3 01500004)"}[label], "BASELINE"
            else:
                continue
            run = runs.get(label, "")
            pred = run_pred(ctx, run)
            if pred and not ctx.L.exists(pred):
                ctx.missing_asset(phase, pred, f"server run of {label} referenced by {f} is not synced to the Mac",
                                  "metrics kept from the compare_runs report (VERIFIED_REPORT)")
            mets = {}
            for k, fld in (("L1", "l1_accuracy"), ("L2", "l2_accuracy"), ("L3", "l3_accuracy")):
                if vals.get(k):
                    mets[fld] = vals[k][1] / vals[k][2]
            ctx.add(phase, label + ("" if dsname == "dev_v2" else "-small30"), ds(dsname), _vlm_view(("i2i",) if phase in ("E3", "E4") else ()),
                    cand("open"), canon=canon, metrics=mets, src=loc, key=f"Overall table row '{label}'",
                    experiment_role=role if dsname == "dev_v2" else "ENGINEERING_TEST", metric_level="RECORD", **STRICT,
                    prediction_file=pred, verification_status="VERIFIED_REPORT" if not ctx.L.exists(pred or "x:") else None,
                    notes=f"compare_runs report ({f}); run {run}")
    # label check between the two 30-sample E4 reports (same run folder must carry the same label)
    t1, t2 = ctx.L.text(R + "compare_e4_dev30.md"), ctx.L.text(R + "compare_e4_dev30_v2.md")
    if t1 and t2:
        ctx.L.register(R + "compare_e4_dev30.md", used_by="E4", status="REPORT_ONLY")
        r1, _ = _md_overall(t1)
        r2, _ = _md_overall(t2)
        inv2 = {v: k for k, v in r2.items()}
        for lab, run in sorted(r1.items()):
            if run in inv2 and inv2[run] != lab:
                ctx.discrepancies.append(dict(kind="LABEL_MISMATCH_BETWEEN_REPORTS", phase="E4", arm=lab, source=R + "compare_e4_dev30.md",
                                              key=run, detail=f"run {run} is labelled '{lab}' in compare_e4_dev30.md but '{inv2[run]}' in compare_e4_dev30_v2.md",
                                              resolution="the registry follows compare_e4_dev30_v2.md and compare_e4_dev_v2.md (labels agree with the run fingerprints there); the first report is superseded"))
    for v in ("E4 AD-VRAG full / test_v2 runs",):
        ctx.placeholder("E4", "E4-test_v2", ds("test_v2"), _vlm_view(("i2i",)), cand("open"), status="NOT_EXECUTED",
                        why="E4 AD-VRAG was evaluated on dev_v2 / 30-sample checks only; superseded by the retrieval diagnostics.",
                        canonical_method_name="AD-VRAG (E4) on test_v2", method_family="RAG VLM", experiment_role="BASELINE")


# ------------------------------------------------------------------------------------------- stages 1-3
STAGE_DEF = {
    "R0": ("E3 / E4 ranking: per reference the mean of the two views' cosines, max per type (DINOv2)", ("i2i",), "BASELINE", "dinov2"),
    "R1": ("R0 + training-free foreground crop fg_v1 on both views and the references", ("i2i",), "NEGATIVE_RESULT", "dinov2"),
    "R1-top": ("R1 foreground crop on the top view (and the references) only; retrieval still uses both views", ("i2i",), "NEGATIVE_RESULT", "dinov2"),
    "R2": ("view-decoupled: max per type in each view, then the mean of the two type scores", ("i2i",), "BASELINE", "dinov2"),
    "R2-rrf": ("view-decoupled with rank fusion of the views", ("i2i",), "ABLATION", "dinov2"),
    "R2-top": ("R2 top-view channel only (supplementary row: TopCam image only)", ("i2i",), "DIAGNOSTIC", "dinov2"),
    "R2-prov": ("R2 recomputed with provenance checks", ("i2i",), "DIAGNOSTIC", "dinov2"),
    "R3": ("top view vs whole references + side view vs 665 part close-ups, per-query z-scores averaged", ("i2i",), "NEGATIVE_RESULT", "dinov2"),
    "R4": ("R2's mechanism alone", ("i2i",), "ABLATION", "dinov2"),
    "R5": ("rotation-aware references (top view)", ("i2i",), "ABLATION", "dinov2"),
    "R5-top": ("R5 top-view channel only (TopCam image only)", ("i2i",), "DIAGNOSTIC", "dinov2"),
    "R6": ("safe ROI of the top view", ("i2i",), "ABLATION", "dinov2"),
    "R6-top": ("R6 top-view channel only (TopCam image only)", ("i2i",), "DIAGNOSTIC", "dinov2"),
    "R7": ("full 901-image gallery", ("i2i",), "NEGATIVE_RESULT", "dinov2"),
    "R8": ("gallery hubness calibration", ("i2i",), "NEGATIVE_RESULT", "dinov2"),
    "R10": ("safe ROI + rotation", ("i2i",), "ABLATION", "dinov2"),
    "R10-R5-R9b": ("R10 with the R5 pool and E1 semantic rescue (R9b)", ("i2i",), "NEGATIVE_RESULT", "dinov2"),
    "R11a": ("DINOv3 image-to-image", ("i2i",), "NEGATIVE_RESULT", "dinov3"),
    "R11b": ("DINOv3 + rotation", ("i2i",), "NEGATIVE_RESULT", "dinov3"),
    "R12a": ("SigLIP2 image-to-image", ("i2i",), "ABLATION", "siglip2"),
    "R12b": (None, ("i2i",), "BASELINE", "siglip2"),
    "R13": (None, ("i2t",), "BASELINE", "siglip2"),
    "R13-v0": ("R13 without lowercasing the texts (chance level on KB images; kept on record)", ("i2t",), "NEGATIVE_RESULT", "siglip2"),
    "R13-top_text": ("R13 image-to-text on the top view only", ("i2t",), "DIAGNOSTIC", "siglip2"),
    "R13-side_text": ("R13 image-to-text on the side view only", ("i2t",), "DIAGNOSTIC", "siglip2"),
    "R14": (None, ("i2i", "i2t"), "MAIN_METHOD", "siglip2"),
}
STAGE_CANON = {"R2": "DINOv2 direct retrieval (R2)", "R12b": "SigLIP2 I2I + rotation (R12b)", "R13": "SigLIP2 I2T KB v1 texts (R13)",
               "R14": "SurgIR-R (R14)"}


def _stage_record(ctx, phase, arm, blk, src, key, role=None, label=None, extra_note=None):
    d = STAGE_DEF.get(arm)
    desc, comps, drole, enc = d if d else (label or arm, ("i2i",), "DIAGNOSTIC", "dinov2")
    canon = STAGE_CANON.get(arm)
    single = None
    if (arm.endswith("-top") and arm != "R1-top") or arm.endswith("-top_text"):
        single = "top"
    elif arm.endswith("-side_text"):
        single = "side"
    vw = view(single or "dual", comps)
    fields = {}
    parts = []
    if canon is None:
        encp = {"dinov2": dict(DINOV2), "dinov3": dict(DINOV3), "siglip2": dict(SIGLIP2)}[enc]
        fields.update(canonical_method_name=f"R-series {arm}: {desc}", method_family="global retrieval", method_description=desc,
                      uses_vlm=False, uses_llm=False)
        parts = [encp, kb("fineg" if enc != "siglip2" else ("v1_text" if "i2t" in comps else "v1_visual")), train("free")]
    mets = MX.stage_retrieval(blk)
    up = blk.get("unique_pairs") if isinstance(blk, dict) else None
    return ctx.add(phase, arm, *parts, ds("dev_v2"), vw, cand("kb94_kbtype"), canon=canon, metrics=mets, src=src, key=key,
                   experiment_role=role or drole, metric_level="RECORD", **RANK,
                   notes="; ".join(x for x in [extra_note, "l2_accuracy = top-1 KB type (R@1)",
                                                ("single-view diagnostic channel" if single else None)] if x), **fields)


def _stages(ctx) -> None:
    for phase, f in (("RS1", "retrieval_stage1_dev_v2.json"), ("RS2", "retrieval_stage2_dev_v2.json"), ("RS3", "retrieval_stage3_dev_v2.json")):
        o = ctx.json(R + f, phase)
        if not o:
            continue
        for arm, blk in o["results"].items():
            if not isinstance(blk, dict) or "recall" not in blk:
                continue
            note = None
            if phase != "RS1" and arm in ("R0", "R1", "R1-top", "R2", "R2-rrf", "R3", "R4") or (phase == "RS3" and arm in ("R5", "R6", "R10")):
                note = "re-reported baseline of an earlier stage"
            _stage_record(ctx, phase, arm, blk, R + f, f"results/{arm}", extra_note=note)


# ---------------------------------------------------------------------------------------------------- ADR
def _adr(ctx) -> None:
    defs = {"A0": ("R14 frozen top 20 (no re-ranking)", "BASELINE"), "A1": ("ADR fixed attribute plan", "NEGATIVE_RESULT"),
            "A2": ("ADR candidate-aware plan", "NEGATIVE_RESULT"), "A3": ("ADR observability-aware plan", "NEGATIVE_RESULT")}
    for f, subset, n, label in (("adr_eval_full_adr_v2_20261130-172224.json", "all", 124, "adr_v2 full dev_v2"),
                                ("adr_eval_pilot_20261130-161815.json", "pilot_20", 20, "adr_v1 pilot (20 pairs)"),
                                ("adr_eval_pilot_adr_v2_20261130-170037.json", "pilot_20", 20, "adr_v2 pilot (20 pairs)")):
        o = ctx.json(R + f, "ADR")
        if not o:
            continue
        ver = o.get("adr_version")
        st = o.get("stats") or {}
        for arm, blk in (o.get("results") or {}).items():
            desc, role = defs.get(arm, (arm, "DIAGNOSTIC"))
            mets = MX.stage_retrieval(dict(blk, n=o.get("n_samples")))
            if subset != "all":
                role = "DIAGNOSTIC"
            fields = {}
            if arm == "A0":
                canon = "SurgIR-R (R14)"
            else:
                canon = None
                fields.update(canonical_method_name=f"ADR {arm} ({ver}): {desc}", method_family="VLM attribute re-ranking",
                              method_description=f"{desc}; Qwen3.5-9B fine-detail observations re-rank the R14 top 20",
                              uses_vlm=True, uses_llm=False, method_version=ver, candidate_top_k=20, candidate_generator="R14 (SurgIR-R)",
                              reranking_method=f"ADR {desc}", llm_api_calls=num(st.get("calls_made")), input_tokens=num(st.get("input_tokens")),
                              output_tokens=num(st.get("output_tokens")))
                at1 = blk.get("at1") or {}
                fields.update(corrected=num(at1.get("recovery")), corrupted=num(at1.get("regression")), net_correction=num(at1.get("net")),
                              p_value=num(at1.get("mcnemar_p")), comparison_baseline_id="ADR:A0 (R14) at rank 1")
            parts = [] if canon else [dict(**QWEN35, **SIGLIP2, **SIGLIP2_TEXT), kb("v1_r14"), train("free")]
            ctx.add("ADR", arm + ("" if subset == "all" else f"-{ver}-pilot"), *parts, ds("dev_v2", subset_name=subset, n_records=n,
                                                                                           n_unique_image_pairs=None if subset != "all" else 94),
                    view("dual", ("i2i", "i2t", "cand")), cand("kb94_kbtype"), canon=canon, metrics=mets, src=R + f, key=f"results/{arm}",
                    experiment_role=role, metric_level="RECORD", **dict(RANK, evaluation_protocol="ADR evaluator (GT rank inside the frozen R14 top 20; MRR 0 beyond 20)"),
                    notes=label, **fields)


# ----------------------------------------------------------------------------------- multi-granular phase 1
MG1_DEF = {"T0": "T0 = R13 type texts (recomputed)", "T1": "names only (names, aliases, family)", "T2": "structure only (no names)",
           "T3": "multi-granular morphology texts", "T3-best": "T3 best granularity (diagnostic)", "T3-neutral": "T3 with neutral fallback",
           "T4": "view-aware texts", "T4-neutral": "T4 with neutral fallback", "F-R13-top_text": "R12b + R13 top-view text only (RRF)",
           "F-T1": "R12b + T1 (RRF)", "F-T2": "R12b + T2", "F-T3": "R12b + T3", "F-T4": "R12b + T4", "R13-top_text": "R13 top-view text only",
           "R13-side_text": "R13 side-view text only", "T3-top_text": "T3 top-view text", "T3-side_text": "T3 side-view text",
           "T4-top_text": "T4 top-view text", "T4-side_text": "T4 side-view text"}


def _text_arm(ctx, phase, arm, blk, src, key, desc, role, fused, extra=None):
    canon = None
    if arm in ("R12b", "R13", "R14") or arm in ("T0", "K1"):
        canon = {"R12b": "SigLIP2 I2I + rotation (R12b)", "R13": "SigLIP2 I2T KB v1 texts (R13)", "R14": "SurgIR-R (R14)",
                 "T0": "SigLIP2 I2T KB v1 texts (R13)", "K1": "SigLIP2 I2T KB v1 texts (R13)"}[arm]
    if arm == "F-K1":
        canon = "SurgIR-R (R14)"
    single = "top" if ("top_text" in arm or arm.endswith("-top")) else ("side" if "side_text" in arm else None)
    comps = ("i2i", "i2t") if (fused or arm == "R14") else (("i2i",) if arm == "R12b" else ("i2t",))
    fields = {}
    parts = []
    if canon is None:
        fields.update(canonical_method_name=f"{phase} {arm}: {desc}", method_family="text knowledge (I2T)" if not fused else "global retrieval (I2I + I2T RRF)",
                      method_description=desc, uses_vlm=False, uses_llm=False, text_knowledge_type=desc)
        parts = [dict(SIGLIP2, **SIGLIP2_TEXT, global_i2t=f"SigLIP2 I2T: {desc}", **(dict(R12B_COMP, fusion_method="RRF(R12b, text arm)", rrf_k=60) if fused else {})),
                 kb("v1_r14" if fused else "v1_text"), train("free")]
        if extra:
            fields.update(extra)
    if single and fused:
        vw = view("mixed", comps, global_i2i_view="TopCam+SideView", global_i2t_view=("TopCam" if single == "top" else "SideView"),
                  n_input_images=2)
    else:
        vw = view(single or "dual", comps)
    mets = MX.stage_retrieval(blk)
    return ctx.add(phase, arm, *parts, ds("dev_v2"), vw, cand("kb94_kbtype"), canon=canon, metrics=mets, src=src, key=key,
                   experiment_role=role if canon is None else ("BASELINE" if arm != "R14" else "BASELINE"), metric_level="RECORD", **RANK,
                   notes="l2_accuracy = top-1 KB type (R@1)" + ("; MIXED_VIEW: I2I uses both views, I2T one view" if single and fused else ""),
                   **fields)


def _mg1(ctx) -> None:
    src = R + "retrieval_mg_dev_v2.json"
    o = ctx.json(src, "MG1")
    if not o:
        return
    for arm, blk in o["results"].items():
        if arm in ("R13-top_text", "R13-side_text"):
            _stage_record(ctx, "MG1", arm, blk, src, f"results/{arm}", extra_note="re-reported in MG1")
            continue
        desc = MG1_DEF.get(arm, arm)
        role = "NEGATIVE_RESULT" if arm in ("T2", "T3", "T4", "F-T2", "F-T3", "F-T4", "T3-neutral", "T4-neutral") else (
            "ABLATION" if arm in ("T1", "F-T1", "F-R13-top_text") else "DIAGNOSTIC")
        _text_arm(ctx, "MG1", arm, blk, src, f"results/{arm}", desc, role, arm.startswith("F-"))


P2_DEF = {"K0": "K0 names, aliases, family (= T1)", "N": "N: names repeated as many times as K1 texts (no structure)",
          "S": "S: K0 + attribute slots encoded separately", "K1": "K1 = R13 (KB v1 morphology)", "K3": "K3: mismatched KB v1 morphology (diagnostic)",
          "K2": "K2: K1 + KB v3 visual knowledge passing quality checks"}


def _mg2(ctx) -> None:
    src = R + "retrieval_p2_text_dev_v2.json"
    o = ctx.json(src, "MG2")
    if o:
        for arm, blk in o["results"].items():
            fused = arm.startswith("F-")
            base = arm[2:] if fused else arm
            top = base.endswith("-top")
            core = base[:-4] if top else base
            desc = P2_DEF.get(core, core) + (" (top-view text only)" if top else "")
            if fused:
                desc = f"RRF(R12b, {desc})"
            role = "NEGATIVE_RESULT" if core in ("N", "K2") else ("DIAGNOSTIC" if core in ("K3", "S") else "ABLATION")
            extra = {}
            if core == "K2":
                extra = dict(kb_version="KB v1 + KB v3 (quality-checked additions)", uses_llm=True)
            _text_arm(ctx, "MG2", arm, blk, src, f"results/{arm}", desc, role, fused, extra)
    src = R + "e4new_dev_v2.json"
    o = ctx.json(src, "MG2")
    if not o:
        return
    cmap = {"A-B0": ("SurgIR-V", "MAIN_METHOD"), "B-B0": ("SurgIR-V + KB v1 text (B)", "NEGATIVE_RESULT"),
            "C-B0": ("SurgIR-V + text + images (C)", "ABLATION"), "C-B1": ("SurgIR-V + text + images (C)", "ABLATION"),
            "E1": ("Qwen3.5-9B Zero-shot", "BASELINE")}
    for arm, blk in o["results"].items():
        canon, role = cmap[arm]
        over = {}
        if arm == "C-B1":
            over = dict(canonical_method_name="SurgIR-V + text + images (C), R14-TopText candidates", candidate_generator="B1 R14-TopText")
        _vlm_record(ctx, "MG2", arm, blk, src, f"results/{arm}", canon, role, over, sub=("all", "unique_pairs"))


def _vlm_record(ctx, phase, arm, blk, src, key, canon, role, over=None, sub=("records", "unique_pairs"), dsname="dev_v2", extra_note=None):
    mets = MX.strict_recognition(blk.get(sub[0]))
    up = MX.strict_recognition(blk.get(sub[1]))
    if up.get("l2_accuracy") is not None:
        mets["unique_pair_l2_accuracy"] = up["l2_accuracy"]
    cost = blk.get("cost") or {}
    fields = dict(over or {})
    for k, f in (("vlm_calls", "llm_api_calls"), ("model_calls", "llm_api_calls"), ("calls", "llm_api_calls"),
                 ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens")):
        if num(cost.get(k)) is not None and f not in fields:
            fields[f] = int(cost[k])
    if num(cost.get("cost_usd")) is not None:
        fields["api_cost_usd"] = float(cost["cost_usd"])
    run = blk.get("run")
    space = cand("topk") if canon not in ("Qwen3.5-9B Zero-shot", "qwen4-max Zero-shot (provider default)", "qwen4-max Zero-shot (controlled)") else cand("open")
    if canon == "R14 top-1 (no VLM)":
        space = cand("kb94_kbtype")
    comps = ("i2i", "i2t", "cand") if space["candidate_space"] != "OPEN_GENERATIVE" else ()
    return ctx.add(phase, arm, ds(dsname), _vlm_view(comps), space, canon=canon, metrics=mets, src=src, key=key,
                   experiment_role=role, metric_level="RECORD", **STRICT, prediction_file=run_pred(ctx, run),
                   notes=extra_note, **fields)


def _mg3(ctx) -> None:
    src = R + "p3_dev_v2.json"
    o = ctx.json(src, "MG3")
    if not o:
        return
    cmap = {"A": ("SurgIR-V", "BASELINE"), "A1": ("SurgIR-V", "MAIN_METHOD"), "B": ("SurgIR-V + KB v1 text (B)", "NEGATIVE_RESULT"),
            "C": ("SurgIR-V + text + images (C)", "ABLATION"), "C-B1": ("SurgIR-V + text + images (C)", "ABLATION"),
            "D0": ("SurgIR-V + fixed reference images (D0)", "ABLATION"), "D1": ("SurgIR-V + query-conditioned images (D1)", "ABLATION"),
            "A20": ("SurgIR-V top-20 (A20)", "NEGATIVE_RESULT"), "E1": ("Qwen3.5-9B Zero-shot", "BASELINE")}
    for arm, blk in o["results"].items():
        canon, role = cmap.get(arm, (None, "DIAGNOSTIC"))
        over = {}
        if arm == "C-B1":
            over = dict(canonical_method_name="SurgIR-V + text + images (C), R14-TopText candidates", candidate_generator="B1 R14-TopText")
        _vlm_record(ctx, "MG3", arm, blk, src, f"results/{arm}", canon, role, over, sub=("all", "unique_pairs"),
                    extra_note=blk.get("label"))


# ------------------------------------------------------------------------------------------------ TV2
def _tv2(ctx) -> None:
    cmap = {"A": ("SurgIR-V", "MAIN_METHOD"), "B": ("SurgIR-V + KB v1 text (B)", "ABLATION"), "C": ("SurgIR-V + text + images (C)", "ABLATION"),
            "D0": ("SurgIR-V + fixed reference images (D0)", "ABLATION"), "D1": ("SurgIR-V + query-conditioned images (D1)", "ABLATION"),
            "A20": ("SurgIR-V top-20 (A20)", "NEGATIVE_RESULT"), "C-B1": ("SurgIR-V + text + images (C)", "ABLATION"),
            "E1": ("Qwen3.5-9B Zero-shot", "BASELINE"), "E2": ("Text RAG (E2)", "BASELINE"), "E3": ("FineG-RAG (adapted, E3 01500004)", "BASELINE"),
            "E1-qwen4max": ("qwen4-max Zero-shot (provider default)", "BASELINE")}
    for f, dsname, role_over in (("confirm_test_v2.json", "test_v2", None), ("confirm_dev_pipeline_check.json", "dev_v2", "ENGINEERING_TEST")):
        src = R + f
        o = ctx.json(src, "TV2")
        if not o:
            continue
        prim = o.get("primary") or {}
        for arm, blk in o["results"].items():
            canon, role = cmap[arm]
            over = {}
            if arm == "C-B1":
                over = dict(canonical_method_name="SurgIR-V + text + images (C), R14-TopText candidates", candidate_generator="B1 R14-TopText")
            _vlm_record(ctx, "TV2", arm + ("" if dsname == "test_v2" else "-devcheck"), blk, src, f"results/{arm}", canon, role_over or role,
                        over, dsname=dsname, extra_note=None if dsname == "test_v2" else "dev_v2 pipeline check of the TV2 evaluator")
        if dsname != "test_v2":
            continue
        rdef = {"R12b": "SigLIP2 I2I + rotation (R12b)", "R13": "SigLIP2 I2T KB v1 texts (R13)", "B0": "SurgIR-R (R14)"}
        for arm, blk in (o.get("retrieval") or {}).items():
            mets = MX.ranking(blk)
            mets["l2_accuracy"] = mets.get("recall_at_1")
            mets["extra_metrics"] = {k: blk[k] for k in blk if k.startswith(("macro_", "unique_"))}
            canon = rdef.get(arm)
            fields, parts = {}, []
            fused = arm.startswith(("B", "F-")) or arm == "B0"
            comps = ("i2i", "i2t") if fused else (("i2i",) if arm == "R12b" else ("i2t",))
            if canon is None:
                desc = {"B1": "RRF(R12b, R13 top-view text only) = R14-TopText", "B2": "RRF(R12b, T1 names) = R14-Name"}.get(arm) or P2_DEF.get(arm.replace("F-", ""), arm)
                if arm.startswith("F-"):
                    desc = f"RRF(R12b, {desc})"
                fields.update(canonical_method_name=f"TV2 {arm}: {desc}", method_family="global retrieval", method_description=desc, uses_vlm=False)
                parts = [dict(SIGLIP2, **SIGLIP2_TEXT), kb("v1_r14"), train("free")]
            vw = view("mixed", comps, global_i2i_view="TopCam+SideView", global_i2t_view="TopCam", n_input_images=2) if arm == "B1" else view("dual", comps)
            ctx.add("TV2", f"retrieval:{arm}", *parts, ds("test_v2"), vw, cand("kb94_kbtype"), canon=canon, metrics=mets, src=src,
                    key=f"retrieval/{arm}", experiment_role="BASELINE" if canon else "DIAGNOSTIC", metric_level="RECORD", **RANK,
                    notes="retrieval arm of the test_v2 confirmation; l2_accuracy = top-1 KB type (R@1)", **fields)


# ------------------------------------------------------------------------------------------------ NG1-6
def _ng(ctx) -> None:
    # NG1
    src = R + "ng1_dev_v2.json"
    o = ctx.json(src, "NG1")
    if o:
        cm = {"Top1": ("R14 top-1 (no VLM)", "BASELINE"), "P0": ("SurgIR-V", "BASELINE"), "P1": ("SurgIR-V top-20 (A20)", "BASELINE")}
        for arm, blk in o["results"].items():
            canon, role = cm.get(arm, (None, "NEGATIVE_RESULT"))
            over = {}
            if canon is None:
                d = {"P2": "choose a candidate number or Unknown among the R14 top 5", "P3": "pairwise comparison of the 10 candidate pairs",
                     "P4": "R14 top 20 in 4 groups: group winner, then open recognition", "P5": "P4 + the R14 rank-1 candidate"}[arm]
                CANON.setdefault(f"NG1 {arm}: {d}", _m("candidate-assisted VLM", d, _SV, kbp="v1_r14", cd="topk", vlm=True,
                                                     candidate_top_k=5 if arm in ("P2", "P3") else 20, candidate_generator="R14 (SurgIR-R)"))
                canon = f"NG1 {arm}: {d}"
            _vlm_record(ctx, "NG1", arm, blk, src, f"results/{arm}", canon, role, sub=("all", "unique_pairs"), extra_note=blk.get("label"))
    # NG2 (KB-only)
    src = R + "ng2_kb_match.json"
    o = ctx.json(src, "NG2")
    if o:
        d2 = {"L0": "global whole-image SigLIP2 matching", "L1": "working-end ROI matching", "L4": "DINOv2 working-end matching",
              "L0d": "global DINOv2 matching", "L0+L1": "global + working end", "L2": "handle ROI matching", "L3": "non-corresponding part control",
              "L3b": "non-corresponding part control (b)", "L0+L1+L2": "global + working end + handle"}
        for pool in ("pool", "pool_H"):
            for arm, blk in (dig(o, "settings", "main", pool) or {}).items():
                mets = MX.ranking(blk)
                mets["l2_accuracy"] = mets.get("recall_at_1")
                mets["n_records"] = blk.get("n")
                mets["extra_metrics"] = {"family_R@1": blk.get("family_R@1"), "types_mean": blk.get("types_mean")}
                role = "BASELINE" if arm == "L0" else ("NEGATIVE_RESULT" if arm in ("L1", "L4", "L0+L1", "L2", "L3", "L3b", "L0+L1+L2") else "DIAGNOSTIC")
                desc = d2.get(arm, arm)
                ctx.add("NG2", f"{arm}[{pool}]", ds("kb_only", subset_name=pool, n_records=blk.get("n")), view("na"),
                        dict(SIGLIP2 if "DINOv2" not in desc else DINOV2), kb("v1_visual"), train("free"),
                        cand("kb94_kbtype", candidate_space="KB_ONLY_POOL", n_candidate_types=None),
                        canonical_method_name=f"NG2 {arm}: {desc}", method_family="part matching (KB-only)", method_description=desc,
                        metrics=mets, src=src, key=f"settings/main/{pool}/{arm}", experiment_role=role, metric_level="QUERY_GROUP",
                        metric_type_basis="KB_TYPE", evaluation_protocol="NG2 KB-only cross-product matching (R@1 over query groups)",
                        evaluation_mode="RANKING", notes="KB-internal diagnostic, not a UFG-SIC recognition result")
        ctx.placeholder("NG2", "2B-rerank", ds("dev_v2"), view("dual", ("local", "cand")), status="GATE_NOT_PASSED",
                        why="2B (part re-ranking of the R14 top 20 on dev_v2) was not run: the 2A gate failed.",
                        canonical_method_name="NG2 2B: structure-aware part re-ranking of the R14 top 20", method_family="part matching",
                        experiment_role="ABLATION")
    # NG3 3A + 3B
    src = R + "ng3_hierarchy_dev_v2.json"
    o = ctx.json(src, "NG3")
    if o:
        d3 = {"H0": ("SurgIR-R (R14)", None, "BASELINE"), "H1": (None, "R14 + family prior from R14", "ABLATION"),
              "H2": (None, "R14 + SigLIP2 image-to-family-text prior (RRF)", "ABLATION"), "Oracle": (None, "oracle family prior (evaluation only)", "ORACLE")}
        for arm, blk in (o.get("metrics") or {}).items():
            canon, desc, role = d3.get(arm, (None, arm, "DIAGNOSTIC"))
            mets = MX.ranking(blk.get("records"))
            mets["l2_accuracy"] = mets.get("recall_at_1")
            up = MX.ranking(blk.get("unique_pairs"))
            mets["unique_pair_l2_accuracy"] = up.get("recall_at_1")
            fields, parts = {}, []
            if canon is None:
                fields.update(canonical_method_name=f"NG3 {arm}: {desc}", method_family="family prior re-ranking", method_description=desc,
                              is_oracle=arm == "Oracle", candidate_top_k=20, candidate_generator="R14")
                parts = [dict(SIGLIP2, **SIGLIP2_TEXT), kb("v1_r14"), train("free")]
                if arm == "Oracle":
                    fields.update(leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE")
            ctx.add("NG3", arm, *parts, ds("dev_v2"), view("dual", ("i2i", "i2t")), cand("kb94_kbtype"), canon=canon, metrics=mets, src=src,
                    key=f"metrics/{arm}", experiment_role=role, metric_level="RECORD", **RANK,
                    notes="family priors re-rank inside the frozen R14 top 20", **fields)
    src = R + "ng3_domain_match.json"
    o = ctx.json(src, "NG3")
    if o:
        d3b = {"G0": "whole-image SigLIP2 matching (= NG2 L0)", "G1": "grayscale whole-image matching", "G2": "edge-map matching"}
        for setting, sb in (o.get("settings") or {}).items():
            for arm, blk in (sb.get("pool") or {}).items():
                mets = MX.ranking(blk)
                mets["l2_accuracy"] = mets.get("recall_at_1")
                role = "BASELINE" if arm == "G0" else ("NEGATIVE_RESULT" if arm == "G2" else "ABLATION")
                ctx.add("NG3", f"{arm}[{setting}]", ds("kb_only", subset_name=setting, n_records=blk.get("n")), view("na"), dict(SIGLIP2),
                        kb("v1_visual"), train("free"), cand("kb94_kbtype", candidate_space="KB_ONLY_POOL", n_candidate_types=None),
                        canonical_method_name=f"NG3 {arm}: {d3b.get(arm, arm)}", method_family="domain-reducing matching (KB-only)",
                        method_description=d3b.get(arm, arm), metrics=mets, src=src, key=f"settings/{setting}/pool/{arm}",
                        experiment_role=role if setting == "main" else "DIAGNOSTIC", metric_level="QUERY_GROUP", metric_type_basis="KB_TYPE",
                        evaluation_protocol="NG3 KB-only matching (R@1 over query groups)", evaluation_mode="RANKING",
                        notes=f"KB-internal diagnostic; setting {setting}")
    # NG4
    src = R + "ng4_retrieval_dev_v2.json"
    o = ctx.json(src, "NG4")
    if o:
        d4 = {"H0": ("SurgIR-R (R14)", None, "BASELINE"), "H1": (None, "R14 + family prior from R14", "ABLATION"),
              "H2": (None, "R14 + family-text prior", "NEGATIVE_RESULT"), "H3": (None, "R14 + family prototypes (367 reviewed KB images)", "NEGATIVE_RESULT"),
              "H4": (None, "R14 + RRF of the H2 and H3 family orders", "NEGATIVE_RESULT")}
        for arm, blk in (o.get("metrics") or {}).items():
            canon, desc, role = d4.get(arm, (None, arm, "DIAGNOSTIC"))
            mets = MX.ranking(blk.get("records"))
            mets["l2_accuracy"] = mets.get("recall_at_1")
            mets["extra_metrics"] = {k: v for k, v in (blk.get("records") or {}).items() if k.startswith("Family")}
            fields, parts = {}, []
            if canon is None:
                fields.update(canonical_method_name=f"NG4 {arm}: {desc}", method_family="family prior re-ranking", method_description=desc,
                              candidate_top_k=20, candidate_generator="R14")
                parts = [dict(SIGLIP2, **SIGLIP2_TEXT), kb("v1_r14"), train("free")]
            ctx.add("NG4", arm, *parts, ds("dev_v2"), view("dual", ("i2i", "i2t")), cand("kb94_kbtype"), canon=canon, metrics=mets, src=src,
                    key=f"metrics/{arm}", experiment_role=role, metric_level="RECORD", **RANK, **fields)
    src = R + "ng4_e2e_dev_v2.json"
    o = ctx.json(src, "NG4")
    if o:
        for arm, blk in (o.get("results") or {}).items():
            canon = "SurgIR-V" if arm == "P0" else ("SurgIR-V H4 candidates" if arm == "H4" else None)
            if canon is None:
                nm = f"SurgIR-V {arm} candidates"
                CANON.setdefault(nm, _m("candidate-assisted VLM", f"{arm} (NG4) top-5 names + Qwen3.5-9B", _SV, kbp="v1_r14", cd="topk", vlm=True,
                                        candidate_top_k=5, candidate_generator=f"{arm} (NG4)"))
                canon = nm
            _vlm_record(ctx, "NG4", f"e2e:{arm}", blk, src, f"results/{arm}", canon, "BASELINE" if arm == "P0" else "NEGATIVE_RESULT")
    # NG5
    src = R + "ng5_dev_v2.json"
    o = ctx.json(src, "NG5")
    if o:
        cm = {"A:M0": "Qwen3.5-9B Zero-shot", "A:M1": "SurgIR-V", "A:M2": "SurgIR-V top-20 (A20)", "A:M3": "SurgIR-V H4 candidates",
              "B:M0": "qwen4-max Zero-shot (controlled)", "B:M1": "qwen4-max controlled + R14 top-5", "B:M2": "qwen4-max controlled + R14 top-20",
              "B:M3": "qwen4-max controlled + H4 top-5", "R:M0": "qwen4-max Zero-shot (provider default)",
              "R:M1": "qwen4-max provider default + R14 top-5", "R:M2": "qwen4-max provider default + R14 top-20",
              "R:M3": "qwen4-max provider default + H4 top-5"}
        for arm, blk in o["results"].items():
            role = "BASELINE" if arm.endswith("M0") or arm == "A:M1" else ("SENSITIVITY" if arm.startswith("R:") else "ABLATION")
            _vlm_record(ctx, "NG5", arm, blk, src, f"results/{arm}", cm[arm], role,
                        extra_note="reference arm (provider default; descriptive only)" if arm.startswith("R:") else None)
    # NG6
    src = R + "ng6a_dev_v2.json"
    o = ctx.json(src, "NG6")
    if o:
        gm = {"F0": "DINOv2 direct retrieval (R2)", "F1": "SigLIP2 I2I + rotation (R12b)", "F2": "SigLIP2 I2T KB v1 texts (R13)", "F3": "R14 (SurgIR-R)", "F4": "H4 (NG4)"}
        for arm, blk in (o.get("results") or {}).items():
            nm = "SurgIR-V" if arm == "F3" else ("SurgIR-V H4 candidates" if arm == "F4" else f"Qwen3.5-9B + {gm[arm]} top-5 candidates")
            if nm not in CANON:
                CANON[nm] = _m("candidate-assisted VLM", f"{gm[arm]} top-5 names + Qwen3.5-9B (NG6 6A)", _SV, kbp="v1_r14", cd="topk", vlm=True,
                               candidate_top_k=5, candidate_generator=gm[arm])
            r = dict(blk.get("records") or {})
            r["L1"], r["L2"] = r.get("vlm_L1"), r.get("vlm_L2")
            u = dict(blk.get("unique_pairs") or {})
            u["L2"] = u.get("vlm_L2")
            b2 = dict(blk, records=r, unique_pairs=u)
            rec = _vlm_record(ctx, "NG6", f"6A:{arm}", b2, src, f"results/{arm}", nm, "BASELINE" if arm == "F3" else "ABLATION")
            rec["recall_at_5"] = dig(blk, "records", "R@5")
            rec["mrr"] = dig(blk, "records", "MRR")
    src = R + "ng6_dev_v2.json"
    o = ctx.json(src, "NG6")
    if o:
        cm = {"T0": "qwen4-max controlled + R14 top-5", "T1": "qwen4-max thinking + R14 top-5", "T2": "qwen4-max controlled + H4 top-5",
              "T3": "qwen4-max thinking + H4 top-5", "T4": "qwen4-max controlled + R14 top-5 + D0 references",
              "T5": "qwen4-max thinking + R14 top-5 + D0 references"}
        groups: dict = {}
        for arm, blk in (o.get("per_run") or {}).items():
            cond, rep = arm[:2], arm[2:]
            rec = _vlm_record(ctx, "NG6", f"6B:{arm}", blk, src, f"per_run/{arm}", cm[cond], "DIAGNOSTIC",
                              {"method_version": f"NG6 replicate {rep} (seed {blk.get('seed')})"},
                              extra_note=f"replicate {rep} (seed {blk.get('seed')})")
            rec["training_seeds"] = [blk.get("seed")] if blk.get("seed") is not None else None
            groups.setdefault(cond, []).append(rec)
        for cond, recs in sorted(groups.items()):
            vals = [r["l2_accuracy"] for r in recs if r["l2_accuracy"] is not None]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else None
            l1 = [r["l1_accuracy"] for r in recs if r["l1_accuracy"] is not None]
            role = "BASELINE" if cond == "T0" else ("NEGATIVE_RESULT" if cond in ("T2", "T4") else "ABLATION")
            ctx.add("NG6", f"6B:{cond}(mean of 3)", ds("dev_v2"), _vlm_view(), cand("topk"), canon=cm[cond],
                    metrics={"l2_accuracy": mean, "l1_accuracy": (sum(l1) / len(l1)) if l1 else None}, src=src, key=f"per_run/{cond}R1..R3",
                    experiment_role=role, metric_level="RECORD", **STRICT, seed_mean=mean, seed_std=sd,
                    method_version="NG6 mean of 3 replicates",
                    seed_metrics={r["original_method_id"]: r["l2_accuracy"] for r in recs},
                    llm_api_calls=sum(r["llm_api_calls"] or 0 for r in recs) or None,
                    notes="mean / sd over the 3 replicate runs, computed by the registry from the per-run records")
        ctx.placeholder("NG5", "M4", ds("dev_v2"), _vlm_view(), cand("topk"), status="NOT_EXECUTED", why="NG5 stopped after M0-M3 as specified; M4 not run.",
                        canonical_method_name="NG5 M4 (planned, not run)", method_family="candidate-assisted VLM", experiment_role="ABLATION")
