"""Benchmark phase 1 (B01-B17, B16S, B17S on UFG-SIC test_v2), the controlled comparison C0-C4, and the UFG-SIC
single-view ablation (V01-V09, D01-D03) that opened the HOSPI validation. All evaluated with unified_type_v1
(bp1_taxonomy_v1: 94 KB types -> 93 evaluation types; 23 present in test_v2)."""
from __future__ import annotations

from .. import metrics as MX
from ..common import ds, view
from . import dig, num, run_pred

BP1_JSON = "main:SurgIR_Bench/reports/benchmark_phase1_results.json"
BP1C_JSON = "main:SurgIR_Bench/reports/benchmark_rar_surgir_controlled.json"
VA_JSON = "main:SurgIR_Bench/reports/ufgsic_single_view_ablation.json"
BP1_MD = "main:SurgIR_Bench/docs/benchmark_phase1_results_ufgsic.md"

CANON_OF = {
    "B01": "EfficientNet-B7 Linear Probe", "B02": "EfficientNet-B7 Fine-tuning", "B03": "ViT-B/16 Linear Probe",
    "B04": "ViT-B/16 Fine-tuning", "B05": "CLIP Zero-shot", "B06": "SigLIP2 Zero-shot", "B07": "Qwen3.5-9B Zero-shot",
    "B08": "qwen4-max Zero-shot (controlled)", "B09": "Text RAG (E2)", "B10": "FineG-RAG (adapted, E3 01500004)", "B11": "SurgIR-V", "B12": "DINOv2 direct retrieval (R2)",
    "B13": "SigLIP2 I2I + rotation (R12b)", "B14": "SigLIP2 I2T KB v1 texts (R13)", "B15": "SurgIR-R (R14)",
    "B16": "RAR (CLIP)", "B17": "G2D (CLIP)", "B16S": "RAR-SigLIP2", "B17S": "G2D-SigLIP2",
}
COMPS = {  # which components see the images (for the view fields)
    "B05": ("i2t",), "B06": ("i2t",), "B12": ("i2i",), "B13": ("i2i",), "B14": ("i2t",), "B15": ("i2i", "i2t"),
    "B11": ("i2i", "i2t", "cand"), "B16": ("i2i", "cand"), "B17": ("i2i", "cand"), "B16S": ("i2i", "cand"),
    "B17S": ("i2i", "cand"), "B10": ("i2i",),
}
ROLE = {"B11": "MAIN_METHOD", "B15": "ABLATION", "B16S": "SENSITIVITY", "B17S": "SENSITIVITY"}


def _eff(e: dict | None, arm: str | None) -> dict:
    if not isinstance(e, dict):
        return {}
    if arm and isinstance(e.get(arm), dict):
        base = dict(e)
        base.update(e[arm])
        e = base
    out = {}
    tp = e.get("total_params")
    if isinstance(tp, list):
        out["model_parameters"] = int(sum(x for x in tp if num(x)))
    elif num(tp) is not None:
        out["model_parameters"] = int(tp)
    if num(e.get("trainable_params")) is not None:
        out["trainable_parameters"] = int(e["trainable_params"])
    if num(e.get("train_seconds_mean")) is not None:
        out["training_time_s"] = float(e["train_seconds_mean"])
    for k in ("latency_ms_per_pair", "latency_ms_per_record"):
        if num(e.get(k)) is not None:
            out["online_inference_ms_per_record"] = float(e[k])
    if num(e.get("encode_ms_per_pair")) is not None:
        out["encoding_ms_per_record"] = float(e["encode_ms_per_pair"])
    if num(e.get("rank_ms_per_pair")) is not None:
        out["retrieval_ms_per_record"] = float(e["rank_ms_per_pair"])
    if num(e.get("peak_gpu_memory_mb")) is not None:
        out["peak_gpu_memory_mb"] = float(e["peak_gpu_memory_mb"])
    for k in ("vlm_calls", "calls"):
        if num(e.get(k)) is not None:
            out["llm_api_calls"] = int(e[k])
    if num(e.get("vlm_latency_ms_per_call")) is not None:
        out["vlm_latency_ms_per_call"] = float(e["vlm_latency_ms_per_call"])
    if num(e.get("input_tokens")) is not None:
        out["input_tokens"] = int(e["input_tokens"])
    if num(e.get("output_tokens")) is not None:
        out["output_tokens"] = int(e["output_tokens"])
    if num(e.get("cost_usd_recorded")) is not None and e.get("api"):
        out["api_cost_usd"] = float(e["cost_usd_recorded"])
    gpu = e.get("gpu")
    if isinstance(gpu, list) and gpu:
        gpu = ", ".join(sorted({g.get("name", "?") for g in gpu if isinstance(g, dict)}))
    if isinstance(gpu, str):
        out["hardware"] = gpu
    return out


def ingest(ctx) -> None:
    _bp1(ctx)
    _controlled(ctx)
    _view_ablation(ctx)


def _bp1(ctx) -> None:
    o = ctx.json(BP1_JSON, "BP1")
    if not o:
        return
    eff = o.get("efficiency", {})
    comps = {}
    for fam in ("primary", "secondary", "primary_amendment_2", "exploratory_amendment_3"):
        for name, c in (o.get(fam) or {}).items():
            a, _, b = name.partition(" - ")
            if a == "B11":
                comps[b] = (fam, name, c)
    for mid, m in o["methods"].items():
        canon = CANON_OF.get(mid)
        arms = m["arms"]
        supervised = m["kind"] == "supervised"
        arm_list = ["seed_mean"] if supervised else list(arms)
        for arm in arm_list:
            a = arms[arm] if not supervised else arms["seed42"]
            run = None if supervised else a.get("run")
            key = f"methods/{mid}/arms/{arm}" if not supervised else f"methods/{mid}/seed_summary"
            this_canon = canon
            arm_id = mid
            extra_fields = {}
            if mid == "B08":
                this_canon = "qwen4-max Zero-shot (controlled)" if arm == "controlled" else "qwen4-max Zero-shot (provider default)"
                arm_id = f"B08-{arm}"
            if supervised:
                ss = m.get("seed_summary", {})
                mets = dict(l2_accuracy=dig(ss, "L2_accuracy", "mean"), l1_accuracy=dig(ss, "L1_accuracy", "mean"),
                            l2_macro_f1=dig(ss, "L2_macro_f1", "mean"), l1_macro_f1=dig(ss, "L1_macro_f1", "mean"))
                seeds = {}
                for s, blk in arms.items():
                    seeds[s] = dict(L2=dig(blk, "all", "L2", "accuracy"), L1=dig(blk, "all", "L1", "accuracy"),
                                    L2_macro_f1=dig(blk, "all", "L2", "macro_f1"),
                                    unique_pair_L2=dig(blk, "unique_pairs", "L2", "accuracy"))
                up = [v["unique_pair_L2"] for v in seeds.values() if num(v["unique_pair_L2"]) is not None]
                extra_fields.update(seed_metrics=seeds, seed_mean=dig(ss, "L2_accuracy", "mean"),
                                    seed_std=dig(ss, "L2_accuracy", "sd"),
                                    unique_pair_l2_accuracy=(sum(up) / len(up) if up else None),
                                    notes=f"mean of 3 seeds (epochs chosen in dev: {dig(m, 'selection', 'chosen_epochs')}); dual-view pair training (summed pair features), dual-view test",
                                    training_input_view="TopCam+SideView (pair)", supervised_view_regime="DUAL_TRAIN_DUAL_TEST",
                                    prediction_file=run_pred(ctx, arms["seed42"].get("run")))
            else:
                mets = MX.bp1_level(a.get("all"))
                up = MX.bp1_level(a.get("unique_pairs"))
                if up.get("l2_accuracy") is not None:
                    mets["unique_pair_l2_accuracy"] = up["l2_accuracy"]
                mets = MX.merge(mets, MX.ranking(dig(a, "retrieval", "all", "eval_type")))
                gen = a.get("generative")
                if isinstance(gen, dict):
                    ex = {k: v for k, v in gen.items() if num(v) is not None}
                    mets.setdefault("extra_metrics", {}).update({f"generative.{k}": v for k, v in ex.items()})
            rg = dig(o, "rar_g2d", mid)
            if isinstance(rg, dict) and not supervised:
                extra_fields.update(candidate_gt_coverage=num(rg.get("candidate_coverage")),
                                    corrected=num(rg.get("corrections")), corrupted=num(rg.get("corruptions")),
                                    comparison_baseline_id="direct top-1 of the candidate generator")
                if num(rg.get("corrections")) is not None and num(rg.get("corruptions")) is not None:
                    extra_fields["net_correction"] = int(rg["corrections"] - rg["corruptions"])
                mets.setdefault("extra_metrics", {})["direct_top1_L2"] = rg.get("direct_top1_L2")
            c = comps.get(mid)
            if c and mid != "B11":
                fam, name, cc = c
                d = cc if "diff" in cc else cc.get("L2", {})
                if num(d.get("diff")) is not None:
                    mets.setdefault("extra_metrics", {})["L2_diff_vs_B11"] = -d["diff"]
                    ci = d.get("ci_dup") or [None, None]
                    mets["extra_metrics"]["L2_diff_vs_B11_ci_dup"] = [(-ci[1] if num(ci[1]) is not None else None), (-ci[0] if num(ci[0]) is not None else None)]
                extra_fields.update(p_value=num(d.get("p_mcnemar")), adjusted_p_value=num(d.get("p_holm")),
                                    comparison_baseline_id=f"BP1:B11 ({fam}: {name})")
            vw = view("dual", COMPS.get(mid, ()))
            if m["kind"] == "generative" or mid in ("B11",):
                vw["inference_input_view"] = "TopCam+SideView (both images in the prompt)"
            role = ROLE.get(mid, "BASELINE")
            space_over = {}
            if m["kind"] == "generative" and mid != "B11":
                from ..common import cand
                space_over = cand("open_unified")
            elif mid == "B11":
                space_over = dict(evaluation_taxonomy_version="bp1_taxonomy_v1 (unified_type_v1 answer mapping)")
            rec = ctx.add("BP1", arm_id, ds("test_v2"), vw, space_over, canon=this_canon, metrics=mets, src=BP1_JSON,
                          key=key, experiment_role=role, metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                          evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED", evaluator_version="unified_type_v1",
                          prediction_file=extra_fields.pop("prediction_file", None) or run_pred(ctx, run),
                          more_sources=[(BP1_MD, None)], **_eff(eff.get(mid), arm if mid in ("B08", "B07", "B09", "B10", "B11") else None),
                          **extra_fields)
            if mid in ("B05", "B06") and a.get("common_space"):
                from ..common import cand
                cs = MX.bp1_level(a["common_space"])
                ctx.add("BP1", arm_id, ds("test_v2"), vw, cand("dev24"), canon=this_canon, metrics=cs, src=BP1_JSON,
                        key=f"{key}/common_space", experiment_role="SENSITIVITY", metric_level="RECORD",
                        metric_type_basis="EVAL_TYPE", evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED",
                        evaluator_version="unified_type_v1", prediction_file=rec["prediction_file"],
                        notes="common space = the dev_v2-seen types (sensitivity of the zero-shot classifiers)")
            if not supervised and isinstance(dig(a, "retrieval", "all", "kb_type"), dict):
                kbm = MX.ranking(dig(a, "retrieval", "all", "kb_type"))
                if "recall_at_1" in kbm:
                    kbm["l2_accuracy"] = kbm["recall_at_1"]
                ctx.add("BP1", arm_id, ds("test_v2"), vw, canon=this_canon, metrics=kbm, src=BP1_JSON,
                        key=f"{key}/retrieval/all/kb_type", experiment_role=role, metric_level="RECORD",
                        metric_type_basis="KB_TYPE", evaluation_protocol="unified_type_v1 retrieval (raw KB type rank)",
                        evaluation_mode="RANKING", evaluator_version="unified_type_v1", prediction_file=rec["prediction_file"],
                        notes="raw KB-type ranking metrics (no 94->93 merge); l2_accuracy = KB-type R@1")


def _controlled(ctx) -> None:
    o = ctx.json(BP1C_JSON, "BP1C")
    if not o:
        return
    from ..common import cand
    from ..methods import canon_parts  # noqa: F401
    defs = {
        "C0": ("SurgIR-R (R14)", "R14 direct top-1 (frozen TV2A candidates)", "BASELINE", {}),
        "C1": ("RAR (CLIP)", "RAR as in BP1 B16 (same run)", "BASELINE", {}),
        "C2": (None, "RAR recognition mechanism with R14 candidates (CLIP retriever replaced by R14)", "ABLATION",
               dict(candidate_generator="R14 (SurgIR-R)", candidate_top_k=5)),
        "C3": (None, "C2 + compact knowledge (the SurgIR request text)", "ABLATION",
               dict(candidate_generator="R14 (SurgIR-R)", candidate_top_k=5)),
        "C4": ("SurgIR-V", "SurgIR (TV2A run)", "MAIN_METHOD", {}),
    }
    runs = o.get("runs", {})
    tr = o.get("transitions", {})
    for cid, cblk in o["conditions"].items():
        canon, desc, role, over = defs[cid]
        mets = MX.bp1_level(cblk.get("all"))
        up = MX.bp1_level(cblk.get("unique_pairs"))
        if up.get("l2_accuracy") is not None:
            mets["unique_pair_l2_accuracy"] = up["l2_accuracy"]
        t = tr.get(cid) or {}
        fields = {}
        if t:
            fields.update(corrected=num(t.get("corrected")), corrupted=num(t.get("corrupted")),
                          corruption_rate=num(t.get("corruption_rate")),
                          conditional_correction_rate=num(t.get("correction_rate")),
                          comparison_baseline_id=f"BP1C:C0 ({t.get('reference')})")
            if num(t.get("corrected")) is not None and num(t.get("corrupted")) is not None:
                fields["net_correction"] = int(t["corrected"] - t["corrupted"])
        u = dig(o, "utilisation", cid)
        if isinstance(u, dict) and num(u.get("coverage")) is not None:
            fields["candidate_gt_coverage"] = u["coverage"]
        run = runs.get(cid) if isinstance(runs, dict) else None
        if canon:
            base_cand = {}
        else:
            from ..common import QWEN35
            base_cand = dict(cand("topk_rerank"), **QWEN35, uses_vlm=True, method_family="RAG VLM",
                             canonical_method_name=f"BP1C {cid}: {cblk.get('name')}", method_description=desc,
                             kb_version="KB v1", uses_external_kb=True, training_regime="TRAINING_FREE", training_free=True,
                             uses_task_labels=False)
        ctx.add("BP1C", cid, ds("test_v2"), view("dual", ("i2i", "i2t", "cand")), base_cand, over, canon=canon, metrics=mets,
                src=BP1C_JSON, key=f"conditions/{cid}", experiment_role=role, metric_level="RECORD",
                metric_type_basis="EVAL_TYPE", evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED",
                evaluator_version="unified_type_v1", prediction_file=run_pred(ctx, run if isinstance(run, str) else None),
                notes=f"{cblk.get('name')}: {desc}", **fields)


def _view_ablation(ctx) -> None:
    o = ctx.json(VA_JSON, "HOSPI1")
    if not o:
        return
    canon_of = {"SigLIP2 I2I (R12b)": "SigLIP2 I2I + rotation (R12b)", "SigLIP2 I2T (R13)": "SigLIP2 I2T KB v1 texts (R13)",
                "R14 fusion": "SurgIR-R (R14)", "DINOv2 (R2, supplementary)": "DINOv2 direct retrieval (R2)"}
    comps_of = {"SigLIP2 I2I (R12b)": ("i2i",), "SigLIP2 I2T (R13)": ("i2t",), "R14 fusion": ("i2i", "i2t"),
                "DINOv2 (R2, supplementary)": ("i2i",)}
    vmap = {"TopCam": "top", "SideView": "side", "Dual": "dual"}
    for cid, c in o["conditions"].items():
        r = o["results"][cid]
        vw = view(vmap[c["view"]], comps_of[c["retriever"]])
        dsp = ds("test_v2")
        if c["view"] == "TopCam":
            dsp["n_unique_images"] = None
        mets = MX.merge(MX.bp1_level(r.get("all")), MX.ranking(dig(r, "all", "retrieval", "eval_type")))
        up = MX.bp1_level(r.get("unique_pairs"))
        if up.get("l2_accuracy") is not None:
            mets["unique_pair_l2_accuracy"] = up["l2_accuracy"]
        role = "DIAGNOSTIC" if c["view"] != "Dual" else "BASELINE"
        rec = ctx.add("HOSPI1", cid, dsp, vw, canon=canon_of[c["retriever"]], metrics=mets, src=VA_JSON,
                      key=f"results/{cid}", experiment_role=role, metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                      evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED", evaluator_version="unified_type_v1",
                      prediction_file=f"main:SurgIR_Bench/retrieval/view_ablation_test_v2",
                      notes=f"{c['retriever']}, view {c['view']}; rankings recomputed per view (single-view features, no dual candidates)")
        kbm = MX.ranking(dig(r, "all", "retrieval", "kb_type"))
        if kbm:
            kbm["l2_accuracy"] = kbm.get("recall_at_1")
            ctx.add("HOSPI1", cid, dsp, vw, canon=canon_of[c["retriever"]], metrics=kbm, src=VA_JSON,
                    key=f"results/{cid}/all/retrieval/kb_type", experiment_role=role, metric_level="RECORD",
                    metric_type_basis="KB_TYPE", evaluation_protocol="unified_type_v1 retrieval (raw KB type rank)",
                    evaluation_mode="RANKING", evaluator_version="unified_type_v1", prediction_file=rec["prediction_file"],
                    notes="raw KB-type ranking metrics; l2_accuracy = KB-type R@1")
