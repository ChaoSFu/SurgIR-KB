"""HOSPI-Tools external validation: phase 2 (H01-H04 frozen-KB retrieval on G1 + G2, single image; primary =
single-instrument frames after amendment 1, sensitivity = folder labels) and phase 3 (B01-B17 on G1, 1,010 single-
instrument images, plus the matched UFG-SIC test_v2 TopCam subset of 288 records and the TopCam-trained supervised
models on all 516 test_v2 TopCam images)."""
from __future__ import annotations

from .. import metrics as MX
from ..common import cand, ds, view
from . import dig, num
from .bp1 import CANON_OF, COMPS

P2_JSON = "main:SurgIR_Bench/reports/hospi_frozen_kb_retrieval.json"
P2_FOLDER_JSON = "main:SurgIR_Bench/reports/hospi_frozen_kb_retrieval_folder_labels.json"
P3_JSON = "main:SurgIR_Bench/reports/hospi_g1_benchmark_results.json"
P3_MD = "main:SurgIR_Bench/docs/hospi_phase3_results.md"
P2_MD = "main:SurgIR_Bench/docs/hospi_external_validation_results.md"

H_CANON = {"H01": "DINOv2 direct retrieval (R2)", "H02": "SigLIP2 I2I + rotation (R12b)",
           "H03": "SigLIP2 I2T KB v1 texts (R13)", "H04": "SurgIR-R (R14)"}
H_COMPS = {"H01": ("i2i",), "H02": ("i2i",), "H03": ("i2t",), "H04": ("i2i", "i2t")}


def ingest(ctx) -> None:
    _phase2(ctx)
    _phase3(ctx)


def _phase2(ctx) -> None:
    for loc, sens in ((P2_JSON, False), (P2_FOLDER_JSON, True)):
        o = ctx.json(loc, "HOSPI2")
        if not o:
            continue
        for grp, levels in o["results"].items():
            g = grp.split(" ")[0]
            subset = grp[len(g):].strip() or "all"
            if sens and subset != "all":
                continue
            for h, blk in levels["all"].items():
                mets = MX.merge(MX.flat(blk), MX.ranking(blk.get("eval_type")))
                n = blk.get("n")
                dsp = ds("hospi_p2", dataset_group=g, subset_name=subset, n_records=n, n_unique_images=n,
                         n_evaluation_types=num(blk.get("n_L2")), n_evaluation_families=num(blk.get("n_L1")),
                         split_version=("hospi_mapping_v1, folder labels (pre-amendment frame set)" if sens else
                                        "hospi_mapping_v1 + amendment 1 (single-instrument frames)"))
                role = "SENSITIVITY" if sens else ("MAIN_METHOD" if h == "H04" else "BASELINE")
                rec = ctx.add("HOSPI2", h + ("-folder" if sens else ""), dsp, view("single", H_COMPS[h]),
                              cand("kb94_eval", evaluation_taxonomy_version="hospi_mapping_v1 -> bp1 evaluation types",
                                   candidate_mapping_version="hospi_mapping_v1"),
                              canon=H_CANON[h], metrics=mets, src=loc, key=f"results/{grp}/all/{h}",
                              experiment_role=role, metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                              evaluation_protocol="hospi_phase2 unified (eval type)", evaluation_mode="UNIFIED",
                              evaluator_version=str(o.get("evaluator")), more_sources=[(P2_MD, None)],
                              prediction_file="main:SurgIR_Bench/retrieval/hospi_frozen_kb_g12",
                              notes=("folder labels: sensitivity analysis on the pre-amendment frame set" if sens else
                                     "single-instrument frames (amendment 1, post hoc)"))
                kbm = MX.ranking(blk.get("kb_type"))
                if kbm and not sens and subset == "all":
                    kbm["l2_accuracy"] = kbm.get("recall_at_1")
                    ctx.add("HOSPI2", h, dsp, view("single", H_COMPS[h]),
                            cand("kb94_kbtype", candidate_mapping_version="hospi_mapping_v1"), canon=H_CANON[h], metrics=kbm,
                            src=loc, key=f"results/{grp}/all/{h}/kb_type", experiment_role=role, metric_level="RECORD",
                            metric_type_basis="KB_TYPE", evaluation_protocol="hospi_phase2 retrieval (raw KB type rank)",
                            evaluation_mode="RANKING", evaluator_version=str(o.get("evaluator")),
                            prediction_file=rec["prediction_file"], notes="raw KB-type ranking; l2_accuracy = KB-type R@1")


def _sup_name(mid: str, suffix: str) -> str:
    return f"{CANON_OF[mid]} ({suffix})"


def _phase3(ctx) -> None:
    o = ctx.json(P3_JSON, "HOSPI3")
    if not o:
        return
    eff = o.get("efficiency", {})
    corr = dig(o, "rr", "correction") or {}
    table_e = dig(o, "rr", "table_e") or {}
    for mid in o["table_a"]:
        ta = o["table_a"][mid]
        canon = CANON_OF[mid]
        supervised = mid in ("B01", "B02", "B03", "B04")
        if mid == "B08":
            canon = "qwen4-max Zero-shot (controlled)"
        over: dict = {}
        if supervised:
            over = dict(canonical_method_name=_sup_name(mid, "TopCam-trained"), training_input_view="TopCam",
                        supervised_view_regime="TOPCAM_TRAIN_TOPCAM_TEST",
                        method_description=f"{CANON_OF[mid]} trained on the 94 dev_v2 TopCam images (3 seeds), single-image inference")
        elif mid in ("B07", "B08", "B09", "B10", "B11", "B16", "B17"):
            over = dict(method_version="single-image prompt (HOSPI phase 3)")
        space = {}
        if mid in ("B07", "B08", "B09", "B10"):
            space = cand("open_unified", candidate_mapping_version="hospi_mapping_v1")
        e = eff.get(mid) or {}
        ef = {}
        if num(e.get("online_latency_ms")) is not None:
            ef["online_inference_ms_per_record"] = float(e["online_latency_ms"])
        if num(e.get("total_params")) is not None:
            ef["model_parameters"] = int(e["total_params"])
        if num(e.get("trainable_params")) is not None:
            ef["trainable_parameters"] = int(e["trainable_params"])
        if num(e.get("source_training_seconds_mean")) is not None:
            ef["training_time_s"] = float(e["source_training_seconds_mean"])
        if num(e.get("peak_gpu_memory_mb")) is not None:
            ef["peak_gpu_memory_mb"] = float(e["peak_gpu_memory_mb"])
        if num(e.get("vlm_calls")) is not None:
            ef["llm_api_calls"] = int(e["vlm_calls"])
        hw = e.get("hardware")
        if isinstance(hw, list):
            hw = ", ".join(sorted({h.get("name", "?") for h in hw if isinstance(h, dict)}))
        if isinstance(hw, str):
            ef["hardware"] = hw
        # ---- HOSPI G1 (main)
        if supervised:
            summ = ta.get("summary", {})
            mets = {f: dig(summ, k, "mean") for k, f in (("L2_acc", "l2_accuracy"), ("L1_acc", "l1_accuracy"),
                                                       ("L2_macro_f1", "l2_macro_f1"), ("L1_macro_f1", "l1_macro_f1"),
                                                       ("macro_recall", "macro_recall"))}
            mets = {k: v for k, v in mets.items() if v is not None}
            seeds = {s: dict(L2=v.get("L2_acc"), L1=v.get("L1_acc"), L2_macro_f1=v.get("L2_macro_f1")) for s, v in ta.get("seeds", {}).items()}
            sup = dict(seed_metrics=seeds, seed_mean=dig(summ, "L2_acc", "mean"), seed_std=dig(summ, "L2_acc", "sd"),
                       notes="mean of 3 seeds")
        else:
            mets = MX.flat(ta)
            sup = {}
        mets["unique_image_l2_accuracy"] = dig(o, "unique", mid, "unique")
        fields = dict(ef)
        if mid in (table_e.get("hospi") or {}):
            te = table_e["hospi"][mid]
            fields.update(candidate_gt_coverage=num(te.get("coverage")), corrected=num(te.get("corrected")),
                          corrupted=num(te.get("corrupted")), comparison_baseline_id=f"candidate generator top-1 ({te.get('candidates')})")
            if num(te.get("corrected")) is not None:
                fields["net_correction"] = int(te["corrected"] - te["corrupted"])
            c = dig(corr, "hospi", mid) or {}
            if num(c.get("corruption_rate")) is not None:
                fields["corruption_rate"] = c["corruption_rate"]
                fields["conditional_correction_rate"] = c.get("correction_rate")
        role = "MAIN_METHOD" if mid in ("B11", "B15") else "BASELINE"
        runs = dig(o, "runs", mid, "hospi")
        pred = None
        if isinstance(runs, list) and runs:
            pred = f"main:SurgIR_Bench/{runs[0]}"
        elif isinstance(runs, str):
            pred = f"main:SurgIR_Bench/{runs}"
        rec = ctx.add("HOSPI3", mid, ds("hospi_g1"), view("single", COMPS.get(mid, ())), space, over, canon=canon,
                      metrics=mets, src=P3_JSON, key=f"table_a/{mid}", experiment_role=role, metric_level="RECORD",
                      metric_type_basis="EVAL_TYPE", evaluation_protocol="hospi_phase3_eval_v1", evaluation_mode="UNIFIED",
                      evaluator_version=o.get("version"), prediction_file=pred, more_sources=[(P3_MD, None)],
                      candidate_mapping_version="hospi_mapping_v1", **sup, **fields)
        # ---- domain subsets
        for dom, blk in (o.get("table_d", {}).get(mid) or {}).items():
            dm = {"l1_accuracy": blk.get("L1"), "l2_accuracy": blk.get("L2")}
            ctx.add("HOSPI3", mid, ds("hospi_g1", subset_name=dom, n_records=dig(o, "n_domain", dom),
                                      n_unique_images=dig(o, "n_domain", dom), n_evaluation_types=None),
                    view("single", COMPS.get(mid, ())), space, over, canon=canon, metrics=dm, src=P3_JSON,
                    key=f"table_d/{mid}/{dom}", experiment_role="DIAGNOSTIC", metric_level="RECORD",
                    metric_type_basis="EVAL_TYPE", evaluation_protocol="hospi_phase3_eval_v1", evaluation_mode="UNIFIED",
                    evaluator_version=o.get("version"), prediction_file=pred, candidate_mapping_version="hospi_mapping_v1",
                    notes=f"domain subset {dom} of G1" + ("; mean of 3 seeds" if supervised else ""))
        # ---- protocol B (24 dev-seen types) on HOSPI
        if mid in (o.get("table_c") or {}):
            ctx.add("HOSPI3", mid, ds("hospi_g1"), view("single", COMPS.get(mid, ())), cand("dev24"), over, canon=canon,
                    metrics={"l2_accuracy": o["table_c"][mid]["B"]}, src=P3_JSON, key=f"table_c/{mid}/B",
                    experiment_role="SENSITIVITY", metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                    evaluation_protocol="hospi_phase3_eval_v1 (protocol B)", evaluation_mode="UNIFIED",
                    evaluator_version=o.get("version"), prediction_file=pred,
                    notes="vocabulary sensitivity: ranking restricted to the 24 dev_v2-seen types")
        # ---- matched UFG-SIC TopCam subset (288)
        cd = o.get("cross_domain", {}).get(mid) or {}
        for prot, blk in cd.items():
            um = {"l2_accuracy": blk.get("ufg_L2"), "l1_accuracy": blk.get("ufg_L1"), "macro_recall": blk.get("ufg_macro_recall")}
            um = {k: v for k, v in um.items() if v is not None}
            um["extra_metrics"] = {"hospi_minus_ufg_L2": blk.get("change"), "hospi_minus_ufg_L2_ci": blk.get("change_ci"),
                                   "retention": blk.get("retention")}
            ufields = {}
            if prot == "A" and mid in (table_e.get("ufg") or {}):
                te = table_e["ufg"][mid]
                ufields.update(candidate_gt_coverage=num(te.get("coverage")), corrected=num(te.get("corrected")),
                               corrupted=num(te.get("corrupted")), comparison_baseline_id="candidate generator top-1")
                if num(te.get("corrected")) is not None:
                    ufields["net_correction"] = int(te["corrected"] - te["corrupted"])
            if supervised:
                ufields["notes"] = "TopCam-trained models (mean of 3 seeds)"
            uruns = dig(o, "runs", mid, "ufg")
            upred = (f"main:SurgIR_Bench/{uruns[0]}" if isinstance(uruns, list) and uruns else
                     (f"main:SurgIR_Bench/{uruns}" if isinstance(uruns, str) else None))
            ctx.add("HOSPI3", mid, ds("ufg_matched_topcam", n_records=blk.get("n_ufg") or o.get("n_ufg_shared")),
                    view("top", COMPS.get(mid, ())), space if prot == "A" else cand("dev24"), over, canon=canon,
                    metrics=um, src=P3_JSON, key=f"cross_domain/{mid}/{prot}",
                    experiment_role=("BASELINE" if prot == "A" else "SENSITIVITY") if role != "MAIN_METHOD" or prot != "A" else "MAIN_METHOD",
                    metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                    evaluation_protocol="hospi_phase3_eval_v1" + ("" if prot == "A" else " (protocol B)"),
                    evaluation_mode="UNIFIED", evaluator_version=o.get("version"), prediction_file=upred,
                    candidate_mapping_version="hospi_mapping_v1", **ufields)
        # ---- supervised: full UFG test_v2 TopCam and the legacy dual-view control
        if supervised:
            ss = o["supervised_source"][mid]
            for key_, dsp, regime, nm, vw_kind, note in (
                    ("ufg_test_topcam_full", ds("test_v2"), "TOPCAM_TRAIN_TOPCAM_TEST", _sup_name(mid, "TopCam-trained"), "top",
                     "TopCam-trained, all 516 test_v2 records, TopCam image only"),
                    ("legacy_dual_view_control/hospi", ds("hospi_g1"), "DUAL_TRAIN_TOPCAM_TEST", _sup_name(mid, "dual-view-trained, single image"), "single",
                     "legacy control: frozen BP1 dual-view checkpoint, one image through forward_single (head(2f))"),
                    ("legacy_dual_view_control/ufg_shared_topcam", ds("ufg_matched_topcam"), "DUAL_TRAIN_TOPCAM_TEST",
                     _sup_name(mid, "dual-view-trained, single image"), "top",
                     "legacy control: frozen BP1 dual-view checkpoint applied to the TopCam image")):
                blk = dig(ss, *key_.split("/"))
                if not isinstance(blk, dict):
                    continue
                sm = {f: dig(blk, k, "mean") for k, f in (("L2_acc", "l2_accuracy"), ("L1_acc", "l1_accuracy"),
                                                         ("L2_macro_f1", "l2_macro_f1"), ("L1_macro_f1", "l1_macro_f1"),
                                                         ("macro_recall", "macro_recall"))}
                sm = {k: v for k, v in sm.items() if v is not None}
                seeds = {s: v for s, v in (dig(blk, "L2_acc", "seeds") or {}).items()}
                vw = view(vw_kind, ())
                ctx.add("HOSPI3", mid + ("" if key_ == "ufg_test_topcam_full" else "-legacy"), dsp, vw, cand("sup24"),
                        canon=CANON_OF[mid], canonical_method_name=nm,
                        training_input_view=("TopCam" if regime.startswith("TOPCAM") else "TopCam+SideView (pair)"),
                        supervised_view_regime=regime, metrics=sm, src=P3_JSON, key=f"supervised_source/{mid}/{key_}",
                        experiment_role="BASELINE" if key_ == "ufg_test_topcam_full" else "DIAGNOSTIC", metric_level="RECORD",
                        metric_type_basis="EVAL_TYPE", evaluation_protocol="hospi_phase3_eval_v1", evaluation_mode="UNIFIED",
                        evaluator_version=o.get("version"), seed_metrics={"L2": seeds}, seed_mean=dig(blk, "L2_acc", "mean"),
                        seed_std=dig(blk, "L2_acc", "sd"), notes=note + "; mean of 3 seeds")
