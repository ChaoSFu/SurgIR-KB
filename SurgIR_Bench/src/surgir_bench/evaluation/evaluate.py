"""Evaluate one run directory (predictions.jsonl) against the frozen ground truth.

Writes evaluated_results.jsonl, metrics.json, metrics_by_{tray,family,class}.csv, attribute_metrics.csv,
confusion_pairs.csv, error_cases.jsonl, confusion_matrix_L{1,2}.png and report.md into the run directory.
Evaluation is deterministic and can be repeated at any time (raw responses are re-parsed).
"""
from __future__ import annotations

from pathlib import Path

from ..common import read_json, read_jsonl, rel_to_bench, utc_now, write_json, write_jsonl
from ..methods.parsing import PARSER_VERSION
from .error_analysis import confusion_pairs, error_cases, symmetric_confusions
from .ground_truth import load_ground_truth
from .metrics import attribute_metrics, core_metrics, dedup, grouped, overall_metrics
from .normalization import load_aliases
from .scoring import class_signature, score_sample


def evaluate_run(run_dir: Path, benchmark_root: Path, aliases_path: Path) -> dict:
    run_dir = Path(run_dir)
    meta = read_json(run_dir / "experiment_metadata.json")
    sample_ids = meta["sample_ids"]
    gt, manifest = load_ground_truth(benchmark_root)
    if manifest["content_hash"] != meta["benchmark"]["content_hash"]:
        raise RuntimeError("benchmark content hash differs from the one used for inference - refusing to mix versions")
    al = load_aliases(aliases_path)
    preds = {}
    for r in read_jsonl(run_dir / "predictions.jsonl", tolerant=True) if (run_dir / "predictions.jsonl").exists() else []:
        preds[r["sample_id"]] = r                                     # latest record per sample
    missing_gt = [s for s in sample_ids if s not in gt]
    if missing_gt:
        raise RuntimeError(f"{len(missing_gt)} sample ids have no ground truth (e.g. {missing_gt[:3]})")
    gt_rows = [gt[s] for s in sample_ids]
    classes = class_signature(list(gt.values()))
    rows = [score_sample(gt[s], preds.get(s), al, classes) for s in sample_ids]
    questions = {q["sample_id"]: q["images"] for q in read_jsonl(benchmark_root / "questions.jsonl")}

    metrics = {
        "evaluated_at": utc_now(), "run_id": meta["run_id"], "experiment_id": meta["experiment_id"], "method": meta["method"],
        "input_mode": meta["input_mode"], "model": {k: meta["model"].get(k) for k in ("backend", "provider", "name")},
        "benchmark": meta["benchmark"], "aliases_version": al.version, "aliases_sha256": al.sha256, "parser_version": PARSER_VERSION,
        "scoring_rules": {"L3_evaluable": "variant_status == specified AND review_status == draft_normalized",
                          "unknown": "never counted as correct; not treated as a justified abstention",
                          "e2e": "all selected samples (failures count as not recognised)", "valid": "samples with a parsed prediction"},
        "overall": overall_metrics(rows),
        "dedup_sensitivity": {"note": "one sample per group of byte-identical major/minor duplicates", **core_metrics(dedup(rows))},
        "by_review_status": {k: core_metrics([r for r in rows if r["review_status"] == k]) for k in sorted({r["review_status"] for r in rows})},
        "n_samples": len(rows), "n_classes": len({r["class_id"] for r in rows}),
        "is_mock": meta["model"].get("backend") == "mock",
    }
    pairs = confusion_pairs(rows, classes)
    metrics["top_confusions_L2"] = symmetric_confusions(pairs, "L2")
    metrics["top_confusions_variant"] = symmetric_confusions(pairs, "variant (L2 correct)")
    by_tray = grouped(rows, lambda r: r["tray"])
    by_family = grouped(rows, lambda r: r["gt"]["L1"])
    by_class = grouped(rows, lambda r: r["class_id"])
    for row in by_class:
        c = next(g for g in gt_rows if g["class_id"] == row["group"])
        row.update(original_label=c["original_label"], L1=c["L1"], L2=c["L2"], L3=c["L3"],
                   variant_status=c["variant_status"], review_status=c["review_status"])
    attrs = attribute_metrics(rows)

    write_jsonl(run_dir / "evaluated_results.jsonl", rows)
    write_json(run_dir / "metrics.json", metrics)
    from ..reporting.report import write_csv, write_confusion_matrices, write_report
    write_csv(run_dir / "metrics_by_tray.csv", by_tray)
    write_csv(run_dir / "metrics_by_family.csv", by_family)
    write_csv(run_dir / "metrics_by_class.csv", by_class)
    write_csv(run_dir / "attribute_metrics.csv", attrs)
    write_csv(run_dir / "confusion_pairs.csv", pairs)
    write_jsonl(run_dir / "error_cases.jsonl", error_cases(rows, preds, questions))
    write_confusion_matrices(run_dir, rows, sorted({g["L1"] for g in gt.values()}), sorted({g["L2"] for g in gt.values()}))
    if meta.get("method") == "text_rag":
        from .retrieval_diagnostics import text_retrieval_diagnostics
        cfg = read_json(run_dir / "experiment_config.json")
        metrics["retrieval_diagnostics"] = text_retrieval_diagnostics(rows, preds, gt, Path(cfg["resolved_paths"]["knowledge_base_root"]), al)
        write_json(run_dir / "metrics.json", metrics)
    if meta.get("method") == "ad_vrag" and meta.get("ad_vrag"):
        from ..common import read_jsonl as _rj
        from .retrieval_diagnostics import ad_vrag_diagnostics
        cfg = read_json(run_dir / "experiment_config.json")
        descs = {d["type_id"]: d for d in _rj(Path(meta["ad_vrag"]["paths"]["fineg_knowledge_root"]) / "descriptions.jsonl")}
        metrics["retrieval_diagnostics"] = ad_vrag_diagnostics(rows, preds, gt, Path(cfg["resolved_paths"]["knowledge_base_root"]), descs, al)
        write_json(run_dir / "metrics.json", metrics)
    if meta.get("method") == "fineg_rag" and meta.get("fineg"):
        from ..common import read_jsonl as _rj
        from .retrieval_diagnostics import retrieval_diagnostics
        cfg = read_json(run_dir / "experiment_config.json")
        kb_root = Path(cfg["resolved_paths"]["knowledge_base_root"])
        descs = {d["type_id"]: d for d in _rj(Path(meta["fineg"]["paths"]["knowledge_root"]) / "descriptions.jsonl")}
        metrics["retrieval_diagnostics"] = retrieval_diagnostics(rows, preds, gt, kb_root, descs, al)
        write_json(run_dir / "metrics.json", metrics)
    write_report(run_dir, meta, metrics, by_tray, by_family, by_class, attrs, pairs, rows, manifest, al)
    print(f"evaluated {len(rows)} samples -> {rel_to_bench(run_dir)}")
    return metrics
