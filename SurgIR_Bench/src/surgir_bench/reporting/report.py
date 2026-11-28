"""CSV tables, confusion-matrix figures and the Markdown report of one evaluated run.
Every number in the report is read from the evaluated results of that run - nothing is simulated."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from ..evaluation.scoring import ERROR_LABELS, ERROR_TYPES


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["empty"])
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def _matrix_png(path: Path, gold: list[str], pred: list[str], labels: list[str], title: str, size: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    cols = labels + ["Other", "Unknown", "Invalid"]
    idx = {c: i for i, c in enumerate(cols)}
    M = np.zeros((len(labels), len(cols)), dtype=int)
    for g, p in zip(gold, pred):
        M[labels.index(g), idx.get(p, idx["Other"])] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        R = M / M.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(size * 1.1, size))
    im = ax.imshow(np.nan_to_num(R), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    fs = 9 if len(labels) <= 15 else 5
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=fs)
    ax.set_yticks(range(len(labels)), labels, fontsize=fs)
    ax.set_xlabel("prediction")
    ax.set_ylabel("ground truth")
    ax.set_title(title, fontsize=10)
    if len(labels) <= 15:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j]:
                    ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7, color="white" if R[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, label="row-normalised rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _label(r: dict, level: str) -> str:
    if not r["valid"]:
        return "Invalid"
    d = r[level]
    if d["unknown"] or d["missing"]:
        return "Unknown"
    return (d["pred_family"] if level == "L1" else d["pred_vocab"]) or "Other"


def write_confusion_matrices(run_dir: Path, rows: list[dict], l1_labels: list[str], l2_labels: list[str]) -> None:
    _matrix_png(run_dir / "confusion_matrix_L1.png", [r["gt"]["L1"] for r in rows], [_label(r, "L1") for r in rows],
                l1_labels, "L1 instrument family (rows: GT, row-normalised)", 8)
    _matrix_png(run_dir / "confusion_matrix_L2.png", [r["gt"]["L2"] for r in rows], [_label(r, "L2") for r in rows],
                l2_labels, "L2 instrument type (rows: GT, row-normalised)", 16)


def _fmt(m: dict | None, key: str = "e2e") -> str:
    if not m or m.get(key) is None:
        return "n/a"
    n = m["n_e2e"] if key == "e2e" else m["n_valid"]
    return f"{m[key]:.3f} ({m['n_correct'] if key == 'e2e' else round(m[key] * n)}/{n})"


def write_report(run_dir: Path, meta: dict, metrics: dict, by_tray, by_family, by_class, attrs, pairs, rows, manifest, al) -> None:
    o = metrics["overall"]
    model = meta["model"]
    L = [f"# E1 VLM zero-shot report - {model.get('name')} ({model.get('backend')})", ""]
    if metrics.get("is_mock"):
        L += ["> **MOCK BACKEND - pipeline test only.** The predictions below are configured strings, not model outputs; "
              "these numbers are NOT experimental results.", ""]
    L += [f"run `{meta['run_id']}` - status **{meta['status']}** - evaluated {metrics['evaluated_at']}", "",
          f"git {str((meta.get('git') or {}).get('commit_sha'))[:10]} on {(meta.get('git') or {}).get('branch')} "
          f"(dirty: {(meta.get('git') or {}).get('dirty')}); aliases {metrics['aliases_version']}; parser {metrics['parser_version']}", ""]
    # 1 dataset
    c = manifest["counts"]
    L += ["## 1. Dataset", "",
          f"Benchmark `{manifest['benchmark_id']}` v{manifest['benchmark_version']} (content hash {manifest['content_hash'][:12]}): "
          f"{c['samples']} dual-view samples, {c['classes']} classes, {c['class_folders']} tray/class folders "
          f"(eye {c['by_tray'].get('eye')}, major {c['by_tray'].get('major')}, minor {c['by_tray'].get('minor')}); "
          f"{c['l3_evaluable']} samples with strictly evaluable L3, {c['l3_null']} with L3 = null, {c['flagged_labels']} with flagged labels; "
          f"{c.get('unique_samples_after_dedup')} unique samples after removing byte-identical major/minor duplicates.", "",
          f"This run evaluated **{metrics['n_samples']} samples** covering {metrics['n_classes']} classes.", ""]
    # 2 model
    gen = meta.get("generation") or {}
    L += ["## 2. Model and inference configuration", "",
          "| item | value |", "|---|---|",
          f"| backend / provider | {model.get('backend')} / {model.get('provider', '-')} |",
          f"| model | {model.get('name')} |",
          f"| model version | {json.dumps((model.get('checkpoint') or {}).get('hf_snapshot_commit') or model.get('base_url') or '-')} |",
          f"| method / input mode | {meta['method']} / {meta['input_mode']} (Image 1 = topCam, Image 2 = sideView) |",
          f"| prompt | {meta['prompt']['path']} {meta['prompt']['version']} (sha256 {meta['prompt']['sha256'][:12]}) |",
          f"| generation | {json.dumps(gen)} |",
          f"| thinking | {json.dumps(model.get('thinking')) if model.get('thinking') else 'n/a'} |",
          f"| images | {json.dumps(meta.get('image_preprocessing'))} (null = original 1000x1000 resolution) |",
          f"| GPU | {json.dumps(meta.get('gpu'))} |", ""]
    res = Counter(json.dumps(r.get("model_input_resolution")) for r in _preds(run_dir))
    if res:
        L += [f"Resolution seen by the model (per image, [w, h]): {dict(res.most_common(3))}", ""]
    # 3 overall
    L += ["## 3. Overall recognition performance", "",
          "e2e = all selected samples (failures count as not recognised); valid = samples with a parsed answer.", "",
          "| metric | end-to-end | on valid outputs |", "|---|---|---|"]
    for k, lab in (("L1_accuracy", "L1 accuracy (family)"), ("L2_accuracy", "L2 accuracy (type)"),
                   ("L3_strict_accuracy", "L3 strict accuracy (verified variants)"), ("L3_strict_given_L2_correct", "L3 strict | L2 correct"),
                   ("full_identity_accuracy", "full fine-grained identity (L2 & L3)"), ("hierarchical_exact_match", "hierarchical exact match")):
        L.append(f"| {lab} | {_fmt(o[k])} | {_fmt(o[k], 'valid')} |")
    for k in ("L1", "L2", "class"):
        f = o[f"{k}_macro_f1"]
        L.append(f"| {k} macro-F1 | {f['macro_f1']} ({f['n_labels']} labels, {f['n_samples']} samples) | - |")
    L += ["", "Sensitivity / diagnostics (not primary metrics):", "",
          f"* L1 accuracy with Clamps and Forceps merged (naming-convention check): {_fmt(o['L1_accuracy_clamps_forceps_merged (diagnostic)'])}",
          f"* samples with correct L2 but wrong L1: {o['L2_correct_but_L1_wrong']}",
          f"* L3 strict incl. unverified labels: {_fmt(o['L3_strict_accuracy_incl_unverified_labels (sensitivity)'])}",
          f"* length correct under exact unit conversion only: {_fmt(o['L3_length_exact_conversion (sensitivity)'])}",
          f"* de-duplicated (byte-identical major/minor pairs counted once): L1 {_fmt(metrics['dedup_sensitivity']['L1_accuracy'])}, "
          f"L2 {_fmt(metrics['dedup_sensitivity']['L2_accuracy'])}, HEM {_fmt(metrics['dedup_sensitivity']['hierarchical_exact_match'])}"]
    for k, v in metrics["by_review_status"].items():
        L.append(f"* review_status = {k}: L1 {_fmt(v['L1_accuracy'])}, L2 {_fmt(v['L2_accuracy'])}, HEM {_fmt(v['hierarchical_exact_match'])}")
    # 4 tray
    names = {"eye": "Eye Vitrectomy", "major": "Major Laparotomy", "minor": "Minor Laparotomy"}
    L += ["", "## 4. Performance by instrument tray", "", "| tray | n | valid | L1 | L2 | L3 strict (n) | identity | HEM |", "|---|---|---|---|---|---|---|---|"]
    for t in by_tray:
        L.append(f"| {names.get(t['group'], t['group'])} | {t['n']} | {t['n_valid']} | {_n(t['L1_accuracy_e2e'])} | {_n(t['L2_accuracy_e2e'])} | "
                 f"{_n(t['L3_strict_accuracy_e2e'])} ({t['L3_strict_accuracy_n']}) | {_n(t['full_identity_accuracy_e2e'])} | {_n(t['hierarchical_exact_match_e2e'])} |")
    L.append(f"| Overall | {o['n_samples']} | {o['n_valid']} | {_n(o['L1_accuracy']['e2e'])} | {_n(o['L2_accuracy']['e2e'])} | "
             f"{_n(o['L3_strict_accuracy']['e2e'])} ({o['L3_strict_accuracy']['n_e2e']}) | {_n(o['full_identity_accuracy']['e2e'])} | {_n(o['hierarchical_exact_match']['e2e'])} |")
    # 5 family / class
    L += ["", "## 5. Performance by instrument family and class", "", "| family | n | L1 | L2 | L3 strict (n) | HEM |", "|---|---|---|---|---|---|"]
    for t in by_family:
        L.append(f"| {t['group']} | {t['n']} | {_n(t['L1_accuracy_e2e'])} | {_n(t['L2_accuracy_e2e'])} | {_n(t['L3_strict_accuracy_e2e'])} ({t['L3_strict_accuracy_n']}) | {_n(t['hierarchical_exact_match_e2e'])} |")
    L += ["", f"Per-class results for all {len(by_class)} classes: `metrics_by_class.csv`. Lowest L2 accuracy:", "",
          "| class | GT L2 / L3 | n | L2 | HEM |", "|---|---|---|---|---|"]
    for t in sorted(by_class, key=lambda x: (x["L2_accuracy_e2e"] or 0, x["group"]))[:15]:
        L.append(f"| {t['group']} {t['original_label']} | {t['L2']} / {t['L3'] or '-'} | {t['n']} | {_n(t['L2_accuracy_e2e'])} | {_n(t['hierarchical_exact_match_e2e'])} |")
    # 6 attributes
    L += ["", "## 6. Attribute-level performance (L3-evaluable samples, GT attributes only)", "",
          "| attribute | n | correct | wrong | missing | accuracy e2e | accuracy valid |", "|---|---|---|---|---|---|---|"]
    for a in attrs:
        if a["level"] == "group":
            L.append(f"| **{a['attribute']}** | {a['n_e2e']} | {a['correct']} | {a['wrong']} | {a['missing']} | {_n(a['accuracy_e2e'])} | {_n(a['accuracy_valid'])} |")
    for a in attrs:
        if a["level"] == "attribute":
            L.append(f"| {a['attribute']} | {a['n_e2e']} | {a['correct']} | {a['wrong']} | {a['missing']} | {_n(a['accuracy_e2e'])} | {_n(a['accuracy_valid'])} |")
    # 7 confusions
    L += ["", "## 7. Most frequent confusions", "", "Error types (one primary type per sample):", "", "| error type | n |", "|---|---|"]
    for k in ERROR_TYPES:
        L.append(f"| {ERROR_LABELS[k]} | {o['error_types'][k]} |")
    L += ["", "| level | ground truth | prediction | count | GT support |", "|---|---|---|---|---|"]
    for lvl in ("L1", "L2", "variant (L2 correct)"):
        for p in [x for x in pairs if x["level"] == lvl][:10]:
            L.append(f"| {lvl} | {p['gt']} | {p['pred']} | {p['count']} | {p['gt_support']} |")
    if metrics["top_confusions_L2"]:
        L += ["", "Symmetric L2 pairs: " + "; ".join(f"{x['pair']} ({x['count']})" for x in metrics["top_confusions_L2"][:10])]
    # 8 failure cases
    L += ["", "## 8. Typical failure cases", ""]
    shown = Counter()
    for r in rows:
        et = r["error_type"]
        if et == "correct" or shown[et] >= 2:
            continue
        shown[et] += 1
        L.append(f"* **{ERROR_LABELS[et]}** `{r['sample_id']}` GT {r['gt']} -> pred {r['prediction']}")
    if not shown:
        L.append("none")
    # 9 failures
    L += ["", "## 9. Unknown, parse failures and inference errors", "",
          f"* status counts: {o['status_counts']}",
          f"* inference failure rate: {o['inference_failure_rate']['value']} ({o['inference_failure_rate']['n']}/{o['inference_failure_rate']['of']})",
          f"* JSON parse failure rate: {o['json_parse_failure_rate']['value']} ({o['json_parse_failure_rate']['n']}/{o['json_parse_failure_rate']['of_responses']} responses)",
          f"* non-compliant format (JSON extracted from extra text): {o['format_noncompliance_rate']['n']}/{o['format_noncompliance_rate']['of_responses']}",
          f"* partial JSON (some levels missing): {o['partial_json_rate']['n']}/{o['partial_json_rate']['of_valid']}"]
    for lv in ("L1", "L2", "L3"):
        u = o[f"unknown_rate_{lv}"]
        L.append(f"* Unknown at {lv}: {u['n_unknown']} ({u['e2e']} of all, {u['valid']} of valid); missing key: {u['n_missing_key']}")
    L.append("* Unknown is never counted as correct, and is not assumed to be a justified abstention (folder labels say nothing about visibility).")
    # 10 speed / cost
    lat, tok, cost = o["latency_ms"], o["token_usage"], o["cost_usd"]
    L += ["", "## 10. Inference speed and cost", "",
          f"* latency per sample (ms): mean {lat['mean']}, median {lat['median']}, p95 {lat['p95']} (n={lat['n']})",
          f"* tokens: input {tok['input_tokens']}, output {tok['output_tokens']}, reasoning {tok['reasoning_tokens']}",
          f"* cost (USD): {cost['sum']} ({cost['n_reported']}/{cost['of']} calls reported cost){'; ' + cost['note'] if cost['note'] else ''}"]
    # 11 limitations
    L += ["", "## 11. Known limitations of the dataset and the evaluation", "",
          f"* Ground truth = draft normalised answers v{manifest['ground_truth_version']['answers_json_version']} derived from folder names; "
          f"{c['flagged_labels']} samples carry labels flagged for review and are excluded from strict L3 scoring.",
          "* Folder names say nothing about whether a variant attribute is visible in the images; Unknown and missing attributes are scored as errors regardless.",
          "* 18 classes appear in both the major and the minor tray with byte-identical image files; per-tray records are kept and a de-duplicated sensitivity analysis is reported.",
          "* Family naming conventions differ (UFG-SIC: hemostats, Allis, Babcock, towel and sponge clamps are 'Clamps'); a merged Clamps/Forceps diagnostic is reported but not used as a primary metric.",
          f"* L2/L3 matching uses a frozen, deterministic alias dictionary ({al.version}); uncertain equivalences ({len(al.pending)} entries) are listed under pending_review and not applied, which can under-credit correct but differently named answers.",
          "* Metric predictions of inch-sized instruments are accepted within +-3% after exact conversion (pre-registered); exact-conversion agreement is reported separately.",
          "* Extra attributes stated by the model but absent from the GT are not penalised (they cannot be verified) - their rate is reported."]
    if metrics.get("is_mock"):
        L += ["* MOCK run: all of the above describes the pipeline, not a model."]
    rd = metrics.get("retrieval_diagnostics")
    if rd:
        fi, ti, ai = meta.get("fineg") or {}, meta.get("text_kb") or {}, meta.get("ad_vrag") or {}
        if ai:
            head = ["## 12. E4 AD-VRAG diagnostics (evaluation only)", "",
                    f"Mode `{ai.get('mode_label')}`; FineG KB `{(ai.get('fineg_kb') or {}).get('fineg_kb_id')}`, evidence package "
                    f"`{(ai.get('e4_kb') or {}).get('e4_kb_id')}` ({(ai.get('e4_kb') or {}).get('review_status')}), observe prompt "
                    f"{(ai.get('observe_prompt') or {}).get('path')}, method params {json.dumps(meta.get('method_params'))}."]
        elif ti:
            head = [f"## 12. Text RAG retrieval diagnostics (evaluation only)", "",
                    f"Text knowledge base `{ti.get('knowledge_version')}` ({json.dumps(ti.get('cards'))}; facts {json.dumps(ti.get('facts'))}), "
                    f"describe prompt {(ti.get('describe_prompt') or {}).get('path')}, method params {json.dumps(meta.get('method_params'))}."]
        else:
            head = ["## 12. FineG-RAG retrieval diagnostics (evaluation only)", "",
                    f"Knowledge database `{(fi.get('fineg_kb') or {}).get('fineg_kb_id')}` ({json.dumps((fi.get('fineg_kb') or {}).get('counts', {}).get('representative_images'))} "
                    f"representative images), retrieval `{(fi.get('retrieval') or {}).get('retrieval_id')}` (fusion {(fi.get('retrieval') or {}).get('fusion')}), "
                    f"method params {json.dumps(meta.get('method_params'))}."]
        L += [""] + head + ["", f"GT -> KB type: {rd['mapping']}.", "", "| diagnostic | value |", "|---|---|"]
        for k in ("samples_with_retrieval", "description_json_parsed", "empty_retrieval", "query_sources", "empty_retrieval_reasons",
                  "description_query_names_a_candidate", "type_hit_group1", "type_hit_any_shown_group",
                  "type_hit_top5_ranking", "kb_family_hit_group1", "kb_group_hit_group1", "copied_family_would_score_L1",
                  "L2_accuracy_given_group1_hit", "L2_accuracy_given_group1_miss", "prediction_follows_group1_type",
                  "group1_name_would_score_correct", "L3_numbers_found_in_reference", "own_first_candidate_L2_correct",
                  "retrieval_fixed_answer", "retrieval_broke_answer", "type_hit_group1_by_tray",
                  "evidence_funnel", "trigger_rate", "paths", "fallback_reasons", "observation_outcomes", "observed_value_matches_gt_type",
                  "L2_accuracy_given_pool_hit", "L2_accuracy_given_pool_miss", "L2_accuracy_given_candidate1_hit",
                  "L2_accuracy_given_candidate1_miss", "L2_accuracy_by_path", "prediction_follows_a_candidate",
                  "pool_name_would_score_correct", "L3_with_numbers", "calls_per_sample", "latency_ms"):
            if k in rd:
                L.append(f"| {k} | {json.dumps(rd[k])} |")
    (run_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _n(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _preds(run_dir: Path) -> list[dict]:
    from ..common import read_jsonl
    p = run_dir / "predictions.jsonl"
    return read_jsonl(p, tolerant=True) if p.exists() else []
