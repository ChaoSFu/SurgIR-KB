#!/usr/bin/env python3
"""Benchmark phase 1: data audit and history audit (evaluation side; nothing here feeds a training choice).

  python scripts/audit_benchmark_phase1.py [--skip-near-duplicates]

Data audit (reports/benchmark_phase1_data_audit.{md,json}, local): records and unique image pairs of dev_v2 / test_v2,
original classes, L1, GT L2 names and taxonomy types, per-class records and units, exact pair duplicates, images shared
across the splits (SHA-256), near-duplicate pairs across the splits (4096-bit dHash, Hamming <= 200, the benchmark audit
rule), label conflicts inside a duplicate unit, tray / entity information, test-only types, KB coverage and whether
grouped validation inside dev_v2 is possible.
History audit (reports/benchmark_phase1_history_audit.{md,json}, local): for B01-B11, what exists, what it covers
(sample ids actually present and successful, not directory names) and what is still needed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, utc_now, write_json  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def data_audit(proto: dict, tax: dict, near: bool) -> dict:
    gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path("benchmark/questions.jsonl"))}
    split = {k: read_json(resolve_path(proto["data"][k]["sample_list"]))["sample_ids"] for k in ("dev", "test")}
    rep = {"splits": {}}
    for k, ids in split.items():
        rows = [gt[s] for s in ids]
        units = {T.unit_of(r) for r in rows}
        types = Counter(tax["classes"][r["class_id"]]["type_id"] for r in rows)
        rep["splits"][k] = {"records": len(rows), "unique_pairs": len(units), "classes": len({r["class_id"] for r in rows}),
                            "L1": len({r["L1"] for r in rows}), "L2_gt_names": len({r["L2"] for r in rows}), "types": len(types),
                            "trays": dict(Counter(r["tray"] for r in rows)), "records_by_L1": dict(Counter(r["L1"] for r in rows)),
                            "duplicate_records": len(rows) - len(units)}
        for kk, want in proto["data"][k].items():
            if kk.startswith("expected_") and rep["splits"][k].get(kk[9:]) != want:
                rep.setdefault("count_mismatch", []).append(f"{k} {kk[9:]}: {rep['splits'][k].get(kk[9:])} != frozen {want}")
    per_class = defaultdict(lambda: {"dev_records": 0, "test_records": 0, "dev_units": set(), "test_units": set()})
    for k, ids in split.items():
        for s in ids:
            r = gt[s]
            c = per_class[r["class_id"]]
            c.update(L1=r["L1"], L2=r["L2"], type=tax["classes"][r["class_id"]]["type_id"])
            c[f"{k}_records"] += 1
            c[f"{k}_units"].add(T.unit_of(r))
    rep["per_class"] = {cid: {**{x: v for x, v in c.items() if not x.endswith("_units")}, "dev_units": len(c["dev_units"]),
                              "test_units": len(c["test_units"])} for cid, c in sorted(per_class.items())}
    by_type = defaultdict(lambda: Counter())
    for c in rep["per_class"].values():
        for x in ("dev_records", "test_records", "dev_units", "test_units"):
            by_type[c["type"]][x] += c[x]
    rep["per_type"] = {t: dict(v) for t, v in sorted(by_type.items())}
    # ---- duplicates and conflicts
    unit_labels = defaultdict(set)
    for s in split["dev"] + split["test"]:
        unit_labels[T.unit_of(gt[s])].add((gt[s]["class_id"], gt[s]["L2"]))
    rep["label_conflicts"] = {u: sorted(v) for u, v in unit_labels.items() if len(v) > 1}
    unit_split = defaultdict(set)
    for k, ids in split.items():
        for s in ids:
            unit_split[T.unit_of(gt[s])].add(k)
    rep["units_in_both_splits"] = sorted(u for u, v in unit_split.items() if len(v) > 1)
    img_split = defaultdict(set)
    for k, ids in split.items():
        for s in ids:
            for im in qs[s]["images"]:
                img_split[im["sha256"]].add(k)
    rep["images_in_both_splits"] = sum(1 for v in img_split.values() if len(v) > 1)
    if near:
        from PIL import Image

        from surgir_bench.dataset.audit import dhash
        root = resolve_path(proto["data"]["dataset_root"])
        h = {}
        for s in split["dev"] + split["test"]:
            h[s] = []
            for im in sorted(qs[s]["images"], key=lambda x: x["view"]):
                with Image.open(root / im["path"]) as x:
                    h[s].append(dhash(x))
        dev_units = {T.unit_of(gt[s]): s for s in split["dev"]}
        test_units = {T.unit_of(gt[s]): s for s in split["test"]}
        thr = int(proto["data"]["near_duplicate_hamming"])
        pairs = []
        for du, ds in dev_units.items():
            for tu, ts in test_units.items():
                d = max(hamming(a, b) for a, b in zip(h[ds], h[ts]))
                if d <= thr:
                    pairs.append({"dev": ds, "test": ts, "max_view_hamming": d, "same_class": gt[ds]["class_id"] == gt[ts]["class_id"]})
        rep["near_duplicate_pairs_across_splits"] = {"threshold_bits": thr, "of_bits": 4096, "n": len(pairs),
                                                     "same_class": sum(p["same_class"] for p in pairs), "pairs": pairs}
    # ---- entity / acquisition information, types, KB coverage, grouped validation
    rep["entity_isolation"] = {"entity_id_available": False, "acquisition_group_available": False, "tray_available": True,
                               "classes_in_both_splits": sum(1 for c in rep["per_class"].values() if c["dev_records"] and c["test_records"]),
                               "note": "UFG-SIC gives tray and class folder, no physical-instrument or acquisition-session id; every class "
                                       "has image pairs in both splits, so the split isolates image pairs, not physical instruments"}
    dev_t = {c["type"] for c in rep["per_class"].values() if c["dev_records"]}
    test_t = {c["type"] for c in rep["per_class"].values() if c["test_records"]}
    rep["test_only_types"] = sorted(test_t - dev_t)
    rep["dev_only_types"] = sorted(dev_t - test_t)
    man = read_json(resolve_path(proto["data"]["split_manifest"]))
    refs = {c["kb_type"]: c.get("n_refs") for c in man["classes"] if c.get("kb_type")}
    kb_ids = {t["type_id"] for t in tax["types"]}
    rep["kb_coverage"] = {"split_types": len(dev_t | test_t), "in_candidate_kb": len((dev_t | test_t) & kb_ids),
                          "with_fineg_references": sum(1 for t in dev_t | test_t if refs.get(t)), "vocabulary_types": len(kb_ids)}
    units_per_class = [c["dev_units"] for c in rep["per_class"].values()]
    units_per_type = [v["dev_units"] for v in rep["per_type"].values()]
    rep["grouped_validation"] = {"dev_units_per_class": dict(Counter(units_per_class)), "dev_units_per_type":
                                 {"min": min(units_per_type), "median": statistics.median(units_per_type), "max": max(units_per_type)},
                                 "feasible_2fold": min(units_per_class) >= 2,
                                 "note": "2-fold grouped validation: every class keeps one unit for training and holds out one; "
                                         "units are image pairs (duplicates together), not physical instruments"}
    return rep


def latest(pattern: str) -> Path | None:
    runs = sorted(p.parent for p in resolve_path(".").glob(pattern) if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def coverage(run: Path | None, ids: list[str]) -> dict:
    if run is None or not (run / "predictions.jsonl").exists():
        return {"run": None, "covered": 0, "success": 0}
    rows = {r["sample_id"]: r for r in read_jsonl(run / "predictions.jsonl")}
    return {"run": rel_to_bench(run), "covered": sum(s in rows for s in ids), "success": sum(rows.get(s, {}).get("status") == "success" for s in ids)}


def history_audit(proto: dict) -> dict:
    test = read_json(resolve_path(proto["data"]["test"]["sample_list"]))["sample_ids"]
    out = {}
    for mid, m in proto["methods"].items():
        e = {"name": m["name"], "kind": m["kind"], "training": m.get("training"), "external_kb": m.get("external_kb")}
        if m["kind"] == "direct_retrieval":
            e.update(direct_retrieval_source(mid, test))
        elif m["kind"] in ("supervised", "zero_shot_classifier"):
            run = latest(f"results/BP1/{m['experiment_id']}/final/*/metadata.json") if m["kind"] == "supervised" else \
                latest(f"results/BP1/{m['experiment_id']}/*/metadata.json")
            e.update(status="needs training" if m["kind"] == "supervised" else "needs inference", existing=coverage(run, test) if run else None)
            e["weights"] = weights_status(m)
        else:
            for arm, path in (m.get("runs") or {}).items():
                run = resolve_path(path) if "*" not in path else latest(path + "/experiment_metadata.json")
                c = coverage(run, test)
                meta = read_json(run / "experiment_metadata.json") if run else {}
                c.update(prompt_sha256=(meta.get("prompt") or {}).get("sha256", "")[:8] or None, method=meta.get("method"),
                         model=(meta.get("model") or {}).get("name"), generation=meta.get("generation"),
                         extra_body=(meta.get("model") or {}).get("extra_body"), parser_version=meta.get("parser_version"))
                c["status"] = "reuse (rescore only)" if c["success"] == len(test) else ("missing: run by the user" if not c["covered"] else "partial")
                e.setdefault("arms", {})[arm] = c
            e["status"] = "; ".join(f"{a}: {c['status']}" for a, c in e["arms"].items())
        out[mid] = e
    b08 = proto["methods"].get("B08", {})
    if b08:
        ref = latest(b08["cost_reference"] + "/experiment_metadata.json")
        rows = read_jsonl(ref / "predictions.jsonl") if ref else []
        calls = [r for r in rows if not (r.get("inference_cache") or {}).get("hit")]
        gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
        n_calls = len({T.unit_of(gt[s]) for s in test})
        per = sum(r.get("cost_usd") or 0 for r in calls) / max(1, len(calls))
        out["B08"]["api_estimate"] = {"records": len(test), "calls_after_duplicate_cache": n_calls,
                                      "tokens_per_call_in_out": [round(sum(r.get("input_tokens") or 0 for r in calls) / max(1, len(calls))),
                                                                 round(sum(r.get("output_tokens") or 0 for r in calls) / max(1, len(calls)))],
                                      "cost_usd_at_historical_recorded_price": round(per * n_calls, 2), "reference_run": rel_to_bench(ref) if ref else None,
                                      "price_note": "the price is not confirmed; the recorded phase-5 price is historical, not the current official price"}
    return out


def direct_retrieval_source(mid: str, test: list[str]) -> dict:
    """B12: the cached DINOv2 query vectors (R2 is recomputed from them); B13-B15: the frozen confirmation rankings."""
    import numpy as np
    from surgir_bench.common import sha256_file
    if mid == "B12":
        z = np.load(resolve_path("retrieval/fineg_kb_v1__mean/query_vectors.npz"))
        have = set(str(x) for x in z["sample_ids"])
        n = sum(s in have for s in test)
        return {"status": f"fill: R2 test rankings recomputed from cached query vectors ({n}/{len(test)} test samples cached)",
                "source": "retrieval/fineg_kb_v1__mean/query_vectors.npz", "covered": n}
    arm = {"B13": "R12b", "B14": "R13", "B15": "B0"}[mid]
    cm = read_json(resolve_path("retrieval/confirm_test_v2/manifest.json"))
    src = resolve_path(f"retrieval/confirm_test_v2/rankings/{arm}.jsonl")
    ok = src.exists() and sha256_file(src) == cm["outputs"][f"rankings/{arm}.jsonl"]
    n = sum(1 for r in read_jsonl(src) if r["sample_id"] in set(test)) if src.exists() else 0
    return {"status": "reuse: frozen confirmation rankings" if ok and n == len(test) else "missing or modified", "source": rel_to_bench(src),
            "sha256_matches_manifest": ok, "covered": n}


def weights_status(m: dict) -> dict:
    import torch
    w = m.get("weights") or {}
    if w.get("torchvision_file"):
        p = Path(torch.hub.get_dir()) / "checkpoints" / w["torchvision_file"]
        return {"file": w["torchvision_file"], "on_this_machine": p.exists(), "note": "downloaded by torchvision on first use (check_hash) if absent"}
    if w.get("hf_model_id"):
        from huggingface_hub import scan_cache_dir
        try:
            repos = {r.repo_id: sorted(rv.commit_hash for rv in r.revisions) for r in scan_cache_dir().repos}
        except Exception:  # noqa: BLE001
            repos = {}
        return {"model_id": w["hf_model_id"], "revision": w.get("revision"), "on_this_machine": w["hf_model_id"] in repos,
                "cached_revisions": repos.get(w["hf_model_id"], [])}
    return {}


def report(d: dict, h: dict) -> str:
    L = ["# Benchmark phase 1: data and history audit (local; evaluation side)", "", f"* created {utc_now()}", ""]
    L += ["## Splits", "", "| split | records | unique pairs | duplicate records | classes | L1 | GT L2 names | types | trays |", "|---|---|---|---|---|---|---|---|---|"]
    for k, s in d["splits"].items():
        L.append(f"| {k} | {s['records']} | {s['unique_pairs']} | {s['duplicate_records']} | {s['classes']} | {s['L1']} | {s['L2_gt_names']} | {s['types']} | {s['trays']} |")
    L += ["", f"* count check against the frozen protocol: {d.get('count_mismatch') or 'all counts match'}",
          f"* unique units in both splits: {len(d['units_in_both_splits'])}; images (SHA-256) in both splits: {d['images_in_both_splits']}",
          f"* label conflicts inside a duplicate unit: {len(d['label_conflicts'])}"]
    if "near_duplicate_pairs_across_splits" in d:
        n = d["near_duplicate_pairs_across_splits"]
        L.append(f"* near-duplicate pairs across splits (both views dHash Hamming <= {n['threshold_bits']}/4096): {n['n']} ({n['same_class']} same class)")
    L += [f"* entity isolation: {d['entity_isolation']['note']}", f"* test-only types: {d['test_only_types'] or 'none'}; dev-only types: {d['dev_only_types'] or 'none'}",
          f"* KB coverage: {d['kb_coverage']}", f"* grouped validation: {d['grouped_validation']}", "",
          "## Per class", "", "| class | L1 | GT L2 | type | dev records / units | test records / units |", "|---|---|---|---|---|---|"]
    for cid, c in d["per_class"].items():
        L.append(f"| {cid} | {c['L1']} | {c['L2']} | {c['type']} | {c['dev_records']} / {c['dev_units']} | {c['test_records']} / {c['test_units']} |")
    L += ["", "## History (B01-B11)", "", "| id | method | status | details |", "|---|---|---|---|"]
    for mid, e in h.items():
        det = e.get("weights") or ({"source": e["source"], "covered": e["covered"]} if "source" in e else
                                   {a: {k: c[k] for k in ("run", "covered", "success", "prompt_sha256", "generation", "extra_body")} for a, c in (e.get("arms") or {}).items()})
        L.append(f"| {mid} | {e['name']} | {e['status']} | `{json.dumps(det, ensure_ascii=False)}` |")
    if "api_estimate" in h.get("B08", {}):
        L += ["", f"* B08 controlled, API estimate: {h['B08']['api_estimate']}"]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--skip-near-duplicates", action="store_true")
    ap.add_argument("--amendments", nargs="*", default=["configs/benchmark_phase1/amendment_1_retrieval.yaml"])
    ap.add_argument("--out", default="reports/benchmark_phase1_audit")
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    for am in a.amendments:
        proto["methods"].update(load_yaml(resolve_path(am)).get("methods") or {})
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    d = data_audit(proto, tax, not a.skip_near_duplicates)
    h = history_audit(proto)
    out = resolve_path(a.out)
    write_json(out.with_name(out.name + "_data.json"), d)
    write_json(out.with_name(out.name + "_history.json"), h)
    text = report(d, h)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
