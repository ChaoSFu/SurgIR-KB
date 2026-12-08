#!/usr/bin/env python3
"""Benchmark phase 1: discriminative VLM zero-shot baselines B05 (CLIP) and B06 (SigLIP2).

  python scripts/run_discriminative_baseline.py --method B06 --split smoke [--run-config <server yaml>]
  python scripts/run_discriminative_baseline.py --method B06 --split test  [--run-config <server yaml>]

No training and no prompt search: the 94 canonical type names of the frozen taxonomy in one fixed template, both views
encoded, the two views' cosine similarities averaged, arg max (bp1/zeroshot.py). The prediction restricted to the
dev_v2-seen types is written next to it (common class space, sensitivity). No ground truth is read here.
smoke = the first 3 dev pairs (interface only). B06 loads the pinned SigLIP2 revision from the local cache only (as
R14); B05 may download the CLIP weights on first use unless --local-files-only.
Outputs: results/BP1/<experiment>/<split>/<run>/ (metadata.json, predictions.jsonl).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import zeroshot as Z  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, package_versions, read_json, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 utc_now, write_json, write_jsonl)

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["B05", "B06"])
    ap.add_argument("--split", required=True, choices=["smoke", "test"])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--run-config", help="experiment YAML whose dataset.root / benchmark_root are used (the server config)")
    ap.add_argument("--dataset-root")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-path", help="a local snapshot instead of the Hub id (its weights are hashed)")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out-root", default="results/BP1")
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    m = proto["methods"][a.method]
    d = proto["data"]
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    key = "dev" if a.split == "smoke" else "test"
    if sha256_file(resolve_path(d[key]["sample_list"])) != d[key]["sha256"]:
        raise SystemExit(f"{d[key]['sample_list']} differs from the frozen split")
    ids = read_json(resolve_path(d[key]["sample_list"]))["sample_ids"]
    ids = ids[:3] if a.split == "smoke" else ids
    root, bench = d["dataset_root"], "benchmark"
    if a.run_config:
        from surgir_bench.runner import load_config
        cfg = load_config(resolve_path(a.run_config), {})
        root, bench = cfg["dataset"]["root"], cfg["dataset"].get("benchmark_root", bench)
    root = Path(a.dataset_root or root)
    root = root if root.is_absolute() else resolve_path(str(root))
    from surgir_bench.dataset.questions import load_questions
    qs = {q["sample_id"]: q for q in load_questions(resolve_path(bench))[0]}
    w = m["weights"]
    enc_cfg = {"model_id": w["hf_model_id"], "model_revision": w.get("revision"), "device": a.device,
               "local_files_only": True if a.method == "B06" else a.local_files_only}
    if a.model_path:
        enc_cfg["model_path"] = a.model_path
    enc = Z.make_encoder(m["encoder"], enc_cfg)
    out = resolve_path(a.out_root) / m["experiment_id"] / a.split / f"{time.strftime('%Y%m%d-%H%M%S')}_{m['encoder']}"
    out.mkdir(parents=True, exist_ok=False)
    meta = {"status": "running", "started_at": utc_now(), "method": a.method, "name": m["name"], "experiment_id": m["experiment_id"],
            "split": a.split, "n_samples": len(ids), "protocol": {"path": PROTOCOL, "sha256": sha256_file(resolve_path(a.protocol)),
            "version": proto["version"], "is_protocol_run": True}, "taxonomy_sha256": tax["sha256"],
            "template": Z.TEMPLATE, "vocabulary": {"types": len(tax["types"]), "names_only": True, "seen_types": len(tax["dev_seen_types"])},
            "packages": package_versions(["torch", "transformers", "numpy", "pillow"]), "git": git_info()}
    write_json(out / "metadata.json", meta)
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    t_load = time.time()
    enc.load()
    t_load = time.time() - t_load
    pairs = [{"sample_id": s, "images": Z.load_view_images(qs[s], root)} for s in ids]
    preds, timing = Z.classify(enc, pairs, tax["types"], tax["dev_seen_types"])
    if a.split == "smoke":
        ok = {"vocabulary_94": len(tax["types"]) == 94, "predictions_in_vocabulary": all(p["pred_type"] in tax["type_l1"] for p in preds),
              "seen_prediction_in_seen": all(p["pred_type_seen"] in set(tax["dev_seen_types"]) for p in preds),
              "texts_truncated": getattr(enc, "truncated", 0)}
        meta["smoke_checks"] = ok
        print(ok)
    write_jsonl(out / "predictions.jsonl", [{**p, "split": key} for p in preds])
    meta.update(status="completed", ended_at=utc_now(), encoder={**enc.identity(), "n_params": sum(x.numel() for x in enc.model.parameters())}, timing={**timing, "model_load_seconds": round(t_load, 2),
                "total_seconds": round(time.time() - t0, 2)}, device=getattr(enc, "dev", None),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None)
    if a.model_path:
        from surgir_bench.retrieval.encoders import weights_sha256
        meta["encoder"]["weights_sha256"] = weights_sha256(a.model_path)
    write_json(out / "metadata.json", meta)
    print(f"{a.method}: {len(preds)} pairs -> {rel_to_bench(out)} ({timing['latency_ms_per_pair']} ms / pair)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
