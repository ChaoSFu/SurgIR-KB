#!/usr/bin/env python3
"""Benchmark phase 1: supervised dual-view baselines B01-B04 (training on dev_v2 only; GPU server).

  python scripts/train_supervised.py --method B02 --stage smoke  [--run-config <server yaml>] [--device cuda]
  python scripts/train_supervised.py --method B02 --stage select [--run-config <server yaml>]
  python scripts/train_supervised.py --method B02 --stage final  [--run-config <server yaml>]

* The training side reads only the dev-only ground truth (benchmark/dev_v2_ground_truth.jsonl, sha256 frozen in
  configs/benchmark_phase1/protocol.yaml) and the frozen taxonomy; it never opens the full ground truth. Test images are
  read only in the final stage, after training, to write predictions (type ids); scoring happens on the evaluation side.
* Training data: the 94 unique dev image pairs (one record per duplicate unit), labels = the taxonomy type of the class;
  the classification head has exactly the dev-seen types.
* smoke: one seed, one fold, a few epochs: loss, gradients, frozen parts, memory, input / output; no test data.
* select: 2-fold grouped validation inside dev_v2 (fold k holds out the k-th unit of every class) for every epoch
  candidate and seed; the epoch count with the best mean held-out accuracy is chosen (ties: fewer epochs).
* final: all 94 pairs, the chosen epoch count, each seed; checkpoint, curve, dev and test predictions with timing.
Outputs: results/BP1/<experiment>/<stage>/<run>/ (metadata.json, curves, predictions.jsonl, checkpoint).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import supervised as S  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, package_versions, read_json, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 utc_now, write_json, write_jsonl)
from surgir_bench.evaluation.dev_gt import load_dev_gt  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"


def load_inputs(proto: dict, dataset_root: str | None, run_config: str | None) -> dict:
    d = proto["data"]
    for k in ("dev", "test"):
        if sha256_file(resolve_path(d[k]["sample_list"])) != d[k]["sha256"]:
            raise SystemExit(f"{d[k]['sample_list']} differs from the frozen split")
    dev_sl, test_sl = read_json(resolve_path(d["dev"]["sample_list"])), read_json(resolve_path(d["test"]["sample_list"]))
    if not str(dev_sl["name"]).startswith("dev") or not str(test_sl["name"]).startswith("test"):
        raise SystemExit("the training split must be dev_v2 and the inference split test_v2")
    if sha256_file(resolve_path(d["dev_ground_truth"]["path"])) != d["dev_ground_truth"]["sha256"]:
        raise SystemExit("the dev-only ground truth differs from the frozen one")
    dev_gt, _ = load_dev_gt(resolve_path(d["dev_ground_truth"]["path"]), dev_sl["sample_ids"])
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    root, bench = d["dataset_root"], "benchmark"
    if run_config:
        from surgir_bench.runner import load_config
        cfg = load_config(resolve_path(run_config), {})
        root, bench = cfg["dataset"]["root"], cfg["dataset"].get("benchmark_root", bench)
    if dataset_root:
        root = dataset_root
    from surgir_bench.dataset.questions import load_questions
    qs, _ = load_questions(resolve_path(bench))
    paths = {q["sample_id"]: {im["view"]: im["path"] for im in q["images"]} for q in qs}
    classes = tax["dev_seen_types"]
    dev_types = sorted({tax["classes"][r["class_id"]]["type_id"] for r in dev_gt.values()})
    if dev_types != classes:
        raise SystemExit("the dev ground truth types differ from the taxonomy's dev-seen types")
    units = {}
    for r in sorted(dev_gt.values(), key=lambda r: r["sample_id"]):
        units.setdefault(T.unit_of(r), r)
    train = [{"sample_id": r["sample_id"], "unit": u, "class_id": r["class_id"], "label": classes.index(tax["classes"][r["class_id"]]["type_id"]),
              "top": paths[r["sample_id"]]["topCam"], "side": paths[r["sample_id"]]["sideView"]} for u, r in units.items()]
    if len(train) != d["dev"]["expected_unique_pairs"]:
        raise SystemExit(f"{len(train)} unique dev pairs, frozen {d['dev']['expected_unique_pairs']}")
    test = [{"sample_id": s, "top": paths[s]["topCam"], "side": paths[s]["sideView"], "label": None} for s in test_sl["sample_ids"]]
    dev_all = [{"sample_id": s, "top": paths[s]["topCam"], "side": paths[s]["sideView"], "label": None} for s in dev_sl["sample_ids"]]
    return {"tax": tax, "classes": classes, "train": train, "dev_rows": list(dev_gt.values()), "test": test, "dev_all": dev_all,
            "dataset_root": Path(root) if Path(root).is_absolute() else resolve_path(root)}


def new_model(m: dict, n_classes: int, size: int, pretrained: bool):
    bb, dim, info = S.make_backbone(m["backbone"], pretrained, size)
    return S.DualViewClassifier(bb, dim, n_classes), info


def run_dir(out_root: str, exp: str, stage: str, tag: str) -> Path:
    d = resolve_path(out_root) / exp / stage / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def base_meta(a, proto: dict, m: dict, inp: dict, cfg: dict, device: str) -> dict:
    import torch
    return {"status": "running", "started_at": utc_now(), "method": a.method, "name": m["name"], "experiment_id": m["experiment_id"],
            "backbone": m["backbone"], "mode": m["mode"], "stage": a.stage, "protocol": {"path": PROTOCOL, "sha256": sha256_file(resolve_path(a.protocol)),
            "version": proto["version"], "is_protocol_run": not a.test_mode}, "taxonomy_sha256": inp["tax"]["sha256"],
            "dev_ground_truth_sha256": proto["data"]["dev_ground_truth"]["sha256"], "classes": inp["classes"],
            "n_train_pairs": len(inp["train"]), "config": cfg, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "packages": package_versions(["torch", "torchvision", "numpy", "pillow"]), "git": git_info()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["B01", "B02", "B03", "B04"])
    ap.add_argument("--stage", required=True, choices=["smoke", "select", "final"])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--run-config", help="experiment YAML whose dataset.root / benchmark_root are used (the server config)")
    ap.add_argument("--dataset-root")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-root", default="results/BP1")
    ap.add_argument("--selection", help="selection.json to use in the final stage (default: the latest completed one)")
    ap.add_argument("--smoke-epochs", type=int, default=2)
    ap.add_argument("--test-mode", action="store_true", help="unit tests only: random weights, small images, CPU allowed; not a protocol run")
    ap.add_argument("--image-size", type=int, help="test mode only")
    a = ap.parse_args()
    import torch
    proto = load_yaml(resolve_path(a.protocol))
    m = proto["methods"][a.method]
    cfg = {**proto["supervised"], "lr": proto["supervised"]["lr"][m["backbone"]]}
    if a.test_mode:
        cfg.update(image_size=a.image_size or 64, workers=0, precision="fp32", epoch_candidates=[1, 2], seeds=[42, 123], warmup_epochs=1)
    elif a.image_size or not (a.device.startswith("cuda") and torch.cuda.is_available()):
        raise SystemExit("protocol runs need CUDA and the frozen image size (use --test-mode only in unit tests)")
    inp = load_inputs(proto, a.dataset_root, a.run_config)
    size, pretrained, exp = int(cfg["image_size"]), not a.test_mode, m["experiment_id"]
    print(f"{a.method} {m['name']}: {len(inp['train'])} unique dev pairs, {len(inp['classes'])} classes, stage {a.stage}", flush=True)
    train_pairs = S.load_pairs(inp["train"], inp["dataset_root"], size)
    folds = S.grouped_folds(inp["dev_rows"], T.unit_of, int(cfg["selection"]["folds"]))

    if a.stage in ("smoke", "select"):
        seeds = [cfg["seeds"][0]] if a.stage == "smoke" else list(cfg["seeds"])
        cands = [a.smoke_epochs] if a.stage == "smoke" else list(cfg["epoch_candidates"])
        fold_ids = [0] if a.stage == "smoke" else list(range(len(folds)))
        d = run_dir(a.out_root, exp, a.stage, "all")
        meta = {**base_meta(a, proto, m, inp, cfg, a.device), "seeds": seeds, "epoch_candidates": cands,
                "folds": [{"held_out_units": len(f)} for f in folds]}
        write_json(d / "metadata.json", meta)
        runs = []
        for seed in seeds:
            for k in fold_ids:
                tr = [p for p in train_pairs if p["unit"] not in folds[k]]
                va = [p for p in train_pairs if p["unit"] in folds[k]]
                for ep in cands:
                    model, info = new_model(m, len(inp["classes"]), size, pretrained)
                    before = {n: p.detach().clone() for n, p in model.backbone.named_parameters()} if a.stage == "smoke" else None
                    r = S.fit(model, m["mode"], tr, cfg, ep, seed, a.device, val_pairs=va)
                    row = {"seed": seed, "fold": k, "epochs": ep, "n_train": len(tr), "n_val": len(va), "final_val_acc": r["curve"][-1]["val_acc"],
                           "curve": r["curve"], "train_seconds": r["train_seconds"], "peak_gpu_memory_mb": r.get("peak_gpu_memory_mb"),
                           "trainable_params": r["trainable_params"], "total_params": r["total_params"]}
                    if before is not None:
                        changed = sum(not torch.equal(before[n], p.detach().to(before[n].device)) for n, p in model.backbone.named_parameters())
                        bn = [b for b in model.backbone.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]
                        pv = S.predict(model, va[:2], cfg, a.device, m["mode"])
                        row["smoke_checks"] = {"loss_finite": all(c["train_loss"] == c["train_loss"] for c in r["curve"]),
                                               "backbone_tensors_changed": changed, "backbone_tensors": len(before),
                                               "frozen_backbone_ok": (changed == 0) if m["mode"] == "linear_probe" else (changed > 0),
                                               "batchnorm_layers": len(bn),
                                               "prediction_ok": all(0 <= x["pred"] < len(inp["classes"]) for x in pv)}
                    runs.append(row)
                    print(json.dumps({x: row[x] for x in ("seed", "fold", "epochs", "final_val_acc", "train_seconds", "peak_gpu_memory_mb")}), flush=True)
        meta["backbone_info"] = info
        if a.stage == "select":
            score = {ep: sum(r["final_val_acc"] for r in runs if r["epochs"] == ep) / sum(1 for r in runs if r["epochs"] == ep) for ep in cands}
            best = max(score.values())
            chosen = min(ep for ep, v in score.items() if v == best)
            meta.update(mean_val_acc_by_epochs={str(k): round(v, 6) for k, v in score.items()}, chosen_epochs=chosen)
        meta.update(status="completed", ended_at=utc_now(), runs=runs)
        write_json(d / ("selection.json" if a.stage == "select" else "smoke.json"), meta)
        write_json(d / "metadata.json", meta)
        print(f"wrote {rel_to_bench(d)}" + (f"; chosen epochs {meta['chosen_epochs']} ({meta['mean_val_acc_by_epochs']})" if a.stage == "select" else ""))
        return 0

    # ---- final
    sel_path = resolve_path(a.selection) if a.selection else None
    if sel_path is None:
        cand = sorted(p for p in (resolve_path(a.out_root) / exp / "select").glob("*/selection.json") if read_json(p).get("status") == "completed")
        if not cand:
            raise SystemExit(f"no completed selection for {exp}: run --stage select first")
        sel_path = cand[-1]
    sel = read_json(sel_path)
    if not a.test_mode and (not sel["protocol"]["is_protocol_run"] or sel["protocol"]["sha256"] != sha256_file(resolve_path(a.protocol))):
        raise SystemExit("the selection was made under another protocol or in test mode")
    epochs = int(sel["chosen_epochs"])
    test_pairs = S.load_pairs(inp["test"], inp["dataset_root"], size)
    dev_pairs = S.load_pairs(inp["dev_all"], inp["dataset_root"], size)
    for seed in cfg["seeds"]:
        d = run_dir(a.out_root, exp, "final", f"seed{seed}")
        meta = {**base_meta(a, proto, m, inp, cfg, a.device), "seed": seed, "epochs": epochs, "selection": rel_to_bench(sel_path)}
        write_json(d / "metadata.json", meta)
        model, info = new_model(m, len(inp["classes"]), size, pretrained)
        r = S.fit(model, m["mode"], train_pairs, cfg, epochs, seed, a.device)
        state = model.head.state_dict() if m["mode"] == "linear_probe" else model.state_dict()
        torch.save({"state_dict": state, "part": "head" if m["mode"] == "linear_probe" else "full", "classes": inp["classes"],
                    "backbone": info}, d / "checkpoint.pt")
        t0 = time.time()
        pt = S.predict(model, test_pairs, cfg, a.device, m["mode"], timing=True)
        t_test = time.time() - t0
        pd = S.predict(model, dev_pairs, cfg, a.device, m["mode"])
        conv = lambda rows, split: [{"sample_id": p["sample_id"], "split": split, "pred_type": inp["classes"][p["pred"]],   # noqa: E731
                                     "topk": [[inp["classes"][i], v] for i, v in p["topk"]], **({"latency_ms": p["latency_ms"]} if "latency_ms" in p else {})}
                                    for p in rows]
        write_jsonl(d / "predictions.jsonl", conv(pt, "test") + conv(pd, "dev"))
        write_json(d / "curve.json", r["curve"])
        lat = [p["latency_ms"] for p in pt]
        meta.update(status="completed", ended_at=utc_now(), backbone_info=info, train_seconds=r["train_seconds"],
                    peak_gpu_memory_mb=r.get("peak_gpu_memory_mb"), total_params=r["total_params"], trainable_params=r["trainable_params"],
                    inference={"test_pairs": len(pt), "seconds": round(t_test, 2), "latency_ms_per_pair_mean": round(sum(lat) / len(lat), 3),
                               "batch_size": 1, "precision": cfg.get("precision")},
                    checkpoint={"file": "checkpoint.pt", "sha256": sha256_file(d / "checkpoint.pt")})
        write_json(d / "metadata.json", meta)
        print(f"seed {seed}: {epochs} epochs, train acc {r['curve'][-1]['train_acc']}, {rel_to_bench(d)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
