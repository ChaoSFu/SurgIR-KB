#!/usr/bin/env python3
"""HOSPI phase 3, B01-B04: supervised baselines retrained on UFG-SIC TopCam only (dev_v2), evaluated on UFG-SIC
test_v2 TopCam and on HOSPI G1 (GPU server). No HOSPI image is ever used for training, selection or adaptation.

  python scripts/train_ufg_single_view_supervised.py --method B02 --stage smoke  --run-config <UFG server yaml>
  python scripts/train_ufg_single_view_supervised.py --method B02 --stage select --run-config <UFG server yaml>
  python scripts/train_ufg_single_view_supervised.py --method B02 --stage final  --run-config <UFG server yaml>
  python scripts/train_ufg_single_view_supervised.py --method B02 --stage legacy --run-config <UFG server yaml>   # optional control

* Settings: configs/benchmark_phase1/protocol.yaml `supervised` unchanged (image size, learning rates, weight decay,
  batch, warmup, epoch candidates, seeds, augmentation, 2-fold grouped selection inside dev_v2, ties -> fewer epochs).
  The only change is the input: the TopCam image of each of the 94 unique dev pairs (hospi/single_view_supervised.py).
* final: per seed, train on the 94 TopCam images with the selected epoch count, then predict (eval mode, no TTA, no
  BatchNorm adaptation) UFG-SIC test_v2 TopCam (516 records) and HOSPI G1 (label-free alias images).
* legacy (optional transfer control, never a primary result): the frozen BP1 dual-view checkpoints applied to one image
  through DualViewClassifier.forward_single.
Outputs: results/HOSPI3_supervised/<HOSPI3_B0x>/<stage>/<run>/ (metadata.json, predictions.jsonl, checkpoint for final).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench import protocol as P  # noqa: E402
from surgir_bench.bp1 import supervised as S  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, package_versions, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, utc_now, write_json, write_jsonl)
from surgir_bench.hospi import single_view_supervised as SV  # noqa: E402

BP1 = "configs/benchmark_phase1/protocol.yaml"
PHASE3 = "configs/hospi_external/benchmark_phase3/phase3.yaml"


def bp1_train_script():
    spec = importlib.util.spec_from_file_location("train_supervised", Path(__file__).resolve().parent / "train_supervised.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hospi_items(cfg3: dict) -> tuple[list[dict], Path, dict]:
    root = resolve_path(cfg3["inputs"]["root"])
    sl = read_json(resolve_path(cfg3["targets"]["hospi"]["sample_list"]))
    qs = {q["sample_id"]: q for q in read_jsonl(root / "benchmark_g1" / "questions.jsonl")}
    items = [{"sample_id": s, "image": qs[s]["images"][0]["path"], "label": None} for s in sl["sample_ids"]]
    return items, resolve_path(cfg3["inputs"]["alias_dir"]), {"n": len(items), "sha256": sha256_file(resolve_path(cfg3["targets"]["hospi"]["sample_list"]))}


def to_rows(preds: list[dict], classes: list[str], target: str) -> list[dict]:
    return [{"sample_id": p["sample_id"], "target": target, "pred_type": classes[p["pred"]],
             "topk": [[classes[i], v] for i, v in p["topk"]], **({"latency_ms": p["latency_ms"]} if "latency_ms" in p else {})} for p in preds]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["B01", "B02", "B03", "B04"])
    ap.add_argument("--stage", required=True, choices=["smoke", "select", "final", "legacy"])
    ap.add_argument("--run-config", help="UFG-SIC server config (dataset.root / benchmark_root)")
    ap.add_argument("--dataset-root")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-root")
    ap.add_argument("--selection")
    ap.add_argument("--bp1-root", default="results/BP1", help="legacy stage: the frozen BP1 dual-view final runs")
    ap.add_argument("--smoke-epochs", type=int, default=2)
    ap.add_argument("--config", default=PHASE3)
    ap.add_argument("--test-mode", action="store_true", help="unit tests only: random weights, small images, CPU; not a protocol run")
    ap.add_argument("--image-size", type=int)
    ap.add_argument("--skip-hospi", action="store_true", help="test mode only")
    a = ap.parse_args()
    import torch
    mod = bp1_train_script()
    proto = load_yaml(resolve_path(BP1))
    cfg3 = load_yaml(resolve_path(a.config))
    m = proto["methods"][a.method]
    run = cfg3["methods"][a.method]["run"]
    cfg = {**proto["supervised"], "lr": proto["supervised"]["lr"][m["backbone"]]}
    if a.test_mode:
        cfg.update(image_size=a.image_size or 64, workers=0, precision="fp32", epoch_candidates=[1, 2], seeds=[42, 123], warmup_epochs=1)
        p3 = None
    else:
        if a.image_size or a.skip_hospi or not (a.device.startswith("cuda") and torch.cuda.is_available()):
            raise SystemExit("protocol runs need CUDA, the frozen image size and both targets (use --test-mode only in unit tests)")
        p3 = P.verify(cfg3["protocol"])                     # committed, approved phase-3 protocol
    inp = mod.load_inputs(proto, a.dataset_root, a.run_config)
    size, pretrained = int(cfg["image_size"]), not a.test_mode
    out_root = resolve_path(a.out_root or cfg3["supervised"]["out_root"])
    classes = inp["classes"]
    train_items = [{"sample_id": r["sample_id"], "unit": r["unit"], "class_id": r["class_id"], "label": r["label"], "image": r["top"]} for r in inp["train"]]
    print(f"{a.method} TopCam-only {m['name']}: {len(train_items)} dev TopCam images, {len(classes)} classes, stage {a.stage}", flush=True)

    def run_dir(stage: str, tag: str) -> Path:
        d = out_root / run / stage / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}"
        d.mkdir(parents=True, exist_ok=False)
        return d

    def base_meta() -> dict:
        return {"status": "running", "started_at": utc_now(), "method": a.method, "name": m["name"] + " (TopCam-only source training)",
                "run": run, "backbone": m["backbone"], "mode": m["mode"], "stage": a.stage, "view": "topCam", "input": "single image",
                "bp1_protocol": {"path": BP1, "sha256": sha256_file(resolve_path(BP1))}, "phase3_protocol": p3, "is_protocol_run": not a.test_mode,
                "taxonomy_sha256": inp["tax"]["sha256"], "dev_ground_truth_sha256": proto["data"]["dev_ground_truth"]["sha256"],
                "classes": classes, "n_train_images": len(train_items), "config": cfg, "device": a.device,
                "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") and torch.cuda.is_available() else None,
                "hospi_used_for_training_or_selection": False, "packages": package_versions(["torch", "torchvision", "numpy", "pillow"]),
                "git": {k: v for k, v in git_info().items() if k != "dirty_files"}}

    def predict_targets(model, d: Path, meta: dict, legacy: bool = False) -> None:
        mode = "finetune" if legacy else m["mode"]                     # legacy: full forward pass (no cached features)
        test_items = [{"sample_id": r["sample_id"], "image": r["top"], "label": None} for r in inp["test"]]
        tp = SV.load_single(test_items, inp["dataset_root"], size)
        t0 = time.time()
        pt = S.predict(model, tp, cfg, a.device, mode, timing=True)
        meta["inference"] = {"ufg_test_topcam": {"images": len(pt), "seconds": round(time.time() - t0, 2)}}
        rows = to_rows(pt, classes, "ufg_test_topcam")
        if not a.skip_hospi:
            hi, hroot, hinfo = hospi_items(cfg3)
            hp = SV.load_single(hi, hroot, size)
            t0 = time.time()
            ph = S.predict(model, hp, cfg, a.device, mode, timing=True)
            meta["inference"]["hospi_g1"] = {"images": len(ph), "seconds": round(time.time() - t0, 2), "sample_list": hinfo}
            rows += to_rows(ph, classes, "hospi")
        meta["inference"].update(batch_size=1, precision=cfg.get("precision"), eval_mode=True, tta=False, batchnorm_adaptation=False)
        write_jsonl(d / "predictions.jsonl", rows)

    train = SV.load_single(train_items, inp["dataset_root"], size)
    if a.stage in ("smoke", "select"):
        folds = S.grouped_folds(inp["dev_rows"], T.unit_of, int(cfg["selection"]["folds"]))
        seeds = [cfg["seeds"][0]] if a.stage == "smoke" else list(cfg["seeds"])
        cands = [a.smoke_epochs] if a.stage == "smoke" else list(cfg["epoch_candidates"])
        fold_ids = [0] if a.stage == "smoke" else list(range(len(folds)))
        d = run_dir(a.stage, "all")
        meta = {**base_meta(), "seeds": seeds, "epoch_candidates": cands, "folds": [{"held_out_units": len(f)} for f in folds]}
        write_json(d / "metadata.json", meta)
        runs, info = [], None
        for seed in seeds:
            for k in fold_ids:
                tr = [p for p in train if p["unit"] not in folds[k]]
                va = [p for p in train if p["unit"] in folds[k]]
                for ep in cands:
                    model, info = SV.new_model(m["backbone"], len(classes), size, pretrained)
                    before = {n: p.detach().clone() for n, p in model.backbone.named_parameters()} if a.stage == "smoke" else None
                    r = S.fit(model, m["mode"], tr, cfg, ep, seed, a.device, val_pairs=va)
                    row = {"seed": seed, "fold": k, "epochs": ep, "n_train": len(tr), "n_val": len(va), "final_val_acc": r["curve"][-1]["val_acc"],
                           "curve": r["curve"], "train_seconds": r["train_seconds"], "peak_gpu_memory_mb": r.get("peak_gpu_memory_mb"),
                           "trainable_params": r["trainable_params"], "total_params": r["total_params"]}
                    if before is not None:
                        changed = sum(not torch.equal(before[n], p.detach().to(before[n].device)) for n, p in model.backbone.named_parameters())
                        pv = S.predict(model, va[:2], cfg, a.device, m["mode"])
                        row["smoke_checks"] = {"loss_finite": all(c["train_loss"] == c["train_loss"] for c in r["curve"]),
                                               "backbone_tensors_changed": changed, "backbone_tensors": len(before),
                                               "frozen_backbone_ok": (changed == 0) if m["mode"] == "linear_probe" else (changed > 0),
                                               "prediction_ok": all(0 <= x["pred"] < len(classes) for x in pv),
                                               "single_view_input": all(p["images"][0] is p["images"][1] for p in tr)}
                    runs.append(row)
                    print(json.dumps({x: row[x] for x in ("seed", "fold", "epochs", "final_val_acc", "train_seconds", "peak_gpu_memory_mb")}), flush=True)
        meta["backbone_info"] = info
        if a.stage == "select":
            score = {ep: sum(r["final_val_acc"] for r in runs if r["epochs"] == ep) / sum(1 for r in runs if r["epochs"] == ep) for ep in cands}
            best = max(score.values())
            meta.update(mean_val_acc_by_epochs={str(k): round(v, 6) for k, v in score.items()}, chosen_epochs=min(ep for ep, v in score.items() if v == best))
        meta.update(status="completed", ended_at=utc_now(), runs=runs)
        write_json(d / ("selection.json" if a.stage == "select" else "smoke.json"), meta)
        write_json(d / "metadata.json", meta)
        print(f"wrote {rel_to_bench(d)}" + (f"; chosen epochs {meta['chosen_epochs']} ({meta['mean_val_acc_by_epochs']})" if a.stage == "select" else ""))
        return 0

    if a.stage == "legacy":
        finals = sorted((resolve_path(a.bp1_root) / m["experiment_id"] / "final").glob("*/checkpoint.pt"))
        if not finals:
            raise SystemExit(f"no BP1 final checkpoints under {a.bp1_root}/{m['experiment_id']}/final")
        for ck in finals:
            meta_old = read_json(ck.parent / "metadata.json")
            d = run_dir("legacy", f"seed{meta_old['seed']}")
            meta = {**base_meta(), "name": m["name"] + " (frozen BP1 dual-view model, one image via forward_single; control)",
                    "legacy_checkpoint": {"path": rel_to_bench(ck), "sha256": sha256_file(ck), "seed": meta_old["seed"]}}
            bb, dim, info = S.make_backbone(m["backbone"], True, size)
            dual = S.DualViewClassifier(bb, dim, len(classes))
            st = torch.load(ck, map_location="cpu")
            if st["classes"] != classes:
                raise SystemExit("legacy checkpoint classes differ from the frozen dev-seen types")
            (dual.head if st["part"] == "head" else dual).load_state_dict(st["state_dict"])
            model = SV.LegacySingleView(dual).to(a.device).eval()
            predict_targets(model, d, meta, legacy=True)
            meta.update(status="completed", ended_at=utc_now(), backbone_info=info)
            write_json(d / "metadata.json", meta)
            print(f"legacy seed {meta_old['seed']}: {rel_to_bench(d)}", flush=True)
        return 0

    # ---- final
    sel_path = resolve_path(a.selection) if a.selection else None
    if sel_path is None:
        cand = sorted(p for p in (out_root / run / "select").glob("*/selection.json") if read_json(p).get("status") == "completed")
        if not cand:
            raise SystemExit(f"no completed TopCam selection for {run}: run --stage select first")
        sel_path = cand[-1]
    sel = read_json(sel_path)
    if not a.test_mode and (not sel.get("is_protocol_run") or (sel.get("phase3_protocol") or {}).get("sha256") != p3["sha256"]):
        raise SystemExit("the selection was made under another protocol or in test mode")
    epochs = int(sel["chosen_epochs"])
    for seed in cfg["seeds"]:
        d = run_dir("final", f"seed{seed}")
        meta = {**base_meta(), "seed": seed, "epochs": epochs, "selection": rel_to_bench(sel_path)}
        write_json(d / "metadata.json", meta)
        model, info = SV.new_model(m["backbone"], len(classes), size, pretrained)
        r = S.fit(model, m["mode"], train, cfg, epochs, seed, a.device)
        state = model.head.state_dict() if m["mode"] == "linear_probe" else model.state_dict()
        torch.save({"state_dict": state, "part": "head" if m["mode"] == "linear_probe" else "full", "classes": classes, "backbone": info,
                    "view": "topCam"}, d / "checkpoint.pt")
        predict_targets(model, d, meta)
        write_json(d / "curve.json", r["curve"])
        meta.update(status="completed", ended_at=utc_now(), backbone_info=info, train_seconds=r["train_seconds"],
                    peak_gpu_memory_mb=r.get("peak_gpu_memory_mb"), total_params=r["total_params"], trainable_params=r["trainable_params"],
                    checkpoint={"file": "checkpoint.pt", "sha256": sha256_file(d / "checkpoint.pt")})
        write_json(d / "metadata.json", meta)
        print(f"seed {seed}: {epochs} epochs, train acc {r['curve'][-1]['train_acc']}, {rel_to_bench(d)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
