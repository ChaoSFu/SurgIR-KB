#!/usr/bin/env python3
"""HOSPI external validation, phase 2: frozen-KB single-view retrieval H01-H04 (no VLM, no training, no tuning).

  python scripts/run_hospi_retrieval.py smoke [--device auto]       # engineering smoke set (8 label-free sample ids)
  python scripts/run_hospi_retrieval.py run   [--device auto]       # G1 + G2, only after the mapping review is approved

  H01 DINOv2 direct retrieval  frozen R2, single view (best reference per type)
  H02 SigLIP2 I2I              frozen R12b, single view, UFG topCam reference-rotation protocol (0/90/180/270)
  H03 SigLIP2 I2T              frozen R13 type texts, single view
  H04 SurgIR-R                 frozen R14 = RRF(k=60) of H02 and H03
Ground-truth isolation: reads only the label-free inference manifest (sample id, image path, view count, size, sha256).
The image path is opened, never parsed; every file is checked against its sha256 before encoding. Images are decoded as
stored (PIL, RGB, no EXIF transpose), exactly like the frozen UFG-SIC loaders. Rankings cover all 94 KB types.
`run` refuses unless data/manifests/hospi_freeze.json says the mapping was approved and every frozen hash still holds; the
image-level review must be done, or --folder-labels-only records that the frames were not reviewed one by one.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.dataset import hospi  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402
from surgir_bench.retrieval.visual import kb_encoder  # noqa: E402

PROTOCOL = "configs/hospi_external/protocol.yaml"
MANIFESTS = {"smoke": "hospi_inference_smoke.jsonl", "run": "hospi_inference_g12.jsonl"}
OUT = {"smoke": "retrieval/hospi_frozen_kb_smoke", "run": "retrieval/hospi_frozen_kb_g12"}
LOADER = "pil_open_load_rgb_no_exif_transpose_v1"
METHODS = {"H01": "DINOv2 direct retrieval (R2, single view)", "H02": "SigLIP2 I2I (R12b, single view, rotated references)",
           "H03": "SigLIP2 I2T (R13, single view)", "H04": "SurgIR-R (R14 = RRF k=60 of H02 and H03)"}


def check_freeze(man_dir: Path, mode: str, folder_labels_only: bool, proto: dict) -> dict:
    fr = read_json(man_dir / "hospi_freeze.json")
    out = {"approved": fr["approved"], "image_review_done": fr.get("image_review_done"), "freeze_sha256": sha256_file(man_dir / "hospi_freeze.json")}
    bad = [fn for fn in (MANIFESTS[mode],) if sha256_file(man_dir / fn) != fr["outputs"][fn]]
    if bad:
        raise SystemExit(f"{bad} changed after the freeze (re-run scripts/build_hospi_taxonomy.py)")
    if mode == "run":
        if not fr["approved"]:
            raise SystemExit("the HOSPI mapping is not approved yet (label_mapping.yaml status: proposed) - formal retrieval is not allowed")
        if sha256_file(resolve_path(proto["taxonomy"]["mapping_table"])) != fr["inputs"]["mapping_table"]["sha256"]:
            raise SystemExit("label_mapping.yaml changed after the freeze")
        if not fr.get("image_review_done") and not folder_labels_only:
            raise SystemExit("the image-level review is not done: finish it, or pass --folder-labels-only to run on folder labels")
    out["folder_labels_only"] = bool(folder_labels_only) and not fr.get("image_review_done")
    return out


def load_images(root: Path, rows: list[dict]):
    from PIL import Image
    ims = []
    for r in rows:
        p = root / r["image_path"]
        if sha256_file(p) != r["image_sha256"]:
            raise SystemExit(f"{r['sample_id']}: image file does not match its frozen sha256")
        with Image.open(p) as im:
            im.load()
            ims.append(im.convert("RGB"))
    return ims


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["smoke", "run"])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:N | mps | cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--folder-labels-only", action="store_true", help="run without the image-level review (recorded)")
    ap.add_argument("--out")
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    root = resolve_path(a.dataset_root or proto["dataset"]["root"])
    man_dir = resolve_path(proto["outputs"]["manifests"])
    gate = check_freeze(man_dir, a.mode, a.folder_labels_only, proto)
    rows = read_jsonl(man_dir / MANIFESTS[a.mode])
    if any(set(r) != set(hospi.INFERENCE_FIELDS) for r in rows):
        raise SystemExit("the inference manifest carries fields outside the label-free list")
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(r["query_view_count"] != 1 for r in rows):
        raise SystemExit("HOSPI queries are single images with unique sample ids")
    out = resolve_path(a.out or OUT[a.mode])
    out.mkdir(parents=True, exist_ok=True)
    A = F.load_assets(resolve_path(a.kb_root), own_cache=out / "_cache")
    types, ref_types = A["types"], A["ref_types"]
    imgs_key = sha256_text("\n".join(f"{r['sample_id']}\t{r['image_sha256']}" for r in rows))

    import torch
    from surgir_bench.retrieval.encoders import _device
    device = _device(torch, a.device)
    t0 = time.perf_counter()

    def encode_siglip2():
        e = make_encoder("siglip2", {**A["siglip2_cfg"], "device": device})
        e.load()
        vs = []
        for i in range(0, len(rows), a.batch):
            vs.append(e.encode_images(load_images(root, rows[i:i + a.batch])))
            print(f"  SigLIP2 {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
        return np.concatenate(vs), {"what": "HOSPI queries, SigLIP2", "n": len(rows), "device": device,
                                    "encoder_identity": {k: v for k, v in e.identity().items() if k != "texts_truncated"}}

    def encode_dinov2():
        enc, combine, vcfg = kb_encoder(resolve_path(a.kb_root), A["fkb"].manifest["encoder"], device)
        vs = []
        for i in range(0, len(rows), a.batch):
            cls, patch = enc.encode(load_images(root, rows[i:i + a.batch]))
            vs.append(combine(cls, patch))
            print(f"  DINOv2 {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
        return np.concatenate(vs), {"what": "HOSPI queries, DINOv2", "n": len(rows), "device": device, "encoder": A["fkb"].manifest["encoder"]}

    qs, qs_info = A["cache"].get("siglip2_hospi_q", {**A["enc_key"], "images": imgs_key, "loader": LOADER}, encode_siglip2)
    qd, qd_info = A["cache"].get("dinov2_hospi_q", {"encoder": A["fkb"].manifest["encoder"], "images": imgs_key, "loader": LOADER}, encode_dinov2)
    t_enc = time.perf_counter() - t0
    t1 = time.perf_counter()
    res = {"H01": diag.rankings(views.r2_scores([qd], A["G"], ref_types, types), types, ids),
           "H02": diag.rankings(views.r12b_scores([qs], [views.HOSPI_VIEW_PROTOCOL], A["R"], A["angles"], ref_types, types), types, ids),
           "H03": diag.rankings(views.r13_scores([qs], A["T0"]), types, ids)}
    res["H04"] = views.r14_rows(res["H02"], res["H03"], types)
    t_rank = time.perf_counter() - t1
    for m, rs in res.items():
        if any(len(r["ranking"]) != len(types) for r in rs):
            raise SystemExit(f"{m}: a ranking does not cover all {len(types)} KB types")
        (out / m).mkdir(parents=True, exist_ok=True)
        write_jsonl(out / m / "rankings.jsonl", rs)
    write_json(out / "manifest.json", {
        "created_at": utc_now(), "mode": a.mode, "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
        "protocol": {"path": a.protocol, "sha256": sha256_file(resolve_path(a.protocol))}, "freeze_gate": gate,
        "inference_manifest": {"path": rel_to_bench(man_dir / MANIFESTS[a.mode]), "sha256": sha256_file(man_dir / MANIFESTS[a.mode]), "n": len(rows)},
        "ground_truth_read": False, "vlm_calls": 0, "image_loader": LOADER, "query_views": 1, "hospi_view_protocol": views.HOSPI_VIEW_PROTOCOL,
        "type_space": len(types), "rrf_k": views.RRF_K, "assets": A["identity"],
        "query_features": {"siglip2": {k: qs_info.get(k) for k in ("cache_hit", "key", "shape", "device", "encoder_identity")},
                           "dinov2": {k: qd_info.get(k) for k in ("cache_hit", "key", "shape", "device", "encoder")}},
        "timing": {"device": device, "encode_s_total": round(t_enc, 2), "rank_ms_per_image_all_methods": round(1000 * t_rank / max(1, len(rows)), 3)},
        "methods": {m: {"name": METHODS[m], "sha256": sha256_file(out / m / "rankings.jsonl")} for m in res}})
    print(f"{a.mode}: {len(rows)} images, H01-H04 rankings over {len(types)} types -> {rel_to_bench(out)}")
    for m, rs in res.items():
        print(" ", m, "top-1 of first 3:", [r["ranking"][0] for r in rs[:3]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
