#!/usr/bin/env python3
"""HOSPI phase 3: frozen inputs of the HOSPI G1 benchmark and the matched UFG-SIC TopCam comparison.

  python scripts/hospi_phase3_prepare.py build        # Mac, after the phase-3 protocol is committed (needs local manifests)
  python scripts/hospi_phase3_prepare.py aliases [--dataset-root Hospitools_Dataset_DSLR]     # any machine (Mac / server)
  python scripts/hospi_phase3_prepare.py preflight    # Mac: reports/hospi_phase3_preflight_audit.md (local)

build writes data/hospi/phase3/ (git-ignored; copy the whole folder to the server):
  benchmark_g1/            label-free single-image question set of HOSPI G1 (1,010 single-instrument images): questions.jsonl,
                           benchmark_manifest.json, alias_map.jsonl (alias builder only)
  hospi_g1.json, hospi_g1_smoke.json                 sample lists (smoke = the first 4 sample ids; no label needed)
  ufg_test_shared_topcam.json, ufg_shared_smoke.json the UFG-SIC test_v2 records of the 10 shared L2 types (matched comparison)
  candidates_hospi_g1/H04  B11 candidates: the frozen HOSPI R14 (H04) rankings, unchanged order (top 5 used)
  candidates_ufg_topcam/V07 B11 candidates for UFG TopCam: the frozen phase-1 R14 TopCam (V07) rankings
  fineg_hospi_g1/          B10 FineG retrieval of HOSPI from the frozen H01 DINOv2 query features (one view)
  fineg_ufg_topcam/        B10 FineG retrieval of UFG TopCam from the frozen DINOv2 query vectors (fusion top_only)
  phase3_inputs.json       hashes of every input and output
aliases makes data/hospi/phase3/aliases_g1/<sample_id>.jpg -> the original HOSPI file (sha256 checked).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench import protocol as P  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now,  # noqa: E402
                                 write_json)
from surgir_bench.hospi import phase3 as H  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

OUT = "data/hospi/phase3"
CONFIG = "configs/hospi_external/benchmark_phase3/phase3.yaml"


def build(a) -> int:
    cfg = load_yaml(resolve_path(a.config))
    out = resolve_path(cfg["inputs"]["root"])
    proto = P.verify(cfg["protocol"])                           # committed, approved, unmodified phase-3 protocol
    hproto = load_yaml(resolve_path("configs/hospi_external/protocol.yaml"))
    man_dir = resolve_path(hproto["outputs"]["manifests"])
    fr = read_json(man_dir / "hospi_freeze.json")
    if not fr["approved"]:
        raise SystemExit("the HOSPI mapping freeze is not approved")
    amend = resolve_path(cfg["inputs"]["amendment"])
    rows = H.g1_rows(man_dir, amend)
    if len(rows) != int(cfg["inputs"]["expected_g1"]):
        raise SystemExit(f"G1 single-instrument images: {len(rows)}, frozen {cfg['inputs']['expected_g1']}")
    src = {"g1_manifest_sha256": sha256_file(man_dir / "hospi_g1.jsonl"), "freeze_sha256": sha256_file(man_dir / "hospi_freeze.json"),
           "amendment": {"path": rel_to_bench(amend), "sha256": sha256_file(amend)}}
    bman = H.build_question_set(rows, out / "benchmark_g1", src)
    ids = [r["sample_id"] for r in rows]
    sl = H.sample_list(out / "hospi_g1.json", "hospi_g1_single_instrument", ids, benchmark=bman["benchmark_id"])
    H.sample_list(out / "hospi_g1_smoke.json", "hospi_g1_smoke", ids[:4], note="the first 4 sample ids (label-free order)")

    # ---- matched UFG-SIC TopCam subset: test_v2 records of the shared L2 types (evaluation-side definition)
    bp1 = load_yaml(resolve_path("configs/benchmark_phase1/protocol.yaml"))
    tax = T.load(resolve_path(bp1["taxonomy"]["path"]), bp1["taxonomy"]["sha256"])
    tl = bp1["data"]["test"]
    if sha256_file(resolve_path(tl["sample_list"])) != tl["sha256"]:
        raise SystemExit("test split differs from the frozen one")
    test = read_json(resolve_path(tl["sample_list"]))["sample_ids"]
    gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    g1_types = sorted({r["canonical_type_id"] for r in rows})
    shared = [s for s in test if tax["classes"][gt[s]["class_id"]]["type_id"] in set(g1_types)]
    ufg_sl = H.sample_list(out / "ufg_test_shared_topcam.json", "test_v2_shared_g1_types", shared, shared_types=g1_types,
                           view="topCam", note="test_v2 records whose GT type is one of the HOSPI G1 types")
    H.sample_list(out / "ufg_shared_smoke.json", "test_v2_shared_smoke", shared[:3])

    # ---- B11 candidates (frozen rankings, unchanged order)
    hr = resolve_path(cfg["reuse"]["hospi_run"])
    hm = read_json(hr / "manifest.json")
    if sha256_file(hr / "H04" / "rankings.jsonl") != hm["methods"]["H04"]["sha256"]:
        raise SystemExit("the frozen HOSPI H04 rankings changed")
    h04 = {r["sample_id"]: r["ranking"] for r in read_jsonl(hr / "H04" / "rankings.jsonl")}
    H.write_candidates(out / "candidates_hospi_g1", "H04", "SurgIR-R (R14) on HOSPI, single view", "frozen HOSPI phase-2 run H04 (RRF k=60)",
                       h04, ids, {"name": sl["name"], "n": len(ids), "sha256": sha256_file(out / "hospi_g1.json")}, proto,
                       {"path": rel_to_bench(hr / "H04" / "rankings.jsonl"), "sha256": hm["methods"]["H04"]["sha256"]})
    vr = resolve_path(cfg["reuse"]["ufg_view_ablation"])
    vm = read_json(vr / "manifest.json")
    if sha256_file(vr / "V07" / "rankings.jsonl") != vm["conditions"]["V07"]["sha256"]:
        raise SystemExit("the frozen phase-1 V07 rankings changed")
    v07 = {r["sample_id"]: r["ranking"] for r in read_jsonl(vr / "V07" / "rankings.jsonl")}
    H.write_candidates(out / "candidates_ufg_topcam", "V07", "R14 on UFG-SIC TopCam only (phase 1 V07)", "frozen phase-1 run V07 (RRF k=60)",
                       v07, shared, {"name": ufg_sl["name"], "n": len(shared), "sha256": sha256_file(out / "ufg_test_shared_topcam.json")}, proto,
                       {"path": rel_to_bench(vr / "V07" / "rankings.jsonl"), "sha256": vm["conditions"]["V07"]["sha256"]})

    # ---- B10 FineG retrieval, one view
    kb = load_fineg_kb(resolve_path("knowledge/fineg_kb_v1"))
    dq = sorted(glob.glob(str(hr / "_cache" / "dinov2_hospi_q_*.npz")))
    if len(dq) != 1:
        raise SystemExit("expected exactly one frozen HOSPI DINOv2 query cache")
    order = [r["sample_id"] for r in read_jsonl(man_dir / "hospi_inference_g12.jsonl")]
    if sha256_file(man_dir / "hospi_inference_g12.jsonl") != hm["inference_manifest"]["sha256"]:
        raise SystemExit("the HOSPI inference manifest differs from the one of the frozen run")
    V = np.load(dq[0])["V"]
    pos = {s: i for i, s in enumerate(order)}
    Vg = V[[pos[s] for s in ids]]
    H.write_fineg(out / "fineg_hospi_g1", ids, H.single_view_fineg(Vg, ids, kb), kb, bman,
                  {"what": "frozen H01 DINOv2 HOSPI query features", "path": rel_to_bench(Path(dq[0])), "sha256": sha256_file(Path(dq[0])),
                   "sample_list": sl["name"]}, proto)
    qv = np.load(resolve_path("retrieval/fineg_kb_v1__mean/query_vectors.npz"), allow_pickle=False)
    uid = [str(x) for x in qv["sample_ids"]]
    up = {s: i for i, s in enumerate(uid)}
    ufg_bman = read_json(resolve_path("benchmark/benchmark_manifest.json"))
    if str(qv["questions_sha256"]) != ufg_bman["files"]["questions.jsonl"]["sha256"]:
        raise SystemExit("the UFG DINOv2 query vectors belong to another benchmark version")
    Vt = qv["topCam"].astype(np.float32)[[up[s] for s in shared]]
    H.write_fineg(out / "fineg_ufg_topcam", shared, H.single_view_fineg(Vt, shared, kb), kb, ufg_bman,
                  {"what": "frozen UFG-SIC DINOv2 query vectors, topCam only", "path": "retrieval/fineg_kb_v1__mean/query_vectors.npz",
                   "sha256": sha256_file(resolve_path("retrieval/fineg_kb_v1__mean/query_vectors.npz")), "sample_list": ufg_sl["name"]}, proto)

    files = sorted(p for p in out.rglob("*") if p.is_file() and "aliases_g1" not in p.parts and p.name != "phase3_inputs.json")
    write_json(out / "phase3_inputs.json", {"created_at": utc_now(), "version": H.VERSION, "protocol": proto,
                                            "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read_by_inference": False,
                                            "counts": {"hospi_g1": len(ids), "ufg_shared": len(shared), "shared_types": len(g1_types)},
                                            "files": {str(p.relative_to(out)): sha256_file(p) for p in files}})
    print(f"HOSPI G1 {len(ids)} images, UFG shared {len(shared)} records ({len(g1_types)} types) -> {rel_to_bench(out)}")
    return 0


def preflight(a) -> int:
    """reports/hospi_phase3_preflight_audit.md: G1 composition, source / KB coverage, duplicates, frozen inputs and run configs."""
    from collections import Counter
    cfg = load_yaml(resolve_path(a.config))
    hproto = load_yaml(resolve_path("configs/hospi_external/protocol.yaml"))
    man_dir = resolve_path(hproto["outputs"]["manifests"])
    allg1 = list(read_jsonl(man_dir / "hospi_g1.jsonl"))
    rows = H.g1_rows(man_dir, resolve_path(cfg["inputs"]["amendment"]))
    bp1 = load_yaml(resolve_path("configs/benchmark_phase1/protocol.yaml"))
    tax = T.load(resolve_path(bp1["taxonomy"]["path"]), bp1["taxonomy"]["sha256"])
    seen = set(tax["dev_seen_types"])
    gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    test = read_json(resolve_path(bp1["data"]["test"]["sample_list"]))["sample_ids"]
    dev = read_json(resolve_path(bp1["data"]["dev"]["sample_list"]))["sample_ids"]
    ttype = lambda s: tax["eval_type"][tax["classes"][gt[s]["class_id"]]["type_id"]]  # noqa: E731
    n_test, n_dev = Counter(ttype(s) for s in test), Counter(ttype(s) for s in dev)
    hr, vr = resolve_path(cfg["reuse"]["hospi_run"]), resolve_path(cfg["reuse"]["ufg_view_ablation"])
    hm, vm = read_json(hr / "manifest.json"), read_json(vr / "manifest.json")
    L = ["# HOSPI phase 3 - preflight audit", "", f"Generated {utc_now()} by scripts/hospi_phase3_prepare.py preflight (before any phase-3 model call).", "",
         "HOSPI is partially unblinded: the phase-2 retrieval results (B12-B15) and the amendment-1 single-instrument selection were seen "
         "before phase 3; phase 3 is a supplementary external comparison of frozen methods.", "",
         "## 1. HOSPI G1 sample set", "",
         f"- G1 manifest: {len(allg1)} images; amendment 1 (single-instrument frames, primary) keeps **{len(rows)}** "
         f"(expected {cfg['inputs']['expected_g1']}: {'OK' if len(rows) == int(cfg['inputs']['expected_g1']) else 'MISMATCH'}).",
         f"- Every G1 L2 in UFG-SIC dev_v2: {all(r['in_ufg_dev'] for r in rows)}; in the dev_v2-seen classification space of B01-B04: "
         f"{all(r['canonical_type_id'] in seen for r in rows)} -> G1_train_seen = G1 (no separate subset needed).",
         f"- Every G1 L2 covered by KB v1: {all(r['in_kb_v1'] for r in rows)}.", "",
         "| L1 | L2 (KB type) | Domain | G1 images | UFG dev_v2 records | UFG test_v2 records |", "|---|---|---|---:|---:|---:|"]
    by = Counter((r["canonical_l1"], r["canonical_l2"], r["canonical_type_id"], r["speciality"]) for r in rows)
    for (l1, l2, t, sp), n in sorted(by.items(), key=lambda x: -x[1]):
        e = tax["eval_type"][t]
        L.append(f"| {l1} | {l2} (`{t}`) | {sp} | {n} | {n_dev.get(e, 0)} | {n_test.get(e, 0)} |")
    shared = read_json(resolve_path(cfg["inputs"]["root"]) / "ufg_test_shared_topcam.json") if (resolve_path(cfg["inputs"]["root"]) / "ufg_test_shared_topcam.json").exists() else None
    L += ["", f"- Domains: {dict(Counter(r['speciality'] for r in rows))}; L1 families: {dict(Counter(r['canonical_l1'] for r in rows))}.",
          f"- T_shared (G1 types in UFG-SIC test_v2): {len(by)} types, {sum(n_test.get(tax['eval_type'][k[2]], 0) for k in by)} UFG test_v2 records"
          + (f" (built list: {shared['n']})" if shared else "") + ".", "",
          "## 2. Duplicates, near-duplicates, capture groups, entities", "",
          f"- Exact duplicates (sha256): {len(rows) - len({r['image_sha256'] for r in rows})} (unique images {len({r['image_sha256'] for r in rows})}).",
          f"- Near-duplicate groups (pHash): {len({r['near_duplicate_group_id'] for r in rows if r['near_duplicate_group_id']})} groups covering "
          f"{sum(1 for r in rows if r['near_duplicate_group_id'])} images.",
          f"- Capture folders (collection_group_id, the statistical unit): {len({r['collection_group_id'] for r in rows})}; "
          f"instrument entity ids: {sum(1 for r in rows if r['entity_id'])} (none: images are not treated as independent instruments).", "",
          "## 3. Frozen retrieval inputs reused (B12-B15)", "",
          f"- HOSPI run {rel_to_bench(hr)}: view protocol {hm.get('hospi_view_protocol')}, RRF k = {hm['rrf_k']}, type space {hm['type_space']}, "
          f"inference manifest sha256 {hm['inference_manifest']['sha256'][:16]}.",
          "", "| Method | HOSPI run | sha256 | UFG TopCam run | sha256 |", "|---|---|---|---|---|"]
    for b, (h, v) in cfg["reuse"]["map"].items():
        hs, vs = sha256_file(hr / h / "rankings.jsonl"), sha256_file(vr / v / "rankings.jsonl")
        L.append(f"| {b} | {h} | {hs[:16]} ({'OK' if hs == hm['methods'][h]['sha256'] else 'CHANGED'}) | {v} | "
                 f"{vs[:16]} ({'OK' if vs == vm['conditions'][v]['sha256'] else 'CHANGED'}) |")
    L += ["", f"- KB: FineG KB fineg_kb_v1 content hash {read_json(resolve_path('knowledge/fineg_kb_v1/fineg_kb_manifest.json'))['content_hash'][:16]}; "
          f"{hm['assets']['fineg_kb']['n_refs']} references, {hm['assets']['fineg_kb']['n_types']} types.", "",
          "## 4. UFG-SIC B01-B17 configurations reused (single-view adaptation only)", "",
          "| ID | Historical run / setting | Phase-3 adaptation |", "|---|---|---|"]
    for b in ("B01", "B02", "B03", "B04"):
        m = bp1["methods"][b]
        L.append(f"| {b} | {m['backbone']} {m['mode']}, BP1 supervised settings (image {bp1['supervised']['image_size']}, batch {bp1['supervised']['batch_size']}, "
                 f"epochs {bp1['supervised']['epoch_candidates']}, seeds {bp1['supervised']['seeds']}), weights {m['weights']['torchvision_file']} | "
                 "TopCam-only retraining on the 94 unique dev_v2 pairs; eval mode; no TTA / BN adaptation |")
    for b in ("B05", "B06"):
        m = bp1["methods"][b]
        L.append(f"| {b} | {m['encoder']} {m['weights']['hf_model_id']} (revision {m['weights'].get('revision')}), template \"{bp1['zero_shot']['template']}\" | one image (mean over one view) |")
    for b in ("B07", "B08", "B09", "B10", "B11"):
        m = bp1["methods"][b]
        runs = ", ".join(f"{k}: {v}" for k, v in m["runs"].items())
        L.append(f"| {b} | {runs} | single-view prompt (prompts/hospi_phase3), input_mode single_view / top_only |")
    L += ["| B12-B15 | frozen rankings (section 3) | reused unchanged |",
          "| B16 / B17 | configs/benchmark_phase1/amendment_2_rar_g2d.yaml (CLIP ViT-B/16, 373 references, RAR 5 candidates; G2D theta 0.70, K 3-10, full-distribution entropy) | one image's CLIP feature (exact single-view arithmetic), single-image prompt |",
          "", "## 5. Single-view prompts", "", "| Frozen prompt | Single-view variant | sha256 |", "|---|---|---|"]
    from surgir_bench.hospi import single_view_prompts as SVP
    for src, dst in SVP.SOURCES.items():
        L.append(f"| {src} | {dst} | {sha256_file(resolve_path(dst))[:16]} |")
    out = resolve_path("reports/hospi_phase3_preflight_audit.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {rel_to_bench(out)}")
    return 0


def aliases(a) -> int:
    cfg = load_yaml(resolve_path(a.config))
    out = resolve_path(cfg["inputs"]["root"])
    hproto = load_yaml(resolve_path("configs/hospi_external/protocol.yaml"))
    root = resolve_path(a.dataset_root or os.environ.get("SURGIR_HOSPI_ROOT") or hproto["dataset"]["root"])
    r = H.make_aliases(out / "benchmark_g1" / "alias_map.jsonl", root, resolve_path(cfg["inputs"]["alias_dir"]))
    print(r)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["build", "aliases", "preflight"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--dataset-root")
    a = ap.parse_args()
    return {"build": build, "aliases": aliases, "preflight": preflight}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
