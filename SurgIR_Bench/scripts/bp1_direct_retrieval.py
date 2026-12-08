#!/usr/bin/env python3
"""Benchmark phase 1, amendment 1: retrieval-based recognition B12-B15 (frozen retrieval, no VLM, no training).

  python scripts/bp1_direct_retrieval.py rank                                   # test rankings (no image encoding)
  python scripts/bp1_direct_retrieval.py timing --dataset-root <UFG-SIC root>   # online cost, re-encoding the queries

rank: writes retrieval/bp1_test_v2/<B>/rankings.jsonl and manifest.json. The top-1 type is the L2 prediction (scored
by eval_benchmark_phase1.py).
* B12 (R2, DINOv2): recomputed from the cached DINOv2 query vectors (retrieval/fineg_kb_v1__mean, all 1130 samples)
  with the stage-1 R2 rule (per view the best reference per type, then the mean of the two views; diag.fuse_views
  "type_mean"). Gate: the same code on the dev ids must reproduce retrieval/diag_dev_v2/R2 exactly.
* B13 (R12b), B14 (R13), B15 (R14 = B0): the frozen test rankings of the test_v2 confirmation run
  (retrieval/confirm_test_v2/rankings), reused after checking their sha256 against that run's manifest.
timing: per pair, both views encoded with the frozen encoder and preprocessing (DINOv2 for B12; SigLIP2 for
B13-B15, which share it), then scored against the precomputed gallery (reference / rotated reference / type-text
embeddings from the frozen caches). Records latency, ranking time and peak accelerator memory, and checks that the
recomputed rankings agree with the frozen ones. Offline one-off costs (reference / text embeddings) are read from the
cache records where they were timed. Never opens the ground truth.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, stage2, type_text  # noqa: E402
from surgir_bench.retrieval.candidates import load_query_vectors  # noqa: E402
from surgir_bench.retrieval.encoders import l2n, make_encoder  # noqa: E402
from surgir_bench.retrieval.visual import kb_encoder, load_fineg_kb  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"
AMENDMENT = "configs/benchmark_phase1/amendment_1_retrieval.yaml"
CONFIRM = "retrieval/confirm_test_v2"
REUSED = {"B13": "R12b", "B14": "R13", "B15": "B0"}
CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split_ids(proto: dict, key: str) -> list[str]:
    sl = proto["data"][key]
    if sha256_file(resolve_path(sl["sample_list"])) != sl["sha256"]:
        raise SystemExit(f"{sl['sample_list']} differs from the frozen split")
    return read_json(resolve_path(sl["sample_list"]))["sample_ids"]


def r2_rows(ids: list[str], qv, idx, fkb) -> list[dict]:
    ref_types = [r["type_id"] for r in fkb.reps]
    types = sorted(set(ref_types))
    Q = {v: np.stack([qv[v][idx[s]] for s in ids]) for v in ("topCam", "sideView")}
    _, scores = diag.fuse_views(Q["topCam"] @ fkb.vectors.T, Q["sideView"] @ fkb.vectors.T, ref_types, "type_mean", 60, types)
    return diag.rankings(scores, types, ids)


def rank(a, proto: dict, amend: dict) -> int:
    test, dev = split_ids(proto, "test"), split_ids(proto, "dev")
    bm = read_json(resolve_path("benchmark/benchmark_manifest.json"))
    fkb = load_fineg_kb(resolve_path("knowledge/fineg_kb_v1"))
    qv, idx, qmeta = load_query_vectors(resolve_path("retrieval/fineg_kb_v1__mean/query_vectors.npz"), fkb.manifest,
                                        bm["files"]["questions.jsonl"]["sha256"])
    frozen = read_json(resolve_path("retrieval/diag_dev_v2/R2/config.json"))
    if frozen["spec"] != {"fg": "none", "fusion": "type_mean", "side": "global"} or frozen["inputs"]["query_vectors"]["sha256"] != qmeta["sha256"] \
            or frozen["inputs"]["fineg_kb"]["content_hash"] != fkb.manifest["content_hash"]:
        raise SystemExit("the frozen R2 configuration or its inputs differ from the ones available here")
    dev_rows = r2_rows(dev, qv, idx, fkb)
    stored = {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path("retrieval/diag_dev_v2/R2/rankings.jsonl"))}
    same = sum(r["ranking"] == stored[r["sample_id"]] for r in dev_rows)
    if same != len(dev):
        raise SystemExit(f"R2 dev gate failed: {same}/{len(dev)} rankings reproduced")
    out = resolve_path(amend["retrieval"]["rankings_root"])
    man = {"created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "amendment": amend["version"],
           "test_split_sha256": proto["data"]["test"]["sha256"], "ground_truth_read": False, "vlm_calls": 0, "methods": {}}
    t0 = time.perf_counter()
    rows = r2_rows(test, qv, idx, fkb)
    t_rank = time.perf_counter() - t0
    (out / "B12").mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "B12" / "rankings.jsonl", rows)
    man["methods"]["B12"] = {"config": "R2", "source": "recomputed", "frozen_config": "retrieval/diag_dev_v2/R2/config.json",
                             "encoder": fkb.manifest["encoder"], "query_vectors": qmeta, "fineg_kb_content_hash": fkb.manifest["content_hash"],
                             "dev_gate": f"{same}/{len(dev)} dev rankings identical to retrieval/diag_dev_v2/R2",
                             "ranking_ms_per_sample": round(1000 * t_rank / len(test), 4), "n": len(rows),
                             "sha256": sha256_file(out / "B12" / "rankings.jsonl")}
    cm = read_json(resolve_path(CONFIRM) / "manifest.json")
    if cm["sample_list"]["sha256"] != proto["data"]["test"]["sha256"] or cm.get("ground_truth_read") is not False:
        raise SystemExit("the confirmation rankings are not for the frozen test split")
    for b, arm in REUSED.items():
        src = resolve_path(CONFIRM) / "rankings" / f"{arm}.jsonl"
        if sha256_file(src) != cm["outputs"][f"rankings/{arm}.jsonl"]:
            raise SystemExit(f"{rel_to_bench(src)} differs from the confirmation manifest")
        rows = read_jsonl(src)
        if [r["sample_id"] for r in rows] != test and sorted(r["sample_id"] for r in rows) != sorted(test):
            raise SystemExit(f"{arm}: rankings do not cover the test split")
        (out / b).mkdir(parents=True, exist_ok=True)
        write_jsonl(out / b / "rankings.jsonl", rows)
        man["methods"][b] = {"config": "R14" if arm == "B0" else arm, "source": rel_to_bench(src), "source_sha256": cm["outputs"][f"rankings/{arm}.jsonl"],
                             "confirmation": {"protocol": cm["protocol"], "git": cm.get("git"), "elapsed_s_all_arms": cm.get("elapsed_s")},
                             "n": len(rows), "sha256": sha256_file(out / b / "rankings.jsonl")}
    write_json(out / "manifest.json", man)
    for b, m in man["methods"].items():
        print(f"{b} {m['config']}: {m['n']} rankings ({m.get('dev_gate') or m['source']})")
    return 0


class Peak:
    """Peak accelerator memory (CUDA: allocator peak of the process; MPS: the process's driver allocation, sampled after
    every pair, so it includes framework overhead and is an upper bound for the encoder)."""

    def __init__(self, torch, device: str):
        self.torch, self.device, self.mps_peak = torch, device, 0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    def sample(self):
        if self.device == "mps":
            self.mps_peak = max(self.mps_peak, self.torch.mps.driver_allocated_memory())

    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def mb(self):
        if self.device.startswith("cuda"):
            return round(self.torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        if self.device == "mps":
            return round(self.mps_peak / 2 ** 20, 1)
        return None


def timing(a, proto: dict, amend: dict) -> int:
    import torch
    from PIL import Image

    from surgir_bench.retrieval.encoders import _device
    test = split_ids(proto, "test")[: a.limit or None]
    root = Path(a.dataset_root) if a.dataset_root else None
    if root is None:
        raise SystemExit("--dataset-root is needed (the query images are re-encoded)")
    root = root if root.is_absolute() else resolve_path(str(root))
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path("benchmark/questions.jsonl"))}
    frozen_rank = {b: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(amend["retrieval"]["rankings_root"]) / b / "rankings.jsonl")}
                   for b in ("B12", "B13", "B14", "B15")}
    device = _device(torch, a.device)

    def pair(s):
        ims = []
        for view in ("topCam", "sideView"):
            with Image.open(root / next(i["path"] for i in qs[s]["images"] if i["view"] == view)) as im:
                im.load()
                ims.append(im.convert("RGB"))
        return ims

    fkb = load_fineg_kb(resolve_path("knowledge/fineg_kb_v1"))
    refs, ref_types = fkb.reps, [r["type_id"] for r in fkb.reps]
    types = sorted(set(ref_types))
    kb = resolve_path(a.kb_root)
    out = {"created_at": utc_now(), "device": device, "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else
           ("Apple MPS" if device == "mps" else "CPU"), "n_pairs": len(test), "warmup_pairs": a.warmup, "batch": "one pair (2 images) at a time",
           "ground_truth_read": False, "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "methods": {}}

    def run(name, encode, score_fns):
        peak = Peak(torch, device)
        enc_ms, rank_ms = [], {b: [] for b in score_fns}
        agree = {b: [0, 0] for b in score_fns}
        for i, s in enumerate(test):
            ims = pair(s)
            peak.sync()
            t0 = time.perf_counter()
            q = encode(ims)
            peak.sync()
            t1 = time.perf_counter()
            peak.sample()
            for b, fn in score_fns.items():
                t2 = time.perf_counter()
                r = fn(q)
                t3 = time.perf_counter()
                if i >= a.warmup:
                    rank_ms[b].append(1000 * (t3 - t2))
                agree[b][0] += r[0] == frozen_rank[b][s][0]
                agree[b][1] += r == frozen_rank[b][s][: len(r)]
            if i >= a.warmup:
                enc_ms.append(1000 * (t1 - t0))
        for b in score_fns:
            out["methods"][b] = {"encoder": name, "encode_ms_per_pair_mean": round(statistics.mean(enc_ms), 2), "encode_ms_per_pair_median": round(statistics.median(enc_ms), 2),
                                 "rank_ms_per_pair_mean": round(statistics.mean(rank_ms[b]), 3),
                                 "online_ms_per_pair": round(statistics.mean(enc_ms) + statistics.mean(rank_ms[b]), 2),
                                 "peak_accelerator_memory_mb": peak.mb(), "top1_agrees_with_frozen": f"{agree[b][0]}/{len(test)}",
                                 "ranking_agrees_with_frozen": f"{agree[b][1]}/{len(test)}"}

    # ---- B12: DINOv2 (the KB encoder, pad_square_bgmedian_v1, 448, cls+meanpatch)
    encoder, combine, vcfg = kb_encoder(kb, fkb.manifest["encoder"], device)
    G = fkb.vectors

    def enc_dino(ims):
        cls, patch = encoder.encode(ims)
        return combine(cls, patch)

    def score_r2(q):
        _, sc = diag.fuse_views(q[:1] @ G.T, q[1:] @ G.T, ref_types, "type_mean", 60, types)
        return diag.order(sc[0], types)
    run("dinov2", enc_dino, {"B12": score_r2})
    n_dino = sum(p.numel() for p in encoder.model.parameters()) if hasattr(encoder, "model") else None
    out["methods"]["B12"].update(n_params=n_dino, encoder_identity=fkb.manifest["encoder"])
    del encoder                                          # release DINOv2 before SigLIP2 is measured
    import gc
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    # ---- B13-B15: SigLIP2 (R14's encoder), rotated references (R12b), type texts (R13), RRF k=60 (R14)
    mgm, s3m = _script("retrieval_mg"), _script("retrieval_stage3")
    cfg = load_yaml(resolve_path("configs/retrieval_stage3.yaml"))
    sig, angles = {**cfg["encoders"]["siglip2"], "device": device}, list(cfg["rotation"]["angles"])
    e = make_encoder("siglip2", sig)
    e.load()
    enc_key = {"encoder": "siglip2", "cfg": cfg["encoders"]["siglip2"], **({"weights_sha256": e.weights_sha256} if getattr(e, "weights_sha256", None) else {})}
    cache = mgm.Cache(resolve_path(amend["retrieval"]["rankings_root"]) / "_timing_cache",
                      [resolve_path(c) for c in ("retrieval/diag_dev_v2/_cache/stage3", "retrieval/mg_dev_v2/_cache", "retrieval/p2text_dev_v2/_cache")])
    ref_ids = [r["image_id"] for r in refs]
    R, rinfo = cache.get("siglip2_refs", {**enc_key, "refs": sha256_text("\n".join(ref_ids)), "angles": angles, "v": stage2.ROT_VERSION},
                         lambda: (_ for _ in ()).throw(SystemExit("reference features missing from the stage-3 cache")))
    cards_l, names = read_jsonl(kb / CARDS), read_jsonl(kb / NAMES)
    r13_texts, _ = type_text.build(cards_l, names, types)
    flat = [(t, x["text"]) for t in types for x in r13_texts.get(t, [])]
    E0, tinfo = cache.get("siglip2_texts", {**enc_key, "texts": sha256_text("\n".join(f"{t}\t{s}" for t, s in flat)), "v": type_text.TEXT_VERSION,
                                            "text_preprocess": e.TEXT_PREPROCESS},
                          lambda: (_ for _ in ()).throw(SystemExit("type-text features missing from the frozen caches")))
    T0 = np.stack([l2n(E0[[k for k, (tt, _) in enumerate(flat) if tt == t]].mean(axis=0)) for t in types])
    n_ang = len(angles)
    R0 = R.reshape(len(refs), n_ang, -1)[:, angles.index(0)]

    def enc_sig(ims):
        return e.encode_images(ims)

    def r12b(q):
        S_rot = (q[:1] @ R.T).reshape(1, len(refs), n_ang)
        S_top, _ = stage2.rotation_max(S_rot)
        _, t_top = diag.type_max(S_top, ref_types, types)
        _, t_side = diag.type_max(q[1:] @ R0.T, ref_types, types)
        return diag.order(((t_top + t_side) / 2.0)[0], types)

    def r13(q):
        return diag.order(((q[:1] @ T0.T + q[1:] @ T0.T) / 2.0)[0], types)

    def r14(q):
        return diag.order(s3m.rrf(r12b(q), r13(q), types, 60), types)
    run("siglip2", enc_sig, {"B13": r12b, "B14": r13, "B15": r14})
    n_sig = sum(p.numel() for p in e.model.parameters())
    for b in ("B13", "B14", "B15"):
        out["methods"][b].update(n_params=n_sig, encoder_identity={k: v for k, v in e.identity().items() if k != "texts_truncated"})
    out["offline"] = {"dinov2_reference_vectors": {"n": int(G.shape[0]), "note": "built with the FineG KB (fineg_kb_v1); encoding time not recorded"},
                      "siglip2_rotated_reference_vectors": {"shape": rinfo.get("shape"), "encode_s": rinfo.get("encode_s"), "cache": rinfo.get("cache_hit")},
                      "siglip2_type_text_vectors": {"shape": tinfo.get("shape"), "encode_s": tinfo.get("encode_s"), "cache": tinfo.get("cache_hit")},
                      "note": "one-off, query independent; the R14 ranking (B15) runs R12b and R13 and fuses them, so its ranking time includes both"}
    path = resolve_path(amend["retrieval"]["timing"]) if not a.limit else resolve_path(amend["retrieval"]["timing"]).with_name("timing_limited.json")
    write_json(path, out)
    for b, m in out["methods"].items():
        print(b, {k: m[k] for k in ("online_ms_per_pair", "peak_accelerator_memory_mb", "top1_agrees_with_frozen", "ranking_agrees_with_frozen")})
    print(f"wrote {rel_to_bench(path)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["rank", "timing"])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--amendment", default=AMENDMENT)
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--limit", type=int, help="time only the first N test pairs (interface check; written to timing_limited.json)")
    a = ap.parse_args()
    proto, amend = load_yaml(resolve_path(a.protocol)), load_yaml(resolve_path(a.amendment))
    return rank(a, proto, amend) if a.mode == "rank" else timing(a, proto, amend)


if __name__ == "__main__":
    sys.exit(main())
