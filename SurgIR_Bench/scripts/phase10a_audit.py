#!/usr/bin/env python3
"""Phase 10A stage 10A.0 / 10A.1: repository, frozen-asset and SigLIP2 encoder audit (no GT, no accuracy).

  python scripts/phase10a_audit.py [--dataset-root FGVC12_CVPR2025_Datasets]

* frozen fingerprints: KB v1, FineG KB v1, R12b reference cache, R13 text cache, dev_v2 list, questions, Phase 8 rankings;
* frozen R12b / R13 / R14 recomputed from the frozen caches and compared with the frozen dev rankings (124 records);
* encoder: checkpoint, weights sha256, processor, vision tower, spatial tokens (count, order, special / padding tokens),
  global-feature consistency of the new patch path (8 references x 4 rotations, 4 dev records) and its ranking effect;
* high resolution: position-embedding interpolation, dynamic grid, pooling at the pre-registered size.
Writes retrieval/phase10a_dev_v2/audit/audit.json (local).
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_json, read_jsonl, resolve_path, sha256_file, utc_now,  # noqa: E402
                                 write_json)
from surgir_bench.local_visual_matching import VERSION  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder, sha256_path, weights_file  # noqa: E402
from surgir_bench.retrieval import diag, stage2, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402

FROZEN = "retrieval/diag_dev_v2"
PHASE8 = "retrieval/phase8_dev_v2"
HIGH_RES = 768
EXPECTED = {"kb_v1": "7ffc2306", "fineg_kb_v1": "51316b15", "r12b_reference_cache": "9b91aa0b", "r13_text_cache": "bde838c0",
            "dev_v2_list": "f0d98ddb"}
PHASE8_ARMS = ("R12b", "R13", "R14", "K00", "F-T02", "F-A07")


def frozen_rankings(assets, ids, qsha):
    cache = F.FeatureCache(None, [resolve_path(FROZEN) / "_cache" / "stage3"])
    sig = assets["siglip2_cfg"]
    Q = {v: cache.get(f"siglip2_q_{v}", {"encoder": "siglip2", "cfg": sig, "ids": ids, "q": qsha, "view": v})[0] for v in IN.VIEWS}
    protos = [views.UFG_VIEW_PROTOCOL[v] for v in IN.VIEWS]
    Qs = [Q[v] for v in IN.VIEWS]
    s12 = views.r12b_scores(Qs, protos, assets["R"], assets["angles"], assets["ref_types"], assets["types"])
    r12 = diag.rankings(s12, assets["types"], ids)
    r13 = diag.rankings(views.r13_scores(Qs, assets["T0"]), assets["types"], ids)
    return Q, r12, r13, views.r14_rows(r12, r13, assets["types"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--out", default="retrieval/phase10a_dev_v2/audit")
    a = ap.parse_args()
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kb = resolve_path(a.kb_root)
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    sl_path = resolve_path(a.sample_list)
    ids, sl = IN.dev_ids(sl_path)
    bench = resolve_path(a.benchmark_root)
    qsha = read_json(bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    res = {"stage": "phase10a_audit", "version": VERSION, "created_at": utc_now(), "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0}
    g = git_info()
    res["git"] = {k: v for k, v in g.items() if k != "dirty_files"}
    wt = subprocess.run(["git", "worktree", "list"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout
    res["worktrees"] = [" ".join(x.split()[1:]) for x in wt.splitlines()]          # branch / commit only, no local paths
    res["platform"] = {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version()}

    # ------------------------------------------------------------------ frozen fingerprints
    h0 = kb_v1_hash(kb / "data")
    assets = F.load_assets(kb, own_cache=None)
    rf = resolve_path(FROZEN) / "_cache" / "stage3"
    rkey, tkey = assets["identity"]["reference_features"]["key"], assets["identity"]["type_text_features"]["key"]
    fp = {"kb_v1": h0, "fineg_kb_v1": assets["identity"]["fineg_kb"],
          "r12b_reference_cache": {"key": rkey, "npz_sha256": sha256_file(rf / f"siglip2_refs_{rkey}.npz"), "shape": list(assets["R"].shape)},
          "r13_text_cache": {"key": tkey, "npz_sha256": sha256_file(rf / f"siglip2_texts_{tkey}.npz"), "type_vectors": list(assets["T0"].shape)},
          "dev_v2_list": {"sha256": sha256_file(sl_path), "n": len(ids), "name": sl["name"]}, "questions_sha256": qsha,
          "n_reference_images": len(assets["ref_types"]), "n_types": len(assets["types"]), "angles": assets["angles"],
          "reference_modality": {m: sum(r.get("modality") == m for r in assets["fkb"].reps) for m in ("photo", "illustration")}}
    p8 = read_json(resolve_path(PHASE8) / "manifest.json")
    fp["phase8_rankings"] = {m: {"sha256": sha256_file(resolve_path(PHASE8) / "rankings" / f"{m}.jsonl"), "manifest": p8["rankings"][m]}
                             for m in PHASE8_ARMS}
    checks = {"kb_v1_prefix": h0["sha256"].startswith(EXPECTED["kb_v1"]),
              "fineg_kb_v1_prefix": assets["identity"]["fineg_kb"]["content_hash"].startswith(EXPECTED["fineg_kb_v1"]),
              "r12b_reference_cache_prefix": rkey.startswith(EXPECTED["r12b_reference_cache"]),
              "r13_text_cache_prefix": tkey.startswith(EXPECTED["r13_text_cache"]),
              "dev_v2_list_prefix": fp["dev_v2_list"]["sha256"].startswith(EXPECTED["dev_v2_list"]),
              "phase8_sample_list_same": p8["sample_list"]["sha256"] == fp["dev_v2_list"]["sha256"],
              "phase8_rankings_match_manifest": all(v["sha256"] == v["manifest"] for v in fp["phase8_rankings"].values()),
              "phase8_checks_passed": all(p8["checks"].values()) and p8["kb_v1_hash"]["unchanged"]}

    # ------------------------------------------------------------------ frozen reproduction
    Qf, r12, r13, r14 = frozen_rankings(assets, ids, qsha)
    frozen = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(FROZEN) / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
    for m, rows in (("R12b", r12), ("R13", r13), ("R14", r14)):
        checks[f"{m}_reproduced_124"] = all(r["ranking"] == frozen[m][r["sample_id"]] for r in rows) and len(rows) == len(frozen[m]) == len(ids)
    p8r = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(PHASE8) / "rankings" / f"{m}.jsonl")} for m in ("R12b", "R13", "R14")}
    checks["phase8_frozen_copies_equal"] = all(p8r[m] == frozen[m] for m in p8r)

    # ------------------------------------------------------------------ encoder
    sig, angles, _ = F.siglip2_config()
    e = make_encoder("siglip2", sig).load()
    import torch
    pe = PatchEncoder(e)
    wf = weights_file(sig["model_id"], sig["model_revision"], sig.get("cache_dir"))
    vc = e.model.config.vision_config
    enc = {"identity": pe.identity(), "weights_file": wf.name if wf else None,
           "weights_sha256": sha256_path(wf) if wf else None, "snapshot_revision": wf.parent.name if wf else None,
           "vision_config": {k: getattr(vc, k) for k in ("image_size", "patch_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                                                          "vision_use_head") if hasattr(vc, k)},
           "has_visual_projection": hasattr(e.model, "visual_projection"),
           "pooling": "SiglipMultiheadAttentionPoolingHead (one learned probe attends over all patch tokens, then LayerNorm + MLP residual)",
           "global_feature": "pooler_output of the vision tower (get_image_features), L2-normalised in encoders.SigLIP2Encoder",
           "position_embedding": f"learned absolute, {vc.image_size // vc.patch_size} x {vc.image_size // vc.patch_size} grid, no class token",
           "transformers": __import__("transformers").__version__, "torch": torch.__version__, "device": str(e.dev)}
    fkb = assets["fkb"]
    ims = []
    for r in fkb.reps[:8]:
        im = IN.load_reference(fkb, r)
        ims += [stage2.rotate(im, ang) for ang in angles]
    t0 = time.perf_counter()
    o = pe.encode(ims)
    enc["native_encode_s_per_image_smoke"] = round((time.perf_counter() - t0) / len(ims), 4)
    tok = o["tokens"]
    enc["tokens"] = {"shape": list(tok.shape), "expected": [len(ims), pe.grid * pe.grid, vc.hidden_size],
                     "special_tokens": 0 if tok.shape[1] == pe.grid * pe.grid else tok.shape[1] - pe.grid * pe.grid,
                     "padding_tokens": 0, "padding_note": "processor: plain resize, no padding (do_pad absent), so every token covers image content",
                     "norms_after_l2": [round(float(np.linalg.norm(tok, axis=-1).min()), 6), round(float(np.linalg.norm(tok, axis=-1).max()), 6)]}
    # token order: perturb one patch of the input, only that token of the patch embedding changes (row-major)
    px = pe.pixel_values(ims[:1]).to(e.dev)
    with torch.no_grad():
        base = e.model.vision_model.embeddings.patch_embedding(px).flatten(2).transpose(1, 2)[0]
        i, j = 5, 17
        px2 = px.clone()
        px2[:, :, i * pe.patch:(i + 1) * pe.patch, j * pe.patch:(j + 1) * pe.patch] += 0.5
        pert = e.model.vision_model.embeddings.patch_embedding(px2).flatten(2).transpose(1, 2)[0]
    changed = torch.nonzero((pert - base).abs().amax(dim=1) > 1e-6).flatten().cpu().tolist()
    enc["token_order_check"] = {"perturbed_patch": [i, j], "changed_tokens": changed, "expected_token": i * pe.grid + j,
                                "row_major": changed == [i * pe.grid + j]}
    # global consistency: new patch path vs the frozen reference cache and the frozen query cache
    R16 = assets["R"][:len(ims)]
    d_ref = float(np.abs(o["pooled"] - R16).max())
    g_old = e.encode_images(ims)
    d_old = float(np.abs(g_old - R16).max())
    qidx = IN.query_index(bench / "questions.jsonl", ids[:4])
    qims = [IN.load_query_image(resolve_path(a.dataset_root), m) for m in qidx["images"]]
    oq = pe.encode(qims)
    Qtop_f, Qside_f = Qf["topCam"][:4], Qf["sideView"][:4]
    new_top = oq["pooled"][qidx["top_rows"]]
    new_side = oq["pooled"][qidx["side_rows"]]
    d_q = float(max(np.abs(new_top - Qtop_f).max(), np.abs(new_side - Qside_f).max()))
    protos = [views.UFG_VIEW_PROTOCOL[v] for v in IN.VIEWS]
    s_new = views.r12b_scores([new_top, new_side], protos, assets["R"], angles, assets["ref_types"], assets["types"])
    rk_new = diag.rankings(s_new, assets["types"], ids[:4])
    R_sub = assets["R"].copy()
    R_sub[:len(ims)] = o["pooled"]
    s_all = views.r12b_scores([Qf["topCam"], Qf["sideView"]], protos, R_sub, angles, assets["ref_types"], assets["types"])
    rk_all = diag.rankings(s_all, assets["types"], ids)
    r14_all = views.r14_rows(rk_all, r13, assets["types"])
    enc["global_consistency"] = {
        "reference_images": len(ims), "query_records": 4, "query_images": len(qims),
        "max_abs_diff_patch_path_vs_frozen_reference_cache": d_ref,
        "max_abs_diff_original_encode_images_vs_frozen_reference_cache": d_old,
        "max_abs_diff_patch_path_vs_frozen_query_cache": d_q,
        "r12b_rankings_4_records_with_patch_path_queries_equal": all(r["ranking"] == frozen["R12b"][r["sample_id"]] for r in rk_new),
        "r12b_rankings_124_records_with_patch_path_references_equal": all(r["ranking"] == frozen["R12b"][r["sample_id"]] for r in rk_all),
        "r14_rankings_124_records_with_patch_path_references_equal": all(r["ranking"] == frozen["R14"][r["sample_id"]] for r in r14_all),
        "note": "the original global path (encoders.SigLIP2Encoder.encode_images) is not modified and reproduces the frozen cache; the "
                "patch path is a separate call of the same vision tower (batch size 8 instead of 16)"}
    checks["original_global_path_bitwise"] = d_old == 0.0
    checks["patch_path_global_close"] = d_ref < 1e-5 and d_q < 1e-5
    checks["patch_path_rankings_unchanged"] = all(v for k, v in enc["global_consistency"].items() if k.endswith("_equal"))
    checks["token_order_row_major"] = enc["token_order_check"]["row_major"]

    # ------------------------------------------------------------------ high resolution
    hi = {"size": HIGH_RES}
    pe_i = PatchEncoder(e, pe.native)
    with torch.no_grad():
        px = pe.pixel_values(ims[:2]).to(e.dev)
        a_ = e.model.vision_model(pixel_values=px, interpolate_pos_encoding=False)
        b_ = e.model.vision_model(pixel_values=px, interpolate_pos_encoding=True)
    hi["interpolation_identity_at_native"] = float((a_.last_hidden_state - b_.last_hidden_state).abs().max())
    ph = PatchEncoder(e, HIGH_RES, batch_size=4)
    t0 = time.perf_counter()
    oh = ph.encode(ims[:8])
    hi["encode_s_per_image_smoke"] = round((time.perf_counter() - t0) / 8, 4)
    hi.update({"grid": ph.grid, "tokens": ph.grid ** 2, "token_shape": list(oh["tokens"].shape), "pooled_finite": bool(np.isfinite(oh["pooled"]).all()),
               "cos_global_high_vs_native": [round(float(x), 4) for x in (oh["pooled"] * o["pooled"][:8]).sum(1)],
               "position_embedding_interpolation": "supported (SiglipVisionEmbeddings.interpolate_pos_encoding, bicubic)",
               "dynamic_patch_grid": "supported (Conv2d patch embedding, stride = patch size)",
               "attention_mask": "not needed: square resize without padding, all tokens valid",
               "global_pooling": "MAP head attends over any token count",
               "trained_resolution": f"{pe.native} only - {HIGH_RES} is an untrained, interpolated resolution of the same checkpoint",
               "status": "FEASIBLE"})
    gb = 1 << 30
    n_refimg = len(assets["ref_types"]) * len(angles)
    hi["storage_estimate_GiB"] = {"native_reference_tokens_fp32": round(n_refimg * pe.grid ** 2 * vc.hidden_size * 4 / gb, 2),
                                  "high_reference_tokens_fp32": round(n_refimg * ph.grid ** 2 * vc.hidden_size * 4 / gb, 2)}
    enc["high_resolution"] = hi
    checks["high_resolution_feasible"] = hi["interpolation_identity_at_native"] == 0.0 and hi["pooled_finite"] and hi["tokens"] == (HIGH_RES // pe.patch) ** 2
    h1 = kb_v1_hash(kb / "data")
    checks["kb_v1_unchanged"] = h0 == h1
    res.update(fingerprints=fp, encoder=enc, checks=checks, kb_v1_hash={"before": h0, "after": h1})
    write_json(out / "audit.json", res)
    print({k: v for k, v in checks.items()})
    if not all(checks.values()):
        raise SystemExit("audit check failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
