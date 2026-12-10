#!/usr/bin/env python3
"""HOSPI G3 benchmark (docs/hospi_g3_benchmark_protocol.md): the retrieval methods run on the Mac.

  python scripts/run_hospi_g3_retrieval.py prepare           # label-free inference manifest of the 5,531 frozen test images
  python scripts/run_hospi_g3_retrieval.py run [--device auto]

  B12 DINOv2 retrieval   R2 over FineG KB v1 + 57 G3 references (112 types)
  B13 SigLIP2 I2I        R12b, HOSPI single-view protocol, rotated references
  B14 SigLIP2 I2T        R13, base type texts frozen, G3 types from g3_llm_clean_v1
  B15 SurgIR-R           R14 = RRF(k=60) of B13 and B14
  B21 / B22              R14 / R13 with g3_rules_clean_v1 texts for the G3 types
  B18 Name + Alias RRF   Phase 8 F-T02: RRF(B13, names + verified aliases, R13 mean rule)
  B19 A07                Phase 8 A07: names + discriminative-attribute texts, top-3 similarity mean
  B20 F-A07              RRF(B13, B19)
Base-type texts of B18 / B19 are built exactly as in Phase 8 (KB v1 cards, name dictionary, KB v3 qwen4-max pool). G3 types
use the same rules on g3_llm_clean_v1 (pool = their R13 visual attributes; discriminative attributes only among G3 types of
the same KB family; a type without one keeps its name texts). Ground truth is never read: the runner reads only the
label-free manifest written by `prepare` (sample id, path, size, sha256); every image is checked against its sha256.
Outputs (git-ignored): retrieval/hospi_g3/<method>/rankings.jsonl + manifest.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.dataset import hospi  # noqa: E402
from surgir_bench.knowledge_utilization import arms as A  # noqa: E402
from surgir_bench.knowledge_utilization import knowledge as K  # noqa: E402
from surgir_bench.knowledge_utilization import scoring as S  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402
from surgir_bench.retrieval.kb_extension import load_extension, merge  # noqa: E402
from surgir_bench.retrieval.type_text import VISUAL_ATTRIBUTES  # noqa: E402
from surgir_bench.retrieval.visual import kb_encoder  # noqa: E402

OUT = "retrieval/hospi_g3"
INPUTS = "retrieval/hospi_g3/inputs"
EXT = {"llm": "knowledge/g3_llm_clean_v1", "rules": "knowledge/g3_rules_clean_v1"}
LOADER = "pil_open_load_rgb_no_exif_transpose_v1"
KB_V3_QWEN = "data/kb_v3/releases/kb_v3_qwen4max"             # Phase 8 pool source (K05 release, kb_v3.0+0c5b2297ba6c)


def prepare() -> dict:
    """Label-free inference manifest (the only file inference reads) from the frozen pool minus the amendment."""
    pool = read_jsonl(BENCH / "data" / "manifests" / "hospi_g3_pool.jsonl")
    am = read_json(BENCH / "configs" / "hospi_external" / "amendment_g3_single_instrument.json")
    drop = {x["sample_id"] for x in am["excluded"]}
    rows = sorted((r for r in pool if r["sample_id"] not in drop), key=lambda r: r["sample_id"])
    inf = [{"sample_id": r["sample_id"], "image_path": r["image_path"], "query_view_count": 1, "width": r["width"], "height": r["height"],
            "image_sha256": r["image_sha256"]} for r in rows]
    out = resolve_path(INPUTS)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "hospi_g3_inference.jsonl", inf)
    m = {"created_at": utc_now(), "n": len(inf), "label_free_fields": list(hospi.INFERENCE_FIELDS),
         "amendment_sha256": sha256_file(BENCH / "configs" / "hospi_external" / "amendment_g3_single_instrument.json"),
         "inference_sha256": sha256_file(out / "hospi_g3_inference.jsonl")}
    write_json(out / "inference_manifest.json", m)
    # smoke set: 8 G3 representative images (manufacturer references, never test images)
    from PIL import Image
    reps = read_jsonl(resolve_path(EXT["llm"]) / "extension" / "representatives.jsonl")[::7][:8]
    smk = []
    for r in reps:
        with Image.open(resolve_path(EXT["llm"]) / "extension" / r["file"]) as im:
            w, h = im.size
        smk.append({"sample_id": f"smoke-{r['image_id'].split(':')[-1]}", "image_path": r["file"], "query_view_count": 1, "width": w, "height": h,
                    "image_sha256": sha256_file(resolve_path(EXT["llm"]) / "extension" / r["file"])})
    write_jsonl(out / "smoke_inference.jsonl", smk)
    write_json(out / "smoke_manifest.json", {"n": len(smk), "inference_sha256": sha256_file(out / "smoke_inference.jsonl"),
                                             "dataset_root": EXT["llm"] + "/extension", "what": "G3 reference images, not test images"})
    return m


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


def g3_pool(cards: dict) -> dict:
    """Phase 8 pool shape from the clean G3 cards (R13 visual attributes only; values <= 3 by support)."""
    out = {}
    for t, c in cards.items():
        p = {}
        for a in c.get("common_attributes") or []:
            if a["attribute"] in VISUAL_ATTRIBUTES:
                v = [str(a["value"]).replace("_", " ")]
                p[a["attribute"]] = {"kind": "global_morphology", "granularity": "macro", "values": v, "present_values": v}
        for a in c.get("variable_attributes") or []:
            if a["attribute"] in VISUAL_ATTRIBUTES and a.get("values"):
                v = [str(k).replace("_", " ") for k, _ in sorted(a["values"].items(), key=lambda kv: (-kv[1], kv[0]))][:3]
                p[a["attribute"]] = {"kind": "global_morphology", "granularity": "macro", "values": v, "present_values": v}
        if p:
            out[t] = p
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prepare", "run"])
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT", "Hospitools_Dataset_DSLR"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="8 G3 reference images (no test image), output retrieval/hospi_g3_smoke")
    a = ap.parse_args()
    if a.mode == "prepare":
        print(prepare())
        return 0
    inp = resolve_path(INPUTS)
    fn, mfn = ("smoke_inference.jsonl", "smoke_manifest.json") if a.smoke else ("hospi_g3_inference.jsonl", "inference_manifest.json")
    man_in = read_json(inp / mfn)
    if sha256_file(inp / fn) != man_in["inference_sha256"]:
        raise SystemExit("inference manifest changed after prepare")
    rows = read_jsonl(inp / fn)
    if a.smoke:
        a.dataset_root = man_in["dataset_root"]
    if any(set(r) != set(hospi.INFERENCE_FIELDS) for r in rows):
        raise SystemExit("the inference manifest carries fields outside the label-free list")
    ids = [r["sample_id"] for r in rows]
    root = resolve_path(a.dataset_root)
    kb = resolve_path(a.kb_root)
    out = resolve_path(OUT + ("_smoke" if a.smoke else ""))
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v3.fusion import COMPATIBLE_V3
    t_start = time.perf_counter()
    Aset = F.load_assets(kb, own_cache=out / "_cache")
    X = {k: load_extension(resolve_path(p)) for k, p in EXT.items()}
    M = {k: merge(Aset, x) for k, x in X.items()}
    types, ref_types, angles = M["llm"]["types"], M["llm"]["ref_types"], Aset["angles"]
    imgs_key = sha256_text("\n".join(f"{r['sample_id']}\t{r['image_sha256']}" for r in rows))
    import torch
    from surgir_bench.retrieval.encoders import _device
    device = _device(torch, a.device)
    sig, _, _ = F.siglip2_config()
    enc = make_encoder("siglip2", {**sig, "device": device})
    enc.load()

    def encode_siglip2():
        vs = []
        for i in range(0, len(rows), a.batch):
            vs.append(enc.encode_images(load_images(root, rows[i:i + a.batch])))
            print(f"  SigLIP2 {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
        return np.concatenate(vs), {"what": "HOSPI G3 queries, SigLIP2", "n": len(rows), "device": device}

    def encode_dinov2():
        e2, combine, _ = kb_encoder(kb, Aset["fkb"].manifest["encoder"], device)
        vs = []
        for i in range(0, len(rows), a.batch):
            cls, patch = e2.encode(load_images(root, rows[i:i + a.batch]))
            vs.append(combine(cls, patch))
            print(f"  DINOv2 {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
        return np.concatenate(vs), {"what": "HOSPI G3 queries, DINOv2", "n": len(rows), "device": device}

    t0 = time.perf_counter()
    qs, qs_info = Aset["cache"].get("siglip2_hospi_g3_q", {**Aset["enc_key"], "images": imgs_key, "loader": LOADER}, encode_siglip2)
    qd, qd_info = Aset["cache"].get("dinov2_hospi_g3_q", {"encoder": Aset["fkb"].manifest["encoder"], "images": imgs_key, "loader": LOADER}, encode_dinov2)
    t_enc = time.perf_counter() - t0
    # ---------------------------------------------------------------- frozen retrieval rules over the extended KB
    t1 = time.perf_counter()
    res = {"B12": diag.rankings(views.r2_scores([qd], M["llm"]["G"], ref_types, types), types, ids),
           "B13": diag.rankings(views.r12b_scores([qs], [views.HOSPI_VIEW_PROTOCOL], M["llm"]["R"], angles, ref_types, types), types, ids),
           "B14": diag.rankings(views.r13_scores([qs], M["llm"]["T0"]), types, ids),
           "B22": diag.rankings(views.r13_scores([qs], M["rules"]["T0"]), types, ids)}
    res["B15"] = views.r14_rows(res["B13"], res["B14"], types)
    res["B21"] = views.r14_rows(res["B13"], res["B22"], types)
    # ---------------------------------------------------------------- Phase 8 arms (B18 / B19 / B20)
    cards = {c["instrument_type_id"].replace("type.", "type:", 1): c for c in read_jsonl(kb / F.CARDS)}
    aliases = {d["instrument_type_id"].replace("type.", "type:", 1): d.get("verified_aliases") or [] for d in read_jsonl(kb / F.NAMES)}
    base = list(Aset["types"])
    pool_b, _ = K.pool_8b(read_jsonl(kb / KB_V3_QWEN / "claims.jsonl"), base)
    disc_b, disc_b_log = K.discriminative(pool_b, cards, base, COMPATIBLE_V3)
    g3_cards = {c["instrument_type_id"]: c for c in X["llm"]["cards"]}
    g3_alias = {d["instrument_type_id"]: d.get("verified_aliases") or [] for d in X["llm"]["names"]}
    g3_types = sorted(g3_cards)
    pool_g, disc_g_log = g3_pool(g3_cards), None
    disc_g, disc_g_log = K.discriminative(pool_g, g3_cards, g3_types, COMPATIBLE_V3)
    tok = enc.processor.tokenizer
    ntok = lambda s: len(tok(s.lower(), padding=False, truncation=False)["input_ids"])  # noqa: E731
    t02 = {**A.visual_selection_arms(base, cards, aliases, pool_b, disc_b)["T02"], **A.visual_selection_arms(g3_types, g3_cards, g3_alias, pool_g, disc_g)["T02"]}
    a07 = {**A.representation_arms(base, cards, aliases, pool_b, disc_b, ntok)[0]["A07"]["texts"],
           **A.representation_arms(g3_types, g3_cards, g3_alias, pool_g, disc_g, ntok)[0]["A07"]["texts"]}
    text_arms = {"T02": {"agg": "mean_embedding", "texts": t02}, "A07": {"agg": "sim_top3", "texts": a07}}
    uniq = sorted({s.lower() for arm in text_arms.values() for v in arm["texts"].values() for s in v})
    EM, einfo = Aset["cache"].get("siglip2_g3_phase8_texts", {**Aset["enc_key"], "texts": sha256_text("\n".join(uniq)), "text_preprocess": enc.TEXT_PREPROCESS},
                                  lambda: (enc.encode_texts(uniq), {"what": "B18 / B19 texts (distinct, lower-cased)", "n": len(uniq)}))
    E = dict(zip(uniq, EM))
    tr = {k: diag.rankings(S.text_scores([qs], E, types, arm), types, ids) for k, arm in text_arms.items()}
    res["B19"] = tr["A07"]
    res["B18"] = views.r14_rows(res["B13"], tr["T02"], types)          # RRF k=60 of R12b and the text arm (Phase 8 F-*)
    res["B20"] = views.r14_rows(res["B13"], tr["A07"], types)
    t_rank = time.perf_counter() - t1
    for m, rs in res.items():
        if any(len(r["ranking"]) != len(types) for r in rs):
            raise SystemExit(f"{m}: a ranking does not cover all {len(types)} types")
        (out / m).mkdir(parents=True, exist_ok=True)
        write_jsonl(out / m / "rankings.jsonl", rs)
    fallback = [t for t in g3_types if t not in disc_g]
    write_json(out / "manifest.json", {
        "created_at": utc_now(), "protocol": {"path": "docs/hospi_g3_benchmark_protocol.md", "sha256": sha256_file(BENCH / "docs" / "hospi_g3_benchmark_protocol.md")},
        "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False, "vlm_calls": 0,
        "inference_manifest": man_in, "image_loader": LOADER, "query_views": 1, "hospi_view_protocol": views.HOSPI_VIEW_PROTOCOL,
        "type_space": len(types), "rrf_k": views.RRF_K, "assets": {k: m_["identity"] for k, m_ in M.items()},
        "knowledge": {"llm_clean": X["llm"]["manifest"]["content_hash"], "rules_clean": X["rules"]["manifest"]["content_hash"],
                      "kb_v3_pool": KB_V3_QWEN, "texts_sha256": sha256_text("\n".join(uniq)), "n_texts": len(uniq)},
        "phase8_arms": {"base_discriminative": disc_b_log, "g3_discriminative": disc_g_log,
                        "g3_types_without_discriminative_attribute": fallback, "g3_fallback_ratio": round(len(fallback) / len(g3_types), 3)},
        "query_features": {"siglip2": {k: qs_info.get(k) for k in ("cache_hit", "key", "shape", "device")},
                           "dinov2": {k: qd_info.get(k) for k in ("cache_hit", "key", "shape", "device")}},
        "timing": {"device": device, "encode_s_total": round(t_enc, 2), "rank_ms_per_image_all_methods": round(1000 * t_rank / len(ids), 3),
                   "total_s": round(time.perf_counter() - t_start, 1)},
        "methods": {m: {"sha256": sha256_file(out / m / "rankings.jsonl")} for m in res}})
    print(f"{len(ids)} images, {len(res)} methods over {len(types)} types -> {rel_to_bench(out)}; G3 A07 fallback {len(fallback)}/{len(g3_types)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
