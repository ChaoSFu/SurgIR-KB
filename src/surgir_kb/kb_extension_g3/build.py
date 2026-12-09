"""KB-E5: build kb_v1_extended_g3 = frozen base (KB v1 / FineG KB v1, referenced by hash, never copied or rewritten)
+ G3 extension overlay (SurgIR_Bench/knowledge/kb_v1_extended_g3/).

Formal (index) types: G3 types with >= 1 eligible whole-instrument reference AND a type card from an allowed source.
Every other target type keeps its coverage status (TEXT_ONLY, IMAGE_ONLY, PARTIAL, AMBIGUOUS, PERMISSION_BLOCKED,
MISSING) and stays out of the index: the frozen R14 has no designed missing-modality behaviour, so no type enters the
fused space with one channel only.

Frozen rules reused without change: FineG representative selection (k-means++ K=5, seed 42, DINOv2 KB v1 encoder),
R12b reference rotations 0/90/180/270 (stage2.rotate, rot_lossless_v1), SigLIP2 google/siglip2-base-patch16-384 at the
pinned revision with local files only, R13 type_text_v1 templates (lowercased by the encoder), mean text vector per type.
Extension features live in the extension folder; the frozen base caches are only read (cache isolation).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, utc_now, write_jsonl
from . import BENCH, CONFIG_DIR, DATA_DIR

OUT = BENCH / "knowledge" / "kb_v1_extended_g3"
VERSION = "kb_v1_extended_g3_v1"
BASE_FINEG = BENCH / "knowledge" / "fineg_kb_v1"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _bench():
    src = str(BENCH / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import surgir_bench.retrieval.frozen_r14 as F  # noqa: E402
    from surgir_bench.retrieval import stage2, type_text  # noqa: E402
    from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402
    return F, stage2, type_text, make_encoder


def base_identity() -> dict:
    """What the extension is built on; the loader refuses an extension whose base differs."""
    from ..kb_v2.registry import kb_v1_hash
    man = json.loads((BASE_FINEG / "fineg_kb_manifest.json").read_text())
    files = {n: sha256_file(BASE_FINEG / n) for n in ("representatives.jsonl", "vectors.npy", "descriptions.jsonl")}
    if files != man["files"]:
        raise SystemExit("fineg_kb_v1 files differ from its manifest - the frozen base is not intact")
    return {"kb_v1_hash": kb_v1_hash(), "fineg_kb_v1": {"content_hash": man["content_hash"], "files": files, "n_types": man["counts"]["types_with_representatives"],
                                                       "n_representatives": man["counts"]["representative_images"]},
            "kb_v1_cards_sha256": sha256_file(PROJECT_ROOT / "data" / "knowledge_cards" / "instrument_type_cards.jsonl"),
            "kb_v1_name_dictionary_sha256": sha256_file(PROJECT_ROOT / "data" / "text_knowledge" / "name_dictionary.jsonl")}


PENDING_SYSTEM_SOURCE = (("AO_", "G3-S04"), ("Synthes_", "G3-S04"), ("VA_Clavicle", "G3-S04"), ("Trimed_", "G3-S06"),
                         ("Centerpiece_", "G3-S07"), ("Hoffman_", "G3-S08"))


def pending_sources(raw_paths: list[str]) -> list[str]:
    """Manufacturer documents that would describe the type, read from the HOSPI system folder names (no image is used)."""
    out = set()
    for p in raw_paths:
        parts = p.split("/")
        system = parts[1] if len(parts) > 1 else ""
        for prefix, sid in PENDING_SYSTEM_SOURCE:
            if system.startswith(prefix):
                out.add(sid)
    return sorted(out)


def coverage_status(n_eligible: int, card: dict | None, has_attr: bool, n_images_any: int, only_identity_review: bool,
                    pending: list[str]) -> str:
    """Task section 20, decided in this order."""
    has_card = bool(card and card.get("product_ids"))
    if only_identity_review and not n_eligible:
        return "AMBIGUOUS"
    if n_eligible and has_card and has_attr:
        return "FULL"
    if n_eligible:
        return "IMAGE_ONLY"
    if has_card and has_attr and not n_images_any:
        return "TEXT_ONLY"
    if has_card:
        return "PARTIAL"
    if pending:
        return "PERMISSION_BLOCKED"
    return "MISSING"


def build(device: str = "auto", out: Path = OUT, encode: bool = True) -> dict:
    from .sources import load_registry
    from .visual import dinov2_vectors, eligible, reference_records, representatives
    F, stage2, type_text, make_encoder = _bench()
    base = base_identity()
    reg = load_registry()
    defs = {t["id"]: t for t in load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")["types"]}
    targets = [r for r in read_jsonl(PROJECT_ROOT / "data" / "manifests" / "g3_target_types.jsonl") if r["eligible_for_g3"]]
    norm = read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl")
    cards = {c["instrument_type_id"]: c for c in read_jsonl(DATA_DIR / "semantic" / "g3_type_cards.jsonl")}
    names = {d["instrument_type_id"]: d for d in read_jsonl(DATA_DIR / "semantic" / "name_dictionary_g3.jsonl")}
    from .sources import g3_config
    refs = reference_records(g3_config(), norm, reg)
    leak_confirmed = {r["image_sha256"] for r in read_jsonl(DATA_DIR / "review" / "leakage_decisions.jsonl") if r.get("decision") == "confirmed_leakage"}
    identity_ok = {r["product_id"] for r in read_jsonl(DATA_DIR / "review" / "identity_decisions.jsonl") if r.get("decision") == "confirmed"}
    for r in refs:
        r["identity_confirmed"] = bool(set(r["product_ids"]) & identity_ok)
        ok, why = eligible(r, leak_confirmed)
        r["eligible_main_pool"], r["eligibility_reason"] = ok, why
    write_jsonl(DATA_DIR / "visual" / "reference_records.jsonl", refs)
    any_imgs = Counter(r["canonical_type_id"] for r in refs if r["canonical_type_id"])
    elig = defaultdict(list)
    for r in refs:
        if r["eligible_main_pool"]:
            elig[r["canonical_type_id"]].append(r)
    supp_types = {x["g3_type_id"] for x in read_jsonl(DATA_DIR / "semantic" / "supplemental_attributes_g3.jsonl")}
    by_type_prod = defaultdict(list)
    for n in norm:
        by_type_prod[n["g3_type_id"]].append(n)
    status, detail = {}, {}
    for t in targets:
        tid = t["proposed_type_id"]
        c = cards.get(tid)
        has_attr = bool(c and (c["common_attributes"] or c["variable_attributes"] or c.get("product_level_attributes"))) or tid in supp_types
        prods = by_type_prod.get(tid, [])
        only_rev = bool(prods) and all(p["type_mapping"]["status"] == "identity_review" for p in prods) and \
            not any(p["product_id"] in identity_ok for p in prods)
        pend = pending_sources(t["raw_hospi_labels"])
        status[tid] = coverage_status(len(elig.get(tid, [])), c, has_attr, any_imgs.get(tid, 0), only_rev, pend)
        detail[tid] = {"n_products": len(prods), "n_images_downloaded": any_imgs.get(tid, 0), "n_eligible_images": len(elig.get(tid, [])),
                       "has_attribute_knowledge": has_attr, "pending_sources": pend, "only_identity_review_products": only_rev}
    write_jsonl(DATA_DIR / "visual" / "coverage_detail.jsonl", [{"type_id": k, "status": status[k], **v} for k, v in sorted(detail.items())])
    formal = sorted(t for t, s in status.items() if s in ("FULL", "IMAGE_ONLY"))
    res0 = {"status": status, "detail": detail, "formal_types": formal}
    out.mkdir(parents=True, exist_ok=True)
    ext = out / "extension"
    (ext / "images").mkdir(parents=True, exist_ok=True)
    pool = [r for t in formal for r in sorted(elig[t], key=lambda r: r["image_id"])]
    res = {**res0, "n_pool": len(pool)}
    if not encode or not pool:
        return res
    # ---------------------------------------------------------------- DINOv2 + representatives (FineG rule)
    G_all, dinfo = dinov2_vectors([r["local_path"] for r in pool])
    reps = representatives(pool, G_all, k=5, seed=42)
    rep_rows, rep_vecs = [], []
    idx = {r["image_id"]: i for i, r in enumerate(pool)}
    by_id = {r["image_id"]: r for r in pool}
    for rp in sorted(reps, key=lambda x: (x["type_id"], x["rank_in_type"])):
        r = by_id[rp["image_id"]]
        ext_name = Path(r["local_path"]).suffix
        fn = f"images/{r['image_id'].replace(':', '_')}{ext_name}"
        shutil.copyfile(PROJECT_ROOT / r["local_path"], ext / fn)
        rep_rows.append({"type_id": rp["type_id"], "image_id": r["image_id"], "rank_in_type": rp["rank_in_type"], "cluster": rp.get("cluster"),
                         "cluster_size": rp.get("cluster_size"), "dist_to_centre": rp.get("dist_to_centre"), "n_type_images": rp.get("n_type_images"),
                         "modality": rp.get("modality"), "source_type": r["extraction_method"], "product_ids": r["product_ids"],
                         "source_id": r["source_id"], "kb_local_path": r["local_path"], "file": fn, "sha256": r["image_sha256"]})
        rep_vecs.append(G_all[idx[r["image_id"]]])
    write_jsonl(ext / "representatives.jsonl", rep_rows)
    np.save(ext / "vectors.npy", np.stack(rep_vecs).astype(np.float32))
    # ---------------------------------------------------------------- type cards / names of the formal types (R13 schema)
    ext_cards = [cards[t] for t in formal]
    ext_names = [names[t] for t in formal]
    write_jsonl(ext / "type_cards.jsonl", ext_cards)
    write_jsonl(ext / "name_dictionary.jsonl", ext_names)
    # ---------------------------------------------------------------- SigLIP2 (frozen settings) for the extension only
    sig, angles, enc_key = F.siglip2_config()
    e = make_encoder("siglip2", {**sig, "device": device})
    e.load()
    from PIL import Image
    ims = []
    for r in rep_rows:
        with Image.open(ext / r["file"]) as im:
            im.load()
            im = im.copy()
        ims += [stage2.rotate(im, a) for a in angles]
    Rx = e.encode_images(ims)
    texts, tcov = type_text.build(ext_cards, ext_names, formal)
    flat = [(t, x["text"]) for t in formal for x in texts.get(t, [])]
    Ex = e.encode_texts([s for _, s in flat])
    (ext / "siglip2").mkdir(exist_ok=True)
    np.savez(ext / "siglip2" / "refs_x_angles.npz", V=Rx.astype(np.float32))
    np.savez(ext / "siglip2" / "type_texts.npz", V=Ex.astype(np.float32))
    write_jsonl(ext / "siglip2" / "type_texts.jsonl", [{"type_id": t, "text": s} for t, s in flat])
    sig_id = {k: v for k, v in e.identity().items() if k != "texts_truncated"} | {"texts_truncated": e.truncated}
    # ---------------------------------------------------------------- modules (one frozen type registry for all four)
    mod = out / "modules"
    mod.mkdir(exist_ok=True)
    reg_rows = [{"type_id": t, "canonical_name": defs[t]["canonical_name"], "benchmark_l1": defs[t]["benchmark_l1"],
                 "l2": defs[t]["canonical_name"], "kb_family": defs[t]["kb_family"], "coverage_status": status[t]} for t in sorted(status)]
    write_jsonl(mod / "g3_type_registry.jsonl", reg_rows)
    write_jsonl(mod / "g3_names.jsonl", [{k: r[k] for k in ("type_id", "canonical_name", "benchmark_l1", "l2")} for r in reg_rows])
    write_jsonl(mod / "g3_visual.jsonl", [{"type_id": r["canonical_type_id"], "image_id": r["image_id"], "product_ids": r["product_ids"],
                                           "source_id": r["source_id"], "source_url": r["source_url"], "image_sha256": r["image_sha256"],
                                           "local_path": r["local_path"], "image_type": r["image_type"], "object_scope": r["object_scope"]}
                                          for r in pool])
    np.save(mod / "g3_visual_dinov2.npy", G_all.astype(np.float32))
    write_jsonl(mod / "g3_semantic.jsonl", [{"type_id": t, "canonical_name": cards[t]["canonical_name"], "verified_aliases": names[t]["verified_aliases"],
                                             "family": cards[t]["family"], "family_name": cards[t]["family_name"],
                                             "common_attributes": cards[t]["common_attributes"], "variable_attributes": cards[t]["variable_attributes"],
                                             "sources": cards[t]["sources"]} for t in sorted(status) if t in cards and cards[t]["product_ids"]])
    # ---------------------------------------------------------------- manifest + checksums
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("kb_extension_manifest.json", "kb_extension_checksums.json"))
    checks = {str(p.relative_to(out)): sha256_file(p) for p in files}
    (out / "kb_extension_checksums.json").write_text(json.dumps(checks, indent=1, sort_keys=True) + "\n")
    content = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(checks.items())).encode()).hexdigest()
    man = {"version": VERSION, "created_at": utc_now(), "status": "built_pending_owner_review",
           "base": base, "base_rule": "the base is referenced by hash and never copied or rewritten; the loader refuses another base",
           "formal_types": formal, "n_formal_types": len(formal), "n_representatives": len(rep_rows), "n_main_pool_images": len(pool),
           "coverage_status": status, "coverage_counts": dict(Counter(status.values())),
           "encoders": {"dinov2": dinfo, "siglip2": sig_id, "angles": angles, "rotation_version": stage2.ROT_VERSION,
                        "type_text_version": type_text.TEXT_VERSION, "type_text_coverage": tcov},
           "rules": {"representatives": "FineG k-means++ K=5 seed 42 on DINOv2 KB v1 vectors (photo + illustration)",
                     "r12b": "per-type max over references x rotations (unchanged)", "r13": "type_text_v1, mean of normalised text vectors (unchanged)",
                     "r14": "RRF k=60 (unchanged)"},
           "content_hash": content, "n_files": len(checks),
           "rights": "manufacturer images/text: copyright, local non-commercial research use only - never publish"}
    (out / "kb_extension_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    res.update(manifest=man)
    return res
