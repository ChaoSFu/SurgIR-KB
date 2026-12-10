#!/usr/bin/env python3
"""HOSPI G3 benchmark: frozen inputs of the server methods (docs/hospi_g3_benchmark_protocol.md section 6).

  python scripts/hospi_g3_prepare.py build      # Mac, after the Mac rankings (retrieval/hospi_g3) exist
  python scripts/hospi_g3_prepare.py textkb [--text-index <Text KB 1.0 index folder>]   # Mac: B09 Text KB extension
  python scripts/hospi_g3_prepare.py aliases [--dataset-root Hospitools_Dataset_DSLR]   # any machine (server)

build writes data/hospi/g3/ (git-ignored; copy the folder to the server) and two knowledge extensions:
  benchmark_g3/              label-free single-image question set of the 5,531 frozen G3 test images (+ alias_map.jsonl)
  benchmark_g3_smoke/        smoke question set: 8 G3 reference images (manufacturer images, never a test image)
  hospi_g3.json, hospi_g3_smoke.json        sample lists
  candidates_hospi_g3/B15    B11 candidates: the Mac B15 (SurgIR-R, LLM Clean) rankings, unchanged order (top 5 used)
  fineg_hospi_g3/            B10 FineG retrieval (DINOv2 image-to-image, one view) over knowledge/fineg_kb_v1_g3
  g3_vocabulary.json         the 31 G3 types: canonical name, verified aliases, benchmark L1, indexed or not
  g3_inputs.json             hashes of every input and output
  knowledge/fineg_kb_v1_g3   FineG KB v1 (373 references, unchanged rows / vectors / descriptions) + the 57 G3 references,
                             their DINOv2 vectors and G3 descriptions by the frozen describe_type template (LLM Clean cards)
  knowledge/candidate_kb_v1_g3   candidate_kb_v1 (94 types, unchanged rows) + the 18 indexed G3 types
textkb writes knowledge/text_kb_g3 (release text_kb-1.0+g3_llm_clean_v1: release/ + index/bm25) for B09.
Ground truth is never read: the question sets hold sample ids and alias paths only.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now,  # noqa: E402
                                 write_json, write_jsonl)
from surgir_bench.hospi import phase3 as H  # noqa: E402
from surgir_bench.knowledge.fineg_kb import describe_type  # noqa: E402
from surgir_bench.retrieval.kb_extension import load_extension  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

CONFIG = "configs/hospi_external/benchmark_g3/g3.yaml"


def _content_hash(files: dict) -> str:
    return hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()


def protocol_info(cfg: dict) -> dict:
    p = resolve_path(cfg["protocol"].replace("SurgIR_Bench/", "", 1))
    return {"path": cfg["protocol"], "sha256": sha256_file(p)}


def g3_rows(cfg: dict) -> list[dict]:
    pool = read_jsonl(resolve_path("data/manifests/hospi_g3_pool.jsonl"))
    drop = {x["sample_id"] for x in read_json(resolve_path(cfg["inputs"]["amendment"]))["excluded"]}
    rows = sorted((r for r in pool if r["sample_id"] not in drop), key=lambda r: r["sample_id"])
    if len(rows) != int(cfg["inputs"]["expected"]):
        raise SystemExit(f"G3 test images: {len(rows)}, frozen {cfg['inputs']['expected']}")
    return rows


def relabel(bman_path: Path, benchmark_id: str, dataset: str) -> dict:
    m = read_json(bman_path)
    m.update(benchmark_id=benchmark_id, dataset=dataset)
    write_json(bman_path, m)
    return m


def fineg_extension(base_root: Path, X: dict, out: Path) -> dict:
    """FineG KB v1 + the G3 references (rows, vectors, images) + G3 descriptions; the base part is copied unchanged."""
    base = load_fineg_kb(base_root)
    enc = X["manifest"]["encoders"]["dinov2"]
    for k in ("model_id", "revision", "image_size", "preprocess_version", "feature"):
        if enc.get(k) != base.manifest["encoder"].get(k):
            raise SystemExit(f"G3 reference vectors use another DINOv2 setting ({k}): {enc.get(k)!r} != {base.manifest['encoder'].get(k)!r}")
    if X["G"].shape != (len(X["reps"]), base.vectors.shape[1]):
        raise SystemExit("G3 reference vectors do not match the G3 representatives")
    if out.exists():
        raise SystemExit(f"{out} exists: knowledge versions are never overwritten")
    (out / "images").mkdir(parents=True)
    for r in base.reps:
        shutil.copy2(base_root / r["file"], out / r["file"])
    ext = X["root"] / "extension"
    g3_reps = []
    for r in X["reps"]:
        shutil.copy2(ext / r["file"], out / r["file"])
        g3_reps.append({k: r.get(k) for k in ("type_id", "image_id", "rank_in_type", "cluster", "cluster_size", "dist_to_centre", "n_type_images",
                                              "modality", "source_type", "product_ids", "kb_local_path", "file", "sha256")})
    reps = base.reps + g3_reps
    vecs = np.concatenate([base.vectors, X["G"].astype(np.float32)])
    names_all = {d["type_id"]: d["canonical_name"] for d in base.descriptions.values()} | {c["instrument_type_id"]: c["canonical_name"] for c in X["cards"]}
    alias = {d["instrument_type_id"]: d.get("verified_aliases") or [] for d in X["names"]}
    n_rep = {}
    for r in g3_reps:
        n_rep[r["type_id"]] = n_rep.get(r["type_id"], 0) + 1
    g3_desc = []
    for c in sorted(X["cards"], key=lambda c: c["instrument_type_id"]):
        cc = {**c, "aliases": alias.get(c["instrument_type_id"], [])}
        g3_desc.append({"type_id": c["instrument_type_id"], "canonical_name": c["canonical_name"], "aliases": cc["aliases"], "family": c.get("family"),
                        "family_name": c.get("family_name"), "specialties": c.get("specialties") or [],
                        "perspectives": describe_type(cc, names_all, []), "n_representatives": n_rep.get(c["instrument_type_id"], 0),
                        "kb_review_status": c.get("review_status")})
    base_desc = read_jsonl(base_root / "descriptions.jsonl")
    write_jsonl(out / "representatives.jsonl", reps)
    np.save(out / "vectors.npy", vecs)
    write_jsonl(out / "descriptions.jsonl", base_desc + g3_desc)
    files = {n: sha256_file(out / n) for n in ("representatives.jsonl", "vectors.npy", "descriptions.jsonl")}
    man = {**{k: v for k, v in base.manifest.items() if k not in ("files", "content_hash", "created_at", "counts")},
           "fineg_kb_id": out.name, "created_at": utc_now(), "files": files, "content_hash": _content_hash(files),
           "extension_of": {"fineg_kb_v1": base.manifest["content_hash"], "g3": {"version": X["manifest"]["version"], "content_hash": X["manifest"]["content_hash"]}},
           "extension_rule": "base rows / vectors / descriptions copied unchanged; G3 references, vectors (same DINOv2 encoder) and descriptions "
                             "(describe_type, LLM Clean cards, no discrimination cards) appended",
           "counts": {"representatives": len(reps), "base": len(base.reps), "g3": len(g3_reps), "types": len({r["type_id"] for r in reps})}}
    write_json(out / "fineg_kb_manifest.json", man)
    return man


def candidate_extension(base_root: Path, X: dict, out: Path, fineg: dict) -> dict:
    """candidate_kb_v1 rows unchanged + one row per indexed G3 type (same fields; reference = its rank-0 FineG representative)."""
    if out.exists():
        raise SystemExit(f"{out} exists: knowledge versions are never overwritten")
    base = read_jsonl(base_root / "types.jsonl")
    alias = {d["instrument_type_id"]: d.get("verified_aliases") or [] for d in X["names"]}
    rank0 = {r["type_id"]: r for r in X["reps"] if r["rank_in_type"] == 0}
    g3 = [{"type_id": c["instrument_type_id"], "canonical_name": c["canonical_name"], "verified_aliases": alias.get(c["instrument_type_id"], []),
           "family": c.get("family"), "family_name": c.get("family_name"), "review_status": c.get("review_status"), "morphology": [],
           "reference": {k: rank0[c["instrument_type_id"]].get(k) for k in ("image_id", "file", "sha256", "rank_in_type", "modality", "source_type",
                                                                            "product_ids")}}
          for c in sorted(X["cards"], key=lambda c: c["instrument_type_id"])]
    out.mkdir(parents=True)
    write_jsonl(out / "types.jsonl", base + g3)
    bm = read_json(base_root / "manifest.json")
    files = {"types.jsonl": sha256_file(out / "types.jsonl")}
    man = {"candidate_kb_version": out.name, "created_at": utc_now(), "extension_of": {"candidate_kb_v1": bm["content_hash"],
           "g3": X["manifest"]["content_hash"]}, "kb_v1_hash": bm.get("kb_v1_hash"),
           "inputs": {**bm["inputs"], "fineg_kb": {"id": fineg["fineg_kb_id"], "content_hash": fineg["content_hash"]},
                      "g3_extension": {"version": X["manifest"]["version"], "content_hash": X["manifest"]["content_hash"]}},
           "reference_rule": bm.get("reference_rule"),
           "coverage": {"version": out.name, "types": len(base) + len(g3), "base": bm.get("coverage"), "g3_types": len(g3)},
           "types": len(base) + len(g3), "base_types": len(base), "g3_types": len(g3), "files": files, "content_hash": _content_hash(files)}
    write_json(out / "manifest.json", man)
    return man


def build(a) -> int:
    cfg = load_yaml(resolve_path(a.config))
    out = resolve_path(cfg["inputs"]["root"])
    out.mkdir(parents=True, exist_ok=True)
    proto = protocol_info(cfg)
    X = load_extension(resolve_path(cfg["knowledge"]["extension"]))
    rows = g3_rows(cfg)
    src = {"pool_manifest_sha256": sha256_file(resolve_path("data/manifests/hospi_g3_pool.jsonl")),
           "amendment": {"path": cfg["inputs"]["amendment"], "sha256": sha256_file(resolve_path(cfg["inputs"]["amendment"]))}}
    H.build_question_set(rows, out / "benchmark_g3", src)
    bman = relabel(out / "benchmark_g3" / "benchmark_manifest.json", "hospi_g3_single_view",
                   "HOSPI-Tools Dataset - DSLR (Zenodo 5895068), G3 single-instrument test set (5,531 images)")
    ids = [r["sample_id"] for r in rows]
    sl = H.sample_list(out / "hospi_g3.json", "hospi_g3_single_instrument", ids, benchmark=bman["benchmark_id"])
    # smoke: 8 G3 reference images (not test images); same layout, alias paths resolve against the extension folder
    smoke_rows = []
    for r in read_jsonl(resolve_path(cfg["inputs"]["mac_rankings"]) / "inputs" / "smoke_inference.jsonl"):
        smoke_rows.append({"sample_id": r["sample_id"], "image_path": r["image_path"], "image_sha256": r["image_sha256"]})
    H.build_question_set(smoke_rows, out / "benchmark_g3_smoke", {"what": "G3 reference images, not test images", "root": cfg["knowledge"]["extension"] + "/extension"})
    smoke_bman = relabel(out / "benchmark_g3_smoke" / "benchmark_manifest.json", "hospi_g3_smoke", "G3 reference images (smoke only)")
    ssl = H.sample_list(out / "hospi_g3_smoke.json", "hospi_g3_smoke", [r["sample_id"] for r in smoke_rows],
                        benchmark=smoke_bman["benchmark_id"], dataset_root=cfg["knowledge"]["extension"] + "/extension")
    # B11 candidates (Mac B15 rankings, unchanged order)
    mr = resolve_path(cfg["inputs"]["mac_rankings"])
    for tag, rdir, cids, slist, sname in (("", mr, ids, out / "hospi_g3.json", sl["name"]),
                                           ("_smoke", Path(str(mr) + "_smoke"), [r["sample_id"] for r in smoke_rows], out / "hospi_g3_smoke.json", ssl["name"])):
        mm = read_json(rdir / "manifest.json")
        if sha256_file(rdir / "B15" / "rankings.jsonl") != mm["methods"]["B15"]["sha256"]:
            raise SystemExit(f"{rdir}/B15 rankings changed after the run")
        rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(rdir / "B15" / "rankings.jsonl")}
        man = H.write_candidates(out / f"candidates_hospi_g3{tag}", "B15", "SurgIR-R (R14, LLM Clean) on HOSPI G3, single view",
                                 "Mac run B15 (RRF k=60 of B13 and B14 over 112 types)", rk, cids,
                                 {"name": sname, "n": len(cids), "sha256": sha256_file(slist)}, proto,
                                 {"path": rel_to_bench(rdir / "B15" / "rankings.jsonl"), "sha256": mm["methods"]["B15"]["sha256"]})
        man["what"] = "frozen candidate generator outputs (full 112-type rankings: 94 base + 18 indexed G3 types, reused unchanged)"
        write_json(out / f"candidates_hospi_g3{tag}" / "manifest.json", man)
    # knowledge extensions (new versioned copies)
    fkb_out = resolve_path(cfg["knowledge"]["fineg_kb"])
    fman = fineg_extension(resolve_path("knowledge/fineg_kb_v1"), X, fkb_out) if not fkb_out.exists() else read_json(fkb_out / "fineg_kb_manifest.json")
    ckb_out = resolve_path(cfg["knowledge"]["candidate_kb"])
    cman = candidate_extension(resolve_path("knowledge/candidate_kb_v1"), X, ckb_out, fman) if not ckb_out.exists() else read_json(ckb_out / "manifest.json")
    kb = load_fineg_kb(fkb_out)
    # B10 FineG retrieval of the G3 queries (the Mac DINOv2 query features, one view)
    for tag, rdir, cids, bm in (("", mr, ids, bman), ("_smoke", Path(str(mr) + "_smoke"), [r["sample_id"] for r in smoke_rows], smoke_bman)):
        dq = sorted(glob.glob(str(rdir / "_cache" / "dinov2_hospi_g3_q_*.npz")))
        if len(dq) != 1:
            raise SystemExit(f"expected exactly one DINOv2 G3 query cache under {rdir}/_cache")
        order = [r["sample_id"] for r in read_jsonl(mr / "inputs" / ("smoke_inference.jsonl" if tag else "hospi_g3_inference.jsonl"))]
        V = np.load(dq[0])["V"]
        if V.shape[0] != len(order):
            raise SystemExit(f"{dq[0]}: {V.shape[0]} vectors for {len(order)} queries")
        pos = {s: i for i, s in enumerate(order)}
        Vg = V[[pos[s] for s in cids]]
        H.write_fineg(out / f"fineg_hospi_g3{tag}", cids, H.single_view_fineg(Vg, cids, kb), kb, bm,
                      {"what": "Mac DINOv2 G3 query features (run_hospi_g3_retrieval.py)", "path": rel_to_bench(Path(dq[0])),
                       "sha256": sha256_file(Path(dq[0])), "sample_list": "hospi_g3" + tag}, proto)
    # vocabulary of the 31 G3 types
    targets = read_jsonl(resolve_path("../data/manifests/g3_target_types.jsonl"))
    names = {d["instrument_type_id"]: d.get("verified_aliases") or [] for d in X["names"]}
    formal = set(X["manifest"]["formal_types"])
    voc = [{"type_id": t["proposed_type_id"], "canonical_name": t["canonical_type_name"], "benchmark_l1": t["benchmark_l1"],
            "verified_aliases": sorted(set(t.get("verified_aliases") or []) | set(names.get(t["proposed_type_id"], []))),
            "indexed": t["proposed_type_id"] in formal} for t in sorted(targets, key=lambda t: t["proposed_type_id"])]
    write_json(out / "g3_vocabulary.json", {"version": "g3_vocabulary_v1", "source": X["manifest"]["content_hash"], "types": voc,
                                            "rule": "canonical names + verified aliases only (alias candidates are not added)"})
    files = sorted(p for p in out.rglob("*") if p.is_file() and not any(x.startswith("aliases_") for x in p.parts) and p.name != "g3_inputs.json")
    write_json(out / "g3_inputs.json", {"created_at": utc_now(), "protocol": proto, "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
                                        "ground_truth_read_by_inference": False, "counts": {"hospi_g3": len(ids), "smoke": len(smoke_rows)},
                                        "knowledge": {"fineg_kb_v1_g3": fman["content_hash"], "candidate_kb_v1_g3": cman["content_hash"],
                                                      "g3_llm_clean_v1": X["manifest"]["content_hash"]},
                                        "files": {str(p.relative_to(out)): sha256_file(p) for p in files}})
    print(f"G3 {len(ids)} images, smoke {len(smoke_rows)}; FineG KB {fman['counts']}; candidate KB {cman['types']} types -> {rel_to_bench(out)}")
    return 0


def text_kb(a) -> int:
    """B09 knowledge: Text KB 1.0 (corpus unchanged) + G3 documents built by the same text_kb aggregate / corpus code from the G3
    text-KB staging, after quality control; BM25 rebuilt over the merged corpus with the same BM25Index."""
    from collections import Counter, defaultdict
    cfg = load_yaml(resolve_path(a.config))
    K = cfg["knowledge"]
    kb_src = str(resolve_path("..") / "src")
    if kb_src not in sys.path:
        sys.path.insert(0, kb_src)
    from surgir_kb.text_kb import aggregate as AG
    from surgir_kb.text_kb.corpus import build_corpus
    from surgir_kb.text_kb.extract import current_llm_facts
    from surgir_kb.text_kb.retrieval import BM25Index, TextRetriever
    from surgir_kb.text_kb.schema import SourceDocument, TextFact
    from surgir_kb.text_kb.vocabulary import load_vocab

    base = resolve_path(K["text_kb_base"])
    bm = read_json(base / "knowledge_manifest.json")
    if bm["knowledge_version"] != K["text_kb_base_version"]:
        raise SystemExit(f"Text KB base is {bm['knowledge_version']}, frozen {K['text_kb_base_version']}")
    changed = [n for n, h in bm["files"].items() if (base / n).exists() and sha256_file(base / n) != h]
    if changed:
        raise SystemExit(f"Text KB base files differ from its manifest: {changed}")
    out = resolve_path(K["text_kb"])
    if out.exists():
        raise SystemExit(f"{out} exists: knowledge versions are never overwritten")
    X = load_extension(resolve_path(K["extension"]))
    formal = set(X["manifest"]["formal_types"])
    cards = {c["instrument_type_id"]: c for c in X["cards"]}
    alias = {d["instrument_type_id"]: d.get("verified_aliases") or [] for d in X["names"]}
    st, rv = resolve_path(K["text_kb_g3_staging"]), resolve_path(K["text_kb_g3_review"])
    cons = rv / "consolidated_ai_assisted_pre_review"

    # ---- quality control (protocol section 6, B09)
    docs_all = [SourceDocument.model_validate(r) for r in read_jsonl(st / "source_documents.jsonl")]
    rule = [TextFact.model_validate(r) for r in read_jsonl(st / "facts_rule.jsonl")]
    llm, llm_rej, llm_sum = current_llm_facts(st)
    facts = {f.fact_id: f for f in rule + llm}
    doubtful = sorted({p for q in read_jsonl(cons / "human_review_queue.jsonl") for p in (q.get("doubtful_products") or [])})
    items = {r["item_id"]: r for r in read_jsonl(rv / "review_items.jsonl")}
    drop = defaultdict(set)
    for s in read_jsonl(cons / "item_status.jsonl"):
        if s["status"] in ("excluded", "held"):
            for e in items[s["item_id"]]["evidence"]:
                drop[e["fact_id"]].add(f"review_item_{s['status']}")
    for d in read_jsonl(cons / "dropped_facts.jsonl"):
        drop[d["fact_id"]].add("consolidation_dropped")
    for u in read_jsonl(cons / "knowledge_units.jsonl"):
        for fid in u.get("held_facts") or []:
            drop[fid].add("unit_held")
    for f in facts.values():
        if f.verification.supporting_text_found is False or f.verification.value_in_support is False:
            drop[f.fact_id].add("verification_failed")
    docs, doc_drop = [], Counter()
    for d in docs_all:
        if d.canonical_type_id not in formal:
            doc_drop["type_not_indexed"] += 1
        elif d.product_id in doubtful:
            doc_drop["type_unconfirmed_product"] += 1
        else:
            docs.append(d.model_copy(update={"family_id": d.family_id or cards[d.canonical_type_id].get("family")}))
    kept_pids = {d.product_id for d in docs}
    kept = [f for f in facts.values() if f.product_id in kept_pids and f.fact_id not in drop]
    fact_drop = Counter()
    for f in facts.values():
        if f.product_id not in kept_pids:
            fact_drop["product_removed"] += 1
        elif f.fact_id in drop:
            for r in drop[f.fact_id]:
                fact_drop[r] += 1

    # ---- the text_kb aggregate with a G3 taxonomy overlay (G3 card ids type.g3_<x>: no collision with Text KB 1.0 cards)
    base_tax = AG.taxonomy()
    fams, groups = dict(base_tax["families"]), dict(AG.GROUP_NAMES)
    for t in sorted(formal):
        f, fname = cards[t].get("family"), cards[t].get("family_name")
        if f and f not in fams:
            fams[f] = {"name": fname or f, "group": f}
            groups[f] = fname or f
    types = dict(base_tax["types"])
    for t in sorted(formal):
        types[t] = {"id": t.split(":", 1)[1], "name": cards[t]["canonical_name"], "family": cards[t].get("family"), "aliases": alias.get(t, []),
                    "specialties": cards[t].get("specialties") or []}
    overlay = {"version": f"{base_tax['version']}+g3_llm_clean_v1", "families": fams, "types": types}
    orig = (AG.taxonomy, AG.type_card_id, AG.GROUP_NAMES)
    AG.taxonomy = lambda: overlay
    AG.type_card_id = lambda tid: "type.g3_" + tid.split(":", 1)[1] if tid.startswith("g3:") else orig[1](tid)
    AG.GROUP_NAMES = groups
    try:
        vocab = load_vocab()
        g3c = AG.aggregate(docs, kept, vocab)
        corpus, counts = build_corpus(g3c, vocab, K["text_kb_version"])
    finally:
        AG.taxonomy, AG.type_card_id, AG.GROUP_NAMES = orig
    label = X["manifest"]["status"]
    base_ids = {r["document_id"] for r in read_jsonl(base / "retrieval_corpus.jsonl")}
    g3_docs, skipped = [], []
    renamed = {}                                            # products also in Text KB 1.0 (Ollier / St Mark's partial knowledge)
    for d in corpus:
        if d.document_id in base_ids:
            if d.card_type == "family":
                skipped.append(d.document_id)               # Text KB 1.0 family documents stay unchanged
                continue
            if d.card_type != "product":
                raise SystemExit(f"G3 document id collides with Text KB 1.0: {d.document_id}")
            pid = d.product_ids[0]
            renamed[pid] = f"product.g3.{pid}"              # the Text KB 1.0 product document stays; the G3 one gets its own id
            d = d.model_copy(update={"document_id": "doc." + renamed[pid], "card_id": renamed[pid]})
        g3_docs.append(d.model_copy(update={"review_status": label}))
    new_fams = {d.card_id for d in g3_docs if d.card_type == "family"}

    # ---- release: Text KB 1.0 files byte-for-byte, G3 rows appended
    rel = out / "release"
    rel.mkdir(parents=True)

    def append(name: str, rows: list[dict]) -> None:
        txt = (base / name).read_text(encoding="utf-8") if (base / name).exists() else ""
        if txt and not txt.endswith("\n"):
            txt += "\n"
        txt += "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (rel / name).write_text(txt, encoding="utf-8")

    dump = lambda xs: [{**x.model_dump(), "review_status": label} if "review_status" in x.model_fields else x.model_dump() for x in xs]  # noqa: E731
    append("retrieval_corpus.jsonl", [d.model_dump() for d in g3_docs])
    append("type_cards.jsonl", dump(g3c["type_cards"].values()))
    append("variant_cards.jsonl", dump(g3c["variant_cards"].values()))
    append("product_cards.jsonl", [{**r, "card_id": renamed.get(r["product_id"], r["card_id"])} for r in dump(g3c["product_cards"].values())])
    append("family_cards.jsonl", dump(c for c in g3c["family_cards"].values() if c.card_id in new_fams))
    append("name_dictionary.jsonl", [{**n, "verified_by": "g3_llm_clean_v1 name dictionary (alias in official product names of the type)"}
                                     for n in g3c["name_dictionary"]])
    append("source_facts.jsonl", [f.model_dump() for f in kept])
    rows = read_jsonl(rel / "retrieval_corpus.jsonl")
    if [r["document_id"] for r in rows[:len(base_ids)]] != [r["document_id"] for r in read_jsonl(base / "retrieval_corpus.jsonl")]:
        raise SystemExit("the Text KB 1.0 corpus changed while copying")
    files = {n: sha256_file(rel / n) for n in sorted(p.name for p in rel.iterdir())}
    qc = {"products": {"staging": len(docs_all), "kept": len(docs), "removed": dict(doc_drop), "type_unconfirmed": doubtful},
          "facts": {"staging": len(facts), "kept": len(kept), "removed_by_reason": dict(fact_drop), "llm_rejected_at_extraction": len(llm_rej)},
          "rules": ["products of a type outside the 18 indexed G3 types are not documented",
                    "products whose type the review left unconfirmed (doubtful_products) are removed with all their facts",
                    "facts of review items with status excluded / held, facts dropped by the consolidation, held facts of knowledge units",
                    "facts whose supporting text or value was not found in the source (verification failed)"],
          "skipped_family_documents": skipped,
          "products_also_in_text_kb_1_0": {"rule": "Text KB 1.0 product documents unchanged; the G3 product document is product.g3.<id>",
                                           "products": renamed}}
    man = {"knowledge_version": K["text_kb_version"], "schema_version": bm["schema_version"], "vocabulary_version": vocab.version,
           "taxonomy_version": overlay["version"], "status": "released_extension", "built_at": utc_now(),
           "extension_of": {"knowledge_version": bm["knowledge_version"], "corpus_sha256": bm["files"]["retrieval_corpus.jsonl"],
                            "rule": "Text KB 1.0 rows kept byte-for-byte; G3 rows appended"},
           "g3": {"knowledge": {"version": X["manifest"]["version"], "content_hash": X["manifest"]["content_hash"]}, "review_label": label,
                  "human_verified": False, "expert_verified": False, "owner_authorized_for_experimental_use": True,
                  "staging": {n: sha256_file(st / n) for n in ("source_documents.jsonl", "facts_rule.jsonl", "extractions.jsonl")},
                  "card_id_rule": "type.g3_<id> (G3 types are separate cards, also where Text KB 1.0 has a card of the same name)",
                  "cards": counts, "documents": dict(Counter(d.card_type for d in g3_docs)), "llm_extraction": llm_sum, "quality_control": qc},
           "facts": bm.get("facts"), "llm_extraction": bm.get("llm_extraction"),
           "cards": {k: v + (len(g3c[{"family": "family_cards", "instrument_type": "type_cards", "instrument_variant": "variant_cards",
                                      "product": "product_cards"}[k]]) if k != "family" else len(new_fams)) for k, v in bm["cards"].items()},
           "corpus_documents": len(rows), "files": files}
    write_json(rel / "knowledge_manifest.json", man)
    # ---- BM25 (same BM25Index, same defaults); the rebuild of Text KB 1.0 alone must reproduce its frozen index
    bidx = resolve_path(a.text_index or K["text_kb_base_index"]) / "bm25" / "bm25.json"
    if bidx.exists():
        ref = json.loads(bidx.read_text())
        chk = BM25Index().fit([(r["document_id"], r["text"]) for r in read_jsonl(base / "retrieval_corpus.jsonl")])
        if [ref["k1"], ref["b"], ref["doc_ids"], ref["df"], ref["lens"]] != [chk.k1, chk.b, chk.doc_ids, chk.df, chk.lens]:
            raise SystemExit("rebuilding the Text KB 1.0 BM25 index does not reproduce the frozen index")
        reproduced = True
    else:
        reproduced = None
    idx = out / "index"
    BM25Index().fit([(r["document_id"], r["text"]) for r in rows]).save(idx / "bm25")
    write_json(idx / "bm25" / "meta.json", {"knowledge_version": K["text_kb_version"], "n_docs": len(rows), "built_at": utc_now(),
                                             "base_index_reproduced": reproduced})
    R = TextRetriever.from_release(rel, idx, {"retrieval": {"backend": "bm25", "deduplicate_by": "instrument_type",
                                                            "default_card_types": ["instrument_type", "instrument_variant"]}})
    probe = {q: [h["instrument_type_id"] for h in R.search(q, 5, {"card_type": ["instrument_type", "instrument_variant"]})]
             for q in ("awl", "drill bit", "Roberts artery forceps", "depth gauge")}
    print(json.dumps({"version": K["text_kb_version"], "documents": len(rows), "g3_documents": man["g3"]["documents"], "qc": qc["products"],
                      "facts": qc["facts"], "base_index_reproduced": reproduced, "probe": probe}, ensure_ascii=False, indent=1))
    return 0


def aliases(a) -> int:
    cfg = load_yaml(resolve_path(a.config))
    out = resolve_path(cfg["inputs"]["root"])
    hproto = load_yaml(resolve_path("configs/hospi_external/protocol.yaml"))
    root = resolve_path(a.dataset_root or os.environ.get("SURGIR_HOSPI_ROOT") or hproto["dataset"]["root"])
    r1 = H.make_aliases(out / "benchmark_g3" / "alias_map.jsonl", root, resolve_path(cfg["targets"]["hospi_g3"]["alias_dir"]))
    r2 = H.make_aliases(out / "benchmark_g3_smoke" / "alias_map.jsonl", resolve_path(cfg["knowledge"]["extension"]) / "extension",
                        resolve_path(cfg["targets"]["smoke"]["alias_dir"]))
    print({"hospi_g3": r1, "smoke": r2})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["build", "textkb", "aliases"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--dataset-root")
    ap.add_argument("--text-index", help="folder of the frozen Text KB 1.0 index (default: knowledge.text_kb_base_index)")
    a = ap.parse_args()
    return {"build": build, "textkb": text_kb, "aliases": aliases}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
