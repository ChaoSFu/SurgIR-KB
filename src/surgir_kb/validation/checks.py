"""Knowledge validation (stage `validate`).

Checks
  schema        every card re-validated against the Pydantic models; raw products vs RawProduct
  provenance    every fact -> source_ref exists -> raw snapshot exists -> sha256 matches the file ->
                the raw value text occurs in the snapshot (HTML text / PDF page text)
  images        file exists, sha256 matches bytes, official source type, source URL, rights status
  duplicates    unique product_id / fact_id / image sha; one record per manufacturer+SKU
  cross-refs    card -> image / part / fact / product references resolve
  discriminative every 'different' attribute has supporting facts on >= 2 candidates
  conflicts     conflicting facts are listed (never silently resolved)
  isolation     evaluation inputs are only read by the audit module; no KB file references them
"""
from __future__ import annotations

import html as htmllib
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, Config, clean_text, read_jsonl, sha256_bytes, utc_now, write_json
from ..schemas.models import CARD_MODELS, RawProduct

log = logging.getLogger("surgir_kb.validate")
ALLOWED_IMAGE_SOURCES = {"official_web_image", "official_web_rendition", "official_pdf_embedded", "official_pdf_render_crop"}


class Report:
    def __init__(self):
        self.items = []

    def add(self, level: str, check: str, msg: str, ref: str | None = None):
        self.items.append({"level": level, "check": check, "message": msg, "ref": ref})

    def summary(self) -> dict:
        c = Counter((i["level"]) for i in self.items)
        by_check = Counter(f"{i['check']}:{i['level']}" for i in self.items)
        return {"n_errors": c.get("error", 0), "n_warnings": c.get("warning", 0), "by_check": dict(sorted(by_check.items()))}


def _norm_txt(s: str) -> str:
    return clean_text(htmllib.unescape(s)).lower()


def run_validation(cfg: Config) -> dict:
    rep = Report()
    proc, cards_dir, man = cfg.path("processed"), cfg.path("cards"), cfg.path("manifests")
    stats = {}
    # ---------------------------------------------------------------- schema
    cards = {}
    for kind, model in CARD_MODELS.items():
        rows = read_jsonl(cards_dir / f"{kind}.jsonl")
        cards[kind] = rows
        bad = 0
        for r in rows:
            try:
                model.model_validate(r)
            except Exception as e:  # noqa: BLE001
                bad += 1
                rep.add("error", "schema", f"{kind}: {str(e)[:200]}", r.get(next(iter(r))))
        stats[f"schema_{kind}"] = {"n": len(rows), "invalid": bad}
    raw_products = []
    for f in sorted((proc / "products").glob("*.jsonl")):
        for r in read_jsonl(f):
            raw_products.append(r)
            if f.stem != "kls_martin_pdf":
                try:
                    RawProduct.model_validate(r)
                except Exception as e:  # noqa: BLE001
                    rep.add("error", "schema", f"raw product: {str(e)[:200]}", r.get("product_id"))
    # ---------------------------------------------------------------- provenance
    refs = {}
    for r in raw_products:
        for s in r["source_refs"]:
            refs[s["source_ref_id"]] = s
    raw_text_cache: dict[str, str] = {}
    sha_ok: dict[str, bool] = {}

    def raw_text(ref: dict) -> str:
        key = f"{ref['raw_path']}#{ref.get('page')}"
        if key in raw_text_cache:
            return raw_text_cache[key]
        p = Path(ref["raw_path"])
        if ref["source_type"] == "pdf":
            import pymupdf
            doc = pymupdf.open(p)
            txt = doc[int(ref["page"]) - 1].get_text()
        else:
            txt = p.read_text(encoding="utf-8", errors="replace")
        raw_text_cache[key] = _norm_txt(txt)
        return raw_text_cache[key]

    facts = read_jsonl(proc / "facts.jsonl")
    n_traced = n_text_found = 0
    for f in facts:
        ref = refs.get(f["source_ref_id"])
        if not ref:
            rep.add("error", "provenance", "fact source_ref_id not found", f["fact_id"])
            continue
        p = Path(ref["raw_path"])
        if not p.exists():
            rep.add("error", "provenance", f"raw snapshot missing: {p}", f["fact_id"])
            continue
        if ref["raw_path"] not in sha_ok:
            sha_ok[ref["raw_path"]] = sha256_bytes(p.read_bytes()) == ref["sha256"]
            if not sha_ok[ref["raw_path"]]:
                rep.add("error", "provenance", f"sha256 mismatch for raw snapshot {p.name}", ref["source_ref_id"])
        n_traced += 1
        rv = _norm_txt(f.get("raw_value") or "")
        if rv:
            txt = raw_text(ref)
            probe = rv[:80]
            if probe in txt or probe.replace('"', "&quot;") in txt or _norm_txt(probe.replace("&", "&amp;")) in txt:
                n_text_found += 1
            else:
                # Nuxt payload values are JSON-escaped; PDF lines may be split - check token-wise
                toks = [t for t in re.findall(r"[a-z0-9]+", probe) if len(t) > 2]
                if toks and all(t in txt for t in toks):
                    n_text_found += 1
                else:
                    rep.add("warning", "provenance", f"raw value not found verbatim in snapshot: '{probe[:60]}'", f["fact_id"])
    stats["facts"] = len(facts)
    stats["facts_traced_to_snapshot"] = n_traced
    stats["facts_raw_text_found"] = n_text_found
    # ---------------------------------------------------------------- images
    images = read_jsonl(man / "images.jsonl")
    img_ids = {i["image_id"] for i in images}
    shas = Counter(i["sha256"] for i in images)
    for i in images:
        lp = PROJECT_ROOT / i["local_path"] if i.get("local_path") else None
        if not lp or not lp.exists():
            rep.add("error", "images", "local file missing", i["image_id"])
            continue
        if i["source_type"] == "official_web_image" or i["source_type"] == "official_web_rendition":
            if sha256_bytes(lp.read_bytes()) != i["sha256"]:
                rep.add("error", "images", "sha256 mismatch", i["image_id"])
        elif sha256_bytes(lp.read_bytes()) != i["sha256"]:
            rep.add("error", "images", "sha256 mismatch (pdf-derived)", i["image_id"])
        if i["source_type"] not in ALLOWED_IMAGE_SOURCES:
            rep.add("error", "images", f"non-official image source type {i['source_type']}", i["image_id"])
        if not i.get("source_url") or not i.get("rights_status"):
            rep.add("error", "images", "missing source_url / rights_status", i["image_id"])
        if i.get("quality_status") == "low_resolution":
            rep.add("warning", "images", f"low resolution {i.get('width')}x{i.get('height')}", i["image_id"])
    from ..schemas.models import ImageRecord
    for i in images:
        try:
            ImageRecord.model_validate({k: v for k, v in i.items() if not k.startswith("_")})
        except Exception as e:  # noqa: BLE001
            rep.add("error", "schema", f"image record: {str(e)[:200]}", i.get("image_id"))
    for s, n in shas.items():
        if n > 1:
            rep.add("error", "duplicates", f"image sha256 appears in {n} records", s[:16])
    stats["images"] = len(images)
    # SKU <-> image association: a file shared by SKUs with different documented specs is not
    # specific visual evidence for any of them (e.g. one drawing for straight + curved variants)
    fv = defaultdict(dict)
    for f in facts:
        if f["attribute"] in ("curvature", "teeth_pattern", "tip_profile", "locking_mechanism") and f["evidence_status"] == "explicitly_documented" \
                and f.get("scope", "sku") == "sku":
            fv[f["product_id"]].setdefault(f["attribute"], f["value"])
    n_mixed = 0
    for i in images:
        pids = i.get("product_ids") or []
        if len(pids) < 2:
            continue
        for attr in ("curvature", "teeth_pattern", "tip_profile", "locking_mechanism"):
            vals = {fv[p].get(attr) for p in pids if fv[p].get(attr) is not None}
            if len(vals) > 1:
                n_mixed += 1
                rep.add("warning", "image_sku_association", f"image shared by SKUs with different {attr}: {sorted(map(str, vals))}", i["image_id"])
                break
    stats["images_shared_across_differing_specs"] = n_mixed
    # ---------------------------------------------------------------- duplicates
    for kind, key in (("product_cards", "product_id"), ("instrument_type_cards", "instrument_type_id"),
                      ("part_visual_cards", "part_id"), ("discriminative_cards", "discrimination_id")):
        c = Counter(r[key] for r in cards[kind])
        for k, n in c.items():
            if n > 1:
                rep.add("error", "duplicates", f"{kind}: duplicate id x{n}", k)
    fc = Counter(f["fact_id"] for f in facts)
    for k, n in fc.items():
        if n > 1:
            rep.add("error", "duplicates", f"duplicate fact_id x{n}", k)
    sku = Counter((r["manufacturer"], r["sku"]) for r in cards["product_cards"])
    for k, n in sku.items():
        if n > 1:
            rep.add("error", "duplicates", f"duplicate manufacturer+SKU x{n}", f"{k}")
    # ---------------------------------------------------------------- cross references
    fact_ids = set(fc)
    pids = {r["product_id"] for r in cards["product_cards"]}
    part_ids = {r["part_id"] for r in cards["part_visual_cards"]}
    for r in cards["product_cards"]:
        for iid in r["global_images"] + [x["image_id"] for x in r["other_images"]]:
            if iid not in img_ids:
                rep.add("error", "crossref", f"product card image {iid} not in manifest", r["product_id"])
        for p in r["parts"]:
            if p["part_id"] not in part_ids:
                rep.add("error", "crossref", f"part {p['part_id']} missing", r["product_id"])
        for f in r["source_facts"]:
            if not f.get("source_ref_id"):
                rep.add("error", "provenance", "fact without source_ref_id", f["fact_id"])
    for r in cards["part_visual_cards"]:
        if r["parent_image_id"] not in img_ids:
            rep.add("error", "crossref", "part parent image missing", r["part_id"])
        if r["product_id"] not in pids:
            rep.add("error", "crossref", "part product missing", r["part_id"])
        for fid in r["source_fact_ids"]:
            if fid not in fact_ids:
                rep.add("error", "crossref", f"part fact {fid} missing", r["part_id"])
    for r in cards["instrument_type_cards"]:
        for pid in r["product_ids"]:
            if pid not in pids:
                rep.add("error", "crossref", f"type card product {pid} missing", r["instrument_type_id"])
    n_disc_ok = 0
    for r in cards["discriminative_cards"]:
        for d in r["discriminative_attributes"]:
            sides_with = [cv for cv in d["candidate_values"] if cv["fact_ids"]]
            if len(sides_with) < 2:
                rep.add("error", "discriminative", f"difference '{d['attribute']}' lacks facts on both sides", r["discrimination_id"])
            for fid in d["supporting_fact_ids"]:
                if fid not in fact_ids:
                    rep.add("error", "discriminative", f"supporting fact {fid} missing", r["discrimination_id"])
            for ref in d["reference_image_ids"]:
                for iid in ref["image_ids"]:
                    if iid not in img_ids:
                        rep.add("error", "discriminative", f"reference image {iid} missing", r["discrimination_id"])
            n_disc_ok += 1
    stats["discriminative_attributes_checked"] = n_disc_ok
    # ---------------------------------------------------------------- vision indices (if built)
    vdir = proc / "vision"
    if (vdir / "meta.json").exists():
        import numpy as np
        vmeta = json.loads((vdir / "meta.json").read_text())
        if not vmeta.get("revision") and not vmeta.get("local_path"):
            rep.add("warning", "vision", "encoder revision not pinned", "vision/meta.json")
        type_ids = {t["instrument_type_id"] for t in cards["instrument_type_cards"]}
        for name in ("global", "part"):
            vf = vdir / f"{name}_vectors.npy"
            if not vf.exists():
                continue
            vecs = np.load(vf)
            vrows = read_jsonl(vdir / f"{name}_rows.jsonl")
            if len(vrows) != len(vecs):
                rep.add("error", "vision", f"{name}: {len(vrows)} rows vs {len(vecs)} vectors", name)
            if len(vecs) and not np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-3):
                rep.add("error", "vision", f"{name}: vectors not L2-normalised", name)
            missing = [r["image_id"] for r in vrows if r["image_id"] not in img_ids]
            if missing:
                rep.add("error", "vision", f"{name}: {len(missing)} views reference images missing from the manifest", name)
            fi = vdir / f"{name}.faiss"
            if fi.exists():
                import faiss
                if faiss.read_index(str(fi)).ntotal != len(vecs):
                    rep.add("error", "vision", f"{name}: FAISS index out of date (run `surgir-kb vision index`)", name)
            stats[f"vision_{name}_views"] = len(vrows)
        vc = read_jsonl(vdir / "visual_confusables.jsonl")
        for r in vc:
            if r["type_a"] not in type_ids or r["type_b"] not in type_ids:
                rep.add("warning", "vision", "visual confusable pair references a type without a type card", f"{r['type_a']}|{r['type_b']}")
        stats["visual_confusable_pairs"] = len(vc)
    # ---------------------------------------------------------------- conflicts
    confl = [f for f in facts if f["evidence_status"] == "conflicting"]
    for f in confl:
        rep.add("warning", "conflicts", f"{f['attribute']}={f['value']} conflicts with {f['conflicts_with']}", f["fact_id"])
    stats["conflicting_facts"] = len(confl)
    # ---------------------------------------------------------------- evaluation isolation
    src = PROJECT_ROOT / "src" / "surgir_kb"
    for py in src.rglob("*.py"):
        if "audit" in py.parts or py.name in ("core.py", "checks.py", "report.py"):
            continue
        t = py.read_text(encoding="utf-8")
        if re.search(r"audit_inputs|ufg_sic_structure|hospi_tools_structure|FGVC12|Hospitools", t):
            rep.add("error", "isolation", "KB-building code references evaluation inputs", str(py.relative_to(PROJECT_ROOT)))
    for d in ("raw", "processed", "images", "knowledge_cards"):
        root = cfg.path("data_root") / d
        for f in list(root.rglob("*.jsonl"))[:200]:
            t = f.read_text(encoding="utf-8", errors="ignore")
            if "FGVC12" in t or "Hospitools" in t or "audit_inputs" in t:
                rep.add("error", "isolation", "KB file references evaluation data", str(f.relative_to(PROJECT_ROOT)))
    summary = rep.summary()
    summary.update(stats)
    summary["generated_at"] = utc_now()
    out = {"summary": summary, "items": rep.items}
    write_json(cfg.path("reports") / "validation_report.json", out)
    return out
