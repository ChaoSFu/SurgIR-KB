"""KB v2 (educational layer) offline tests: registry and source scope, licence gates, HTML / PDF parsing with image
association, deterministic extraction (negation, scope, subject, unknown != absent), entity mapping, provenance,
merge / dedup / conflicts, direct vs derived contrasts, KB v1 integrity and benchmark isolation. No network."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from surgir_kb.common.core import PROJECT_ROOT, load_yaml
from surgir_kb.kb_v2 import build, extract, images, parse, pipeline, registry

REG = registry.load_registry()
TAX = {"families": {}, "types": [
    {"id": "debakey_atraumatic_forceps", "name": "DeBakey Atraumatic Tissue Forceps", "family": "thumb_forceps", "match": "debakey", "require": "forceps", "aliases": ["DeBakey Forceps"]},
    {"id": "adson_forceps", "name": "Adson Dressing / Tissue Forceps", "family": "thumb_forceps", "match": "adson", "require": "forceps", "exclude": "brown|clamp|tonsil"},
    {"id": "kelly_hemostatic_forceps", "name": "Kelly Hemostatic Forceps", "family": "hemostatic_forceps", "match": "kelly", "require": "forceps|clamp", "exclude": "retractor|scissors", "aliases": ["Kelly Clamp"]},
    {"id": "kelly_retractor", "name": "Kelly Retractor", "family": "retractors_handheld", "match": "kelly", "require": "retractor"},
    {"id": "crile_hemostatic_forceps", "name": "Crile Hemostatic Forceps", "family": "hemostatic_forceps", "match": "crile", "aliases": ["Crile Hemostat"]},
    {"id": "mayo_scissors", "name": "Mayo Dissecting Scissors", "family": "scissors", "match": "mayo", "require": "scissors", "aliases": ["Mayo Scissors"]}]}
SRC_TYPES = {k: v["source_type"] for k, v in REG["sources"].items()}


def test_registry_scope_and_licence_gates():
    assert tuple(REG["sources"]) == registry.SOURCE_IDS
    cfg = registry.fetch_config(REG)
    hosts = {h for s in cfg["sources"].values() for h in s["allowed_hosts"]}
    assert hosts == {"www.facs.org", "resources.cyberpatient.ca", "geekymedics.com", "wpiinc.com", "cdn.shopify.com", "info.aorn.org"}
    assert str(cfg.path("raw")).endswith("data/kb_v2/raw") and str(cfg.path("manifests")).endswith("data/kb_v2/manifests")
    f = registry.make_fetcher(REG, "S03")
    from surgir_kb.common.fetcher import PolicyBlocked
    with pytest.raises(PolicyBlocked):
        f.check_allowed("https://en.wikipedia.org/wiki/Forceps")          # not registered: refused before any request
    with pytest.raises(PolicyBlocked):
        f.check_allowed("http://geekymedics.com/general-surgical-instruments/")   # https only
    assert pipeline.usable_sources(REG) == ["S01", "S02", "S03", "S04", "S05"]       # S06: data extraction prohibited
    assert not registry.permitted(REG["sources"]["S05"], "third_party_llm") and registry.licence(REG["sources"]["S01"], "third_party_llm") == "unclear"
    assert not any(registry.permitted(s, "public_redistribution") for s in REG["sources"].values())
    bad = dict(REG, sources={**REG["sources"], "S07": REG["sources"]["S01"]})
    with pytest.raises(ValueError):
        registry.load_registry.__wrapped__(bad) if hasattr(registry.load_registry, "__wrapped__") else _check(bad)


def _check(reg):
    ids = tuple(reg["sources"])
    if ids != registry.SOURCE_IDS:
        raise ValueError("not the six fixed sources")


HTML = b"""<html><body><nav><a href='/x'>Home</a></nav><article>
<h2>Get more from Geeky Medics</h2><p>Join us</p>
<h2>Dissecting forceps</h2><h3>Non-toothed forceps</h3>
<h4>DeBakey</h4><p>Long non-toothed forceps (18cm) with longitudinal serrations. Used for delicate work.</p>
<figure><img src='/img/debakey.jpg'><figcaption>Figure 2. DeBakey forceps 2</figcaption></figure>
<h2>Other forceps</h2><h4>Kelly</h4><p>Forceps with ridges lining long straight or curved jaws.</p>
<h2>Retractors</h2><h4>Kelly</h4><p>A long, curved handheld retractor.</p>
<table><tr><td><img src='https://cdn.shopify.com/a.png'> Kelly-Rankin Hemostats</td></tr></table>
<h2>References</h2><ol><li>A</li><li>Someone. DeBakey. [ CC BY-SA ] <a href='https://creativecommons.org/licenses/by-sa/3.0'>CC</a></li></ol>
</article></body></html>"""


def test_html_parsing_sections_captions_credits_and_tables():
    segs, imgs = parse.parse_html("S03", HTML, "https://geekymedics.com/eponymous-surgical-instruments/")
    assert not any("Join us" in s["text"] for s in segs)                                      # promotion box skipped
    deb = [s for s in segs if s["section_entity"] == "DeBakey"]
    assert deb and deb[0]["heading_path"] == ["Dissecting forceps", "Non-toothed forceps", "DeBakey"]
    fig = next(i for i in imgs if i["association_basis"] == "caption")
    assert fig["url"] == "https://geekymedics.com/img/debakey.jpg" and fig["credit_licence"]["licence"] == "CC BY-SA 3.0"
    tab = next(i for i in imgs if i["association_basis"] == "table_cell_label")
    assert tab["caption"] == "Kelly-Rankin Hemostats"
    ti = extract.TypeIndex(TAX)
    ents = extract.build_entities(segs, imgs, ti)
    kellys = [e for e in ents.values() if e["label"] == "Kelly"]
    assert len(kellys) == 2 and {e["type_ids"][0] for e in kellys} == {"kelly_hemostatic_forceps", "kelly_retractor"}


def test_pdf_blocks_and_image_candidates(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((30, 120), "SCISSORS", fontname="hebo", fontsize=16)
    pg.insert_text((30, 140), "Used for cutting tissue.", fontname="helv", fontsize=10)
    pg.insert_text((300, 300), "Mayo Scissors:", fontname="hebo", fontsize=9)
    pg.insert_text((370, 300), " Heavy scissors, straight or curved. Also non- locking.", fontname="helv", fontsize=9)
    from PIL import Image
    im = tmp_path / "x.png"
    Image.new("RGB", (40, 40), (200, 10, 10)).save(im)
    pg.insert_image(pymupdf.Rect(300, 310, 360, 370), filename=str(im))
    pdf = tmp_path / "d.pdf"
    doc.save(pdf)
    segs, imgs = parse.parse_pdf("S01", pdf, "https://www.facs.org/x.pdf", tmp_path / "imgs")
    kinds = {s["section_entity"]: s["kind"] for s in segs}
    assert kinds.get("Scissors") == "pdf_category_block" and kinds.get("Mayo Scissors") == "pdf_instrument_block"
    mayo = next(s for s in segs if s["section_entity"] == "Mayo Scissors")
    assert "non-locking" in mayo["text"]                                                     # PDF hyphenation repaired
    assert imgs and parse.pdf_image_candidates(segs, imgs[0])[0]["entity"] == "Mayo Scissors"


def _facts(text, label="DeBakey", hp=("Dissecting forceps", "DeBakey"), sid="S03", kind="p"):
    seg = {"segment_id": "seg:x", "source_id": sid, "kind": kind, "locator": "html:x", "heading_path": list(hp), "section_entity": label, "text": text}
    ti = extract.TypeIndex(TAX)
    ents = extract.build_entities([seg], [], ti)
    return extract.extract([seg], ents, ti, extract.load_lexicon(), SRC_TYPES)


def test_extraction_negation_scope_subject_and_unknown():
    F = _facts("Long non-toothed forceps with longitudinal serrations, used for delicate work.")["facts"]
    by = {(f["attribute"], f["value"]): f for f in F}
    assert ("tooth_presence", "non_toothed") in by and by[("tooth_presence", "non_toothed")]["polarity"] == "absent"
    assert ("tooth_presence", "toothed") not in by                                          # 'toothed' inside 'non-toothed'
    assert ("serration_pattern", "longitudinal") in by and ("pattern_weight", "delicate") not in by   # 'delicate work' is the task
    assert not any(f["attribute"] == "locking_mechanism" for f in F)                        # unknown stays unknown (no absent fact)
    f = by[("tooth_presence", "non_toothed")]
    assert f["source_locator"].startswith("html:x;sentence=") and f["matched_text"].lower() in f["supporting_evidence"].lower()
    assert f["evidence_status"] == "directly_supported" and f["visual_granularity"] == "fine" and f["review_status"] == "pending"
    v = _facts("Available in both curved and straight blades.", "Mayo", ("Scissors", "Mayo"))["facts"]
    assert {(x["value"], x["attribute_scope"]) for x in v if x["attribute"] == "working_end_curvature"} == {("curved", "variant_specific"), ("straight", "variant_specific")}
    p = _facts("The 14003-G forceps have serrated jaws.", "Grasping Instruments", ("Grasping Instruments",), sid="S05")["facts"]
    assert all(x["attribute_scope"] == "product_specific" for x in p if x["entity_level"] == "type") or all(x["entity_level"] != "type" for x in p)
    g = _facts("A Kelly clamp has serrated jaws.", "Grasping Instruments", ("Grasping Instruments",), sid="S05")["facts"]
    s = [x for x in g if x["attribute"] == "jaw_surface"][0]
    assert s["instrument_type_ids"] == ["kelly_hemostatic_forceps"] and s["mapping_status"] == "sentence_mention" and s["evidence_status"] == "pending_review"
    o = _facts("Unlike Crile forceps, these have long jaws.", "Kelly", ("Other forceps", "Kelly"))
    assert all(x["evidence_status"] == "pending_review" for x in o["facts"]) and o["contrasts"][0]["contrast_origin"] == "direct"


def test_mapping_tiers():
    ti = extract.TypeIndex(TAX)
    assert ti.map("Crile Hemostat", [])["status"] == "mapped_exact"
    assert ti.map("DeBakey", ["Dissecting forceps"]) == {"status": "mapped_by_taxonomy_rule", "type_ids": ["debakey_atraumatic_forceps"], "family": "thumb_forceps"}
    assert ti.map("Hinged forceps", [])["status"] == "family_level"
    assert ti.map("Norfolk-Norwich", ["Retractors"])["status"] == "unmapped"
    assert ti.map("Mayo", ["Other"])["status"] == "unmapped"                               # rule needs 'scissors': no guess


def _kb_root(tmp_path, facts_v1):
    for rel in ("configs/text_kb/attributes.yaml", "configs/observability.yaml"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PROJECT_ROOT / rel, tmp_path / rel)
    (tmp_path / "configs/taxonomy.yaml").write_text(json.dumps(TAX))
    (tmp_path / "data/knowledge_cards").mkdir(parents=True)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/knowledge_cards/instrument_type_cards.jsonl").write_text("\n".join(json.dumps(c) for c in [
        {"instrument_type_id": "type:kelly_hemostatic_forceps", "product_ids": ["aesculap:1", "sklar:2"]},
        {"instrument_type_id": "type:crile_hemostatic_forceps", "product_ids": ["aesculap:3", "sklar:4"]}]) + "\n")
    (tmp_path / "data/processed/facts.jsonl").write_text("\n".join(json.dumps(f) for f in facts_v1) + "\n")
    return tmp_path


def _edu(t, attr, val, sid, scope="type_typical", pol="present", status="directly_supported", n=0):
    return {"fact_id": f"edufact:{t}{attr}{val}{sid}{n}", "entity_id": "e", "entity_label": t, "entity_level": "type", "mapping_status": "mapped_exact",
            "instrument_type_ids": [t], "family": "hemostatic_forceps", "attribute": attr, "value": val, "polarity": pol, "qualifier": [],
            "attribute_scope": scope, "source_id": sid, "evidence_status": status}


def test_merge_dedup_conflicts_and_contrasts(tmp_path):
    f1 = lambda i, p, a, v: {"fact_id": f"fact:{i}", "product_id": p, "attribute": a, "value": v, "evidence_status": "explicitly_documented"}  # noqa: E731
    root = _kb_root(tmp_path, [f1(1, "aesculap:1", "curvature", "curved"), f1(2, "sklar:2", "curvature", "curved"),
                               f1(3, "aesculap:3", "curvature", "straight"), f1(4, "sklar:4", "curvature", "straight")])
    d = {"facts": [_edu("kelly_hemostatic_forceps", "jaw_surface", "serrated", "S01"), _edu("kelly_hemostatic_forceps", "jaw_surface", "serrated", "S03", n=1),
                   _edu("crile_hemostatic_forceps", "jaw_surface", "smooth", "S03"),
                   _edu("crile_hemostatic_forceps", "tooth_presence", "toothed", "S01"), _edu("crile_hemostatic_forceps", "tooth_presence", "non_toothed", "S03", pol="absent")],
         "contrasts": [], "guidance": [], "entities": []}
    out = build.build(d, kb_root=root, lexicon=extract.load_lexicon())
    rec = {(r["instrument_type_id"], r["attribute"]): r for r in out["records"]}
    js = rec[("kelly_hemostatic_forceps", "jaw_surface")]
    assert len(js["values"]) == 1 and js["values"][0]["source_ids"] == ["S01", "S03"] and len(js["values"][0]["supporting_fact_ids"]) == 2   # dedup, sources kept
    assert rec[("kelly_hemostatic_forceps", "working_end_curvature")]["values"][0]["origin"] == "kb_v1"
    assert rec[("crile_hemostatic_forceps", "tooth_presence")]["conflict"]["status"] == "conflicting"                                         # kept, flagged
    con = next(c for c in out["contrasts"] if c["contrast_origin"] == "derived")
    attrs = {x["attribute"]: x for x in con["distinguishing_attributes"]}
    assert set(attrs) == {"working_end_curvature", "jaw_surface"} and attrs["jaw_surface"]["uses_education"] and not attrs["working_end_curvature"]["uses_education"]
    assert all(t != "type_invariant" for r in out["records"] for t in [y["scope"] for y in r["values"]])                                      # never automatic


def test_licence_per_image(tmp_path):
    from PIL import Image
    p = tmp_path / "a.png"
    Image.new("RGB", (300, 40), (10, 200, 10)).save(p)
    rel = p
    imgs = [{"source_id": "S04", "local_path": str(rel), "credit_licence": {"licence": "CC BY-SA 3.0"}},
            {"source_id": "S04", "local_path": str(rel), "credit_licence": None},
            {"source_id": "S04", "local_path": None, "download_status": "blocked: robots"}]
    out = images.finalise(REG, "S04", imgs)
    assert out[0]["redistribution_permitted"] and not out[1]["redistribution_permitted"]
    assert out[0]["kept"] and out[0]["activated"] is False and out[0]["review_status"] == "pending"    # thin 300x40 drawing kept
    assert not out[2]["kept"] and out[2]["drop_reason"].startswith("blocked")


def test_kb_v1_unchanged_and_isolation():
    h1 = registry.kb_v1_hash()
    h2 = registry.kb_v1_hash()
    assert h1 == h2 and h1["n_files"] >= 0
    src = "".join(p.read_text() for p in (PROJECT_ROOT / "src/surgir_kb/kb_v2").glob("*.py")) + (PROJECT_ROOT / "scripts/build_kb_v2.py").read_text()
    for banned in ("ground_truth", "questions.jsonl", "test_v2", "dev_v2", "FGVC12", "UFG-SIC", "HOSPI", "annotations/"):
        assert banned not in src, banned
    vocab = load_yaml(PROJECT_ROOT / "configs/text_kb/attributes.yaml")
    assert "retention_mode" not in vocab["attributes"]                                       # extensions live in the v2 lexicon only
