"""KB v3 offline tests: unified registry and permission isolation, local PDF registration and section selection,
catalog vs textbook handling, claims (fact de-duplication), type mapping, attribute scope, image-product association,
conflicts kept, evidence integrity, cache / resume, metrics compatibility, and isolation from KB v1, KB v2, the
benchmark, GT and test_v2. No network, no real model."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from surgir_kb.common.core import PROJECT_ROOT, read_jsonl, write_jsonl
from surgir_kb.kb_v2 import build, extract, llm_extract, local_books, permissions, registry
from surgir_kb.kb_v3 import documents, fusion, metrics, sources, web

REG = sources.load()
TAX = {"families": {}, "types": [
    {"id": "kelly_hemostatic_forceps", "name": "Kelly Hemostatic Forceps", "family": "hemostatic_forceps", "match": "kelly", "require": "forceps|clamp"},
    {"id": "crile_hemostatic_forceps", "name": "Crile Hemostatic Forceps", "family": "hemostatic_forceps", "match": "crile"},
    {"id": "mayo_scissors", "name": "Mayo Scissors", "family": "scissors", "aliases": ["Mayo Dissecting Scissors"]},
    {"id": "metzenbaum_scissors", "name": "Metzenbaum Scissors", "family": "scissors"},
    {"id": "bonn_forceps", "name": "Bonn Forceps", "family": "thumb_forceps"}]}
TI = extract.TypeIndex(TAX)
CONFIRMED = {"T01": {"local_extraction": "allowed", "self_hosted_processing": "allowed", "third_party_llm": "not_allowed", "basis": "user copy",
                     "confirmed_by": "user", "confirmed_at": "2026-12-01"}}


# ------------------------------------------------------------------------------------------------ registry / permissions
def test_unified_registry_is_append_only_and_grouped():
    assert set(registry.load_full_registry()["sources"]) < set(REG["sources"])              # v3 only adds
    assert {"S15", "T01", "T10"} <= set(REG["sources"]) and REG["sources"]["S08"]["chapter_urls"]
    assert all(sources.group_of(REG, s) for s in REG["sources"] if s != "S12")
    assert REG["groups"]["blocked"] == ["S06", "S07", "S14"]
    rows = sources.unified_rows(REG, {})
    need = {"source_id", "source_type", "source_domain", "source_url", "document_title", "authors", "publisher", "publication_year", "isbn", "doi",
            "local_path", "content_hash", "page_count", "selected_sections", "access_status", "license_status", "permission_basis", "extraction_status"}
    assert all(need <= set(r) for r in rows) and {r["source_id"] for r in rows} >= {"M01", "M02", "M03", "T10", "S15"}
    for mid in ("M01", "M02", "M03"):                       # audited terms: copyright, no AI clause -> user LLM policy
        m = REG["manufacturers"][mid]
        assert m["licence"]["basis"] and m["licence"]["evidence"] and m["terms_urls"]
        assert m["licence"]["third_party_llm_licence"] == "unclear" and "user instruction" in m["licence"]["third_party_llm_basis"]
        assert permissions.decide(mid, m, "third_party", {})["allowed"] and permissions.decide(mid, m, "self_hosted", {})["allowed"]
        row = next(r for r in rows if r["source_id"] == mid)
        assert row["permissions"]["third_party_llm"] == "allowed" and row["permissions"]["redistribution"] == "not_allowed"
        assert "licence finding: unclear" in row["permission_basis"]


def test_permission_isolation():
    s = REG["sources"]
    assert not permissions.decide("T01", s["T01"], "self_hosted", {})["allowed"]           # user copy: needs a confirmed entry
    assert permissions.decide("T01", s["T01"], "self_hosted", CONFIRMED)["allowed"]
    assert not permissions.decide("T01", s["T01"], "third_party", {})["allowed"]           # local extraction still needs confirmation
    d = permissions.decide("T01", s["T01"], "third_party", CONFIRMED)                      # user LLM policy (no explicit AI ban)
    assert d["allowed"] and "user LLM policy" in d["reason"] and s["T01"]["licence"]["third_party_llm_licence"] == "not_allowed"
    assert permissions.decide("T06", s["T06"], "third_party", {})["allowed"]               # CC BY 4.0 book
    assert not permissions.decide("T10", s["T10"], "self_hosted", {})["allowed"]           # awaiting a legal local file
    assert permissions.decide("S15", s["S15"], "third_party", {})["allowed"]               # EyeRounds: no AI clause -> user policy
    assert not permissions.decide("S05", s["S05"], "third_party", {})["allowed"]           # WPI: transmission / upload prohibited
    assert permissions.decide("S15", s["S15"], "self_hosted", {})["allowed"]
    for ep in ("self_hosted", "third_party"):
        assert not permissions.decide("S06", s["S06"], ep, {})["allowed"]                  # AORN stays excluded
    assert sources.permission_summary(REG, "S15", {})["image_reuse"] == "not_allowed"
    assert sources.permission_summary(REG, "T01", {})["local_extraction"] == "awaiting_user_confirmation"
    for bad in ("S06", "S05", "T10"):                     # the policy can never open an explicit ban, a blocked source or a missing file
        with pytest.raises(ValueError):
            sources.apply_llm_policy({"decided_by": "test", "third_party_llm_allowed": [bad], "not_changed": {"S05": "x"}},
                                     dict(REG["sources"]), {})


# ------------------------------------------------------------------------------------------------ local PDFs
def _pdf(path: Path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    body = ("The Kelly forceps has ring handles, a box joint and a ratchet lock. Its jaws are straight or curved with transverse serrations. "
            "The shank is long and the tips are blunt. ") * 4
    for title, text in (("1.1 Forceps", body), ("1.2 Patient Positioning", "Place the patient supine. " * 40),
                        ("1.3 Instruments for the Procedure", "Forceps, scissors, clamp. " * 3)):
        p = doc.new_page()
        p.insert_text((50, 60), title, fontsize=14, fontname="helv")
        p.insert_textbox(pymupdf.Rect(50, 90, 550, 760), text, fontsize=10)
    doc.set_toc([[1, "1.1 Forceps", 1], [1, "1.2 Patient Positioning", 2], [1, "1.3 Instruments for the Procedure", 3]])
    doc.save(path)


def test_local_pdf_registration_and_section_selection(tmp_path, monkeypatch):
    pdf = tmp_path / "book.pdf"
    _pdf(pdf)
    monkeypatch.setattr(local_books, "REG", tmp_path / "books.jsonl")
    monkeypatch.setattr(local_books, "OUT", tmp_path / "derived_local")
    cfg = dict(REG["v3"], local_dir=str(tmp_path), storage={k: str(tmp_path / k) for k in ("derived", "images", "releases", "manifests")})
    doc = dict(cfg["documents"]["T01"], file="book.pdf", selection={"mode": "toc", "include": ["Forceps"], "candidates": ["Instruments"],
                                                                    "structural_check": True})
    cfg["documents"] = dict(cfg["documents"], T01=doc)
    reg = dict(REG, v3=cfg, sources=dict(REG["sources"], T01=dict(REG["sources"]["T01"], document=doc)))
    before = pdf.read_bytes()
    r = documents.register(reg, "T01", {}, TI)
    assert r["status"] == "registered_awaiting_permission" and not (tmp_path / "derived_local" / "T01").exists()
    r = documents.register(reg, "T01", CONFIRMED, TI)
    assert r["status"] == "parsed" and r["page_count"] == 3 and pdf.read_bytes() == before            # original untouched
    secs = read_jsonl(tmp_path / "derived" / "T01" / "sections.jsonl")
    st = {s["title"]: s["status"] for s in secs}
    assert st["1.1 Forceps"] == "selected" and st["1.3 Instruments for the Procedure"] == "rejected"  # list without structure
    assert "1.2 Patient Positioning" not in st                                                        # never a candidate
    segs = read_jsonl(tmp_path / "derived_local" / "T01" / "segments.jsonl")
    assert segs and all(s["page"] == 1 and s["section_title"] == "1.1 Forceps" and s["content_hash"] and s["permission_status"] for s in segs)
    assert len(read_jsonl(local_books.REG)) == 1                                                      # re-registration replaces


def _blk(text, y, x0=72.0, size=14.0, page=0, col=0, bold=False, h=15.6, n=1):
    lines = [{"text": text, "size": size, "bold": bold, "bbox": [x0, y + i * (h + 8.6), 500.0, y + i * (h + 8.6) + h]} for i in range(n)]
    return {"text": text, "lines": lines, "bbox": [x0, y, 500.0, lines[-1]["bbox"][3]], "size": size, "col": col, "page": page}


def test_paragraph_lines_merge_into_segments():
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    doc.new_page()
    y = iter(range(100, 2000, 24))                                        # one printed line per block, 8.4 pt gaps
    blocks = [_blk("Ratchet is meant for the tight holding of the tissue. In some instruments it may", next(y)),
              _blk("not be present (e.g. cheatle's forcep, scissors) where free movement is required.", next(y)),
              _blk("BABCOCK FORCEP", next(y) + 10, bold=True),
              _blk("V. Clamps: like Bulldog vascular clamp, Doyen's clamp,", next(y) + 20, n=2),
              _blk("Payer's crushing clamp, etc", next(y) + 44, x0=108.0),
              _blk("VI. Retractors: like Morris retractor", next(y) + 44),
              _blk("Uses:", next(y) + 60, bold=True),
              _blk("It is used to hold the bowel.", next(y) + 60),
              _blk("Fig. 3-4 Babcock forceps", next(y) + 60),
              _blk("Shaft: long and straight", next(y) + 120)]                  # after a paragraph gap: a new segment
    sec = {"status": "selected", "title": "pages 4-24", "section_id": "s1", "kind": "instrument_text", "blocks": blocks}
    segs = documents.segments_for("T01", doc, [sec], {}, "x")
    txt = [x["text"] for x in segs]
    assert txt[0].endswith("it may not be present (e.g. cheatle's forcep, scissors) where free movement is required.")
    assert "V. Clamps: like Bulldog vascular clamp, Doyen's clamp, Payer's crushing clamp, etc" in txt       # run-on after a comma
    assert "VI. Retractors: like Morris retractor" in txt                                                  # a list item starts anew
    uses = next(x for x in segs if x["text"].startswith("It is used"))
    assert uses["heading_path"] == ["pages 4-24", "BABCOCK FORCEP", "Uses:"] and uses["section_entity"] == "BABCOCK FORCEP"
    assert any(x["kind"] == "caption" and x["text"].startswith("Fig. 3-4") for x in segs) and txt[-1] == "Shaft: long and straight"
    rows = [_blk("MAYO SCISSORS 5 1/2\" CURVED", 100), _blk("MAYO SCISSORS 7\" STRAIGHT", 124)]              # catalog rows never join
    cat = documents.segments_for("T05", doc, [dict(sec, blocks=rows)], {}, "x", re.compile(r"\b\d{2}-\d{1,4}\b"))
    assert len(cat) == 2
    doc.new_page()                                                  # a sentence running on over a page break joins
    brk = [_blk("Toothed forceps are used when holding skin. Smooth", 700),
           _blk("forceps are used to hold viscera which might be", 72, page=1), _blk("punctured by teeth.", 96, page=1),
           _blk("Needle holders are locking.", 150, page=1)]
    seg = documents.segments_for("T03", doc, [dict(sec, blocks=brk)], {}, "x")
    assert seg[0]["text"] == "Toothed forceps are used when holding skin. Smooth forceps are used to hold viscera which might be punctured by teeth."
    assert seg[0]["page"] == 1 and seg[0]["bbox"][1] == 700 and seg[0]["continued_on"][0]["page"] == 2
    assert seg[0]["locator"].startswith("pdf:page=1;bbox=[") and ";continued_page=2;continued_bbox=[" in seg[0]["locator"]
    assert [x["text"] for x in seg[1:]] == ["Needle holders are locking."]
    soft = [_blk("The Metzen­", 700), _blk("baum scissors are dam­ aged by paper.", 72, page=1)]   # soft hyphens (T08)
    assert documents.segments_for("T08", doc, [dict(sec, blocks=soft)], {}, "x")[0]["text"] == "The Metzenbaum scissors are damaged by paper."
    capital = [_blk("The ratchet holds the tissue", 700), _blk("Scissors have no ratchet.", 72, page=1)]
    assert len(documents.segments_for("T03", doc, [dict(sec, blocks=capital)], {}, "x")) == 2     # no run-on: two segments


def test_generic_entities_and_eyerounds_duplicates():
    for name in ("surgical instrument", "surgical instrument having finger bows", "Instruments", "a typical surgical instrument"):
        assert llm_extract.GENERIC_ENTITY.match(name)
    assert not llm_extract.GENERIC_ENTITY.match("Babcock forceps") and not llm_extract.GENERIC_ENTITY.match("Instrumentation set")
    assert TI.map("Hemostats", [])["family"] == "hemostatic_forceps" and TI.map("swab holding forceps", [])["family"] == "sponge_forceps"
    cap = "<p><strong>Bonn Forcep .12 Teeth{}</strong><br/>(aka Bonn Forceps)<br/>catalog number: Storz E1809</p>"
    html = ("<html><body><main><h2>Top Tray</h2><figure><img src='a.jpg'><figcaption>" + cap.format("") + "</figcaption></figure>"
            "<figure><img src='b.jpg'><figcaption>" + cap.format(" (Enlarged)") + "</figcaption></figure></main></body></html>").encode()
    segs, imgs = web.parse_eyerounds(html, "https://eyerounds.org/tutorials/instruments/x/index.htm")
    assert len(segs) == 1 and len(imgs) == 2                              # one caption segment; both images stay as metadata
    segs, _ = web.parse_eyerounds(html.replace(b" (Enlarged)", b" - Enlarged"), "https://eyerounds.org/tutorials/instruments/x/index.htm")
    assert len(segs) == 1


def test_structural_check():
    assert documents.structural_check("forceps scissors clamp " + "the jaws and handle with a ratchet lock and box joint " * 20)["passes"]
    assert not documents.structural_check("Place the patient supine and prepare the field. " * 30)["passes"]


# ------------------------------------------------------------------------------------------------ catalogs
def test_catalog_rows_and_image_association(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((40, 110), "STD", fontsize=9)
    p.insert_text((40, 140), "11-26", fontsize=9)
    p.insert_text((220, 140), 'METZENBAUM SCISSORS 5 1/2" CURVED', fontsize=9)      # the base-14 font has no fraction glyphs
    p.insert_text((40, 170), "11-27", fontsize=9)
    p.insert_text((220, 170), 'METZENBAUM SCISSORS 7" STRAIGHT', fontsize=9)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 200), 0)
    pix.set_rect(pix.irect, (200, 200, 200))
    pix.set_rect(pymupdf.IRect(20, 40, 40, 160), (90, 90, 90))           # an instrument-like shape (a single-colour raster is skipped)
    p.insert_image(pymupdf.Rect(450, 300, 500, 500), pixmap=pix)
    p.insert_text((415, 400), "11-99", fontsize=9)                       # an SKU label right next to the photo
    rx = re.compile(r"\b\d{2}-\d{1,4}\b")
    prods, labels = documents.catalog_table_rows("T05", p, rx, "ELMED")
    by = {x["sku"]: x for x in prods}
    assert by["11-26"]["specs"]["overall_length_mm"] == 139.7 and by["11-26"]["specs"]["working_end_curvature"] == "curved"
    assert by["11-27"]["association"] == "same_row" and by["11-26"]["variant"] == "standard"
    assert [x["sku"] for x in labels] == ["11-99"] and "11-99" not in by                               # a photo label is not a table row
    imgs = documents.catalog_images("T05", doc, 0, prods, labels, {"manufacturer": "ELMED", "catalog": {}}, {"image_reuse": "not_allowed"}, tmp_path)
    assert imgs[0]["association_basis"] == "sku_label_adjacent" and imgs[0]["product_ids"] == ["ELMED:11-99"]
    assert imgs[0]["stored"] is False and imgs[0]["activated"] is False                               # licence: no copy kept


def test_single_colour_layers_skipped_and_images_stored_as_placed(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    import io
    from PIL import Image
    doc = pymupdf.open()
    p = doc.new_page(width=400, height=400)
    shadow = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 120), 1)        # all-black RGB + soft mask (drop shadow)
    shadow.set_rect(shadow.irect, (0, 0, 0, 120))
    p.insert_image(pymupdf.Rect(40, 40, 200, 280), pixmap=shadow)
    im = Image.new("RGB", (120, 60), (255, 0, 0))
    im.paste((0, 0, 255), (60, 0, 120, 30))                                         # asymmetric: top-right quadrant blue
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    p.insert_image(pymupdf.Rect(45, 45, 195, 275), stream=buf.getvalue(), rotate=90)
    infos = documents.visible_images(p)
    assert len(infos) == 1 and documents.skipped_images(p) == {"single_colour_layer": 1}
    info = infos[0]
    ex = doc.extract_image(info["xref"])
    rec = documents.store_image(doc, info, ex, "a" * 64, tmp_path)
    assert rec["placement_on_page"] == "rotated_90_ccw" and rec["stored_orientation"] == "as_placed_on_page"
    stored = Image.open(rec["local_path"]).convert("RGB")
    page = Image.open(io.BytesIO(p.get_pixmap(clip=pymupdf.Rect(info["bbox"]), dpi=72).tobytes("png"))).convert("RGB").resize(stored.size)
    assert stored.size == (60, 120)
    diff = sum(abs(a - b) for a, b in zip(stored.tobytes(), page.tobytes())) / (60 * 120 * 3)
    assert diff < 10                                                                # same orientation as on the page


def test_soft_mask_applied_over_white_and_line_art_kept(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    import numpy as np
    from PIL import Image
    doc = pymupdf.open()
    p = doc.new_page(width=400, height=400)
    cut = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 60), 1)          # cut-out photo: black outside, transparent
    cut.set_rect(cut.irect, (0, 0, 0, 0))
    cut.set_rect(pymupdf.IRect(20, 20, 80, 40), (200, 30, 30, 255))
    p.insert_image(pymupdf.Rect(20, 20, 120, 80), pixmap=cut)
    line = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 60), 1)         # one-colour line art drawn in the mask
    line.set_rect(line.irect, (0, 0, 0, 0))
    line.set_rect(pymupdf.IRect(10, 28, 90, 32), (0, 0, 0, 255))
    p.insert_image(pymupdf.Rect(200, 20, 300, 80), pixmap=line)
    icon = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 90, 90), 0)              # many pixels, drawn as a 30 pt badge
    icon.set_rect(icon.irect, (40, 40, 40))
    icon.set_rect(pymupdf.IRect(10, 10, 50, 50), (200, 200, 200))
    p.insert_image(pymupdf.Rect(350, 20, 380, 50), pixmap=icon)
    infos = sorted(documents.visible_images(p), key=lambda i: i["bbox"][0])
    assert len(infos) == 2 and documents.skipped_images(p) == {"small_icon": 1}     # sharp mask: a drawing, kept
    rec = documents.store_image(doc, infos[0], doc.extract_image(infos[0]["xref"]), "b" * 64, tmp_path)
    arr = np.asarray(Image.open(rec["local_path"]).convert("RGB"))
    assert rec["soft_mask"].startswith("applied_over_white") and rec["local_path"].endswith("_on_white.png")
    assert arr[5, 5].tolist() == [255, 255, 255] and arr[30, 50].tolist() == [200, 30, 30]   # background white, not black


def test_catalog_variants_never_become_type_level(tmp_path, monkeypatch):
    d = tmp_path / "T05"
    rows = [{"product_id": f"ELMED:{k}", "sku": k, "source_id": "T05", "description": "METZENBAUM SCISSORS", "instrument_type_ids": ["metzenbaum_scissors"],
             "mapping_status": "mapped_exact", "locator": "pdf:page=6", "specs": {"working_end_curvature": c}} for k, c in (("1", "curved"), ("2", "straight"))]
    rows.append({"product_id": "ELMED:3", "sku": "3", "source_id": "T05", "description": "MAYO SCISSORS", "instrument_type_ids": ["mayo_scissors"],
                 "mapping_status": "mapped_exact", "locator": "pdf:page=6", "specs": {"working_end_curvature": "curved"}})
    write_jsonl(d / "products.jsonl", rows)
    reg = dict(REG, groups=dict(REG["groups"], manufacturer_catalog=["T05"]), v3=dict(REG["v3"], storage={"derived": str(tmp_path)}))
    facts = fusion.catalog_bundle(reg, TI)["facts"]
    scopes = {(f["instrument_type_ids"][0], f["value"]): f["attribute_scope"] for f in facts}
    assert scopes[("metzenbaum_scissors", "curved")] == "variant_specific" and scopes[("metzenbaum_scissors", "straight")] == "variant_specific"
    assert scopes[("mayo_scissors", "curved")] == "sku_specific"                                       # one product never makes it typical


def test_catalog_text_never_states_type_level_facts():
    src = dict(REG["sources"]["T05"])
    chunk = {"chunk_id": "c", "segments": ["seg:T05:p6:x"], "knowledge_kind": "instrument_text"}
    seg = {"segment_id": "seg:T05:p6:x", "source_id": "T05", "heading_path": ["Scissors"], "locator": "pdf:page=6", "text": "Mayo scissors have curved blades."}
    inst = {"name": "Mayo scissors", "facts": [{"attribute": "working_end_curvature", "value": "curved", "scope": "typical",
                                                "quote": "Mayo scissors have curved blades", "segment_id": seg["segment_id"]}],
            "products": [{"product_name": "Mayo", "sku": "11-99", "quote": "Mayo scissors have curved blades", "segment_id": seg["segment_id"]}]}
    schema = llm_extract.load_schema(PROJECT_ROOT / "configs/kb_v3/llm_schema_v2.yaml")
    facts, rej, *_ , products, sets = llm_extract.validate_instrument(inst, chunk, {seg["segment_id"]: seg}, TI, schema, "T05", src, extract.load_lexicon(), "mock/m")
    assert facts[0]["attribute_scope"] == "product_specific"
    assert not products and rej[-1]["reason"] == "product:sku_not_in_quote"                         # evidence integrity


def test_invariant_scope_needs_universal_wording():
    src = dict(REG["sources"]["S03"])
    seg = {"segment_id": "s1", "source_id": "S03", "heading_path": ["Kelly"], "locator": "html", "text": "All Kelly forceps have a ratchet. Kelly forceps have serrated jaws."}
    chunk = {"chunk_id": "c", "segments": ["s1"]}
    schema = llm_extract.load_schema(PROJECT_ROOT / "configs/kb_v3/llm_schema_v2.yaml")
    inst = {"name": "Kelly forceps", "facts": [
        {"attribute": "locking_mechanism", "value": "ratchet", "scope": "invariant", "quote": "All Kelly forceps have a ratchet", "segment_id": "s1"},
        {"attribute": "jaw_surface", "value": "serrated", "scope": "invariant", "quote": "Kelly forceps have serrated jaws", "segment_id": "s1"},
        {"attribute": "jaw_surface", "value": "smooth", "scope": "typical", "quote": "Kelly forceps have smooth jaws", "segment_id": "s1"}]}
    facts, rej, *_ = llm_extract.validate_instrument(inst, chunk, {"s1": seg}, TI, schema, "S03", src, extract.load_lexicon(), "mock/m")
    sc = {f["attribute"]: f["attribute_scope"] for f in facts}
    assert sc == {"locking_mechanism": "type_invariant", "jaw_surface": "type_typical"}
    assert rej[0]["reason"] == "quote_not_found_verbatim"                                              # invented quote rejected


# ------------------------------------------------------------------------------------------------ web
def test_eyerounds_structured_parse_and_aliases(tmp_path):
    html = b"""<html><head><title>EyeRounds.org: Cataract Instrument Tray</title></head><body><main><h2>Top Tray</h2><h3>Forceps</h3>
    <figure><img src='full/Bonn.jpg' alt='Bonn'><figcaption><p><strong>Bonn Forcep .12 Teeth</strong><br/>(aka Bonn Forceps)<br/>catalog number: Storz E1809</p>
    <p>Typical Use(s): holding tissue</p></figcaption></figure>
    <figure><img src='full/Bonn-close.jpg' alt='x'><figcaption><p><strong>Bonn Forcep .12 Teeth - Enlarged</strong></p></figcaption></figure>
    <a href='Colibri.JPG'>Colibri Forceps 4.25" Close Up</a></main></body></html>"""
    segs, imgs = web.parse_eyerounds(html, "https://eyerounds.org/tutorials/instruments/phaco/index.htm")
    assert segs[0]["aliases"] == ["Bonn Forceps"] and segs[0]["catalog_number"] == "Storz E1809"
    assert [i["image_type"] for i in imgs] == ["full_instrument_photograph", "part_closeup", "part_closeup"]
    assert imgs[1]["item_label"] == "Bonn Forcep .12 Teeth" and not any(i["stored"] for i in imgs)  # metadata only
    d = tmp_path / "web"
    write_jsonl(d / "segments.jsonl", segs)
    reg = dict(REG, v3=dict(REG["v3"], storage={"derived": str(tmp_path)}))
    b = fusion.eyerounds_bundle(reg, TI)
    assert b["aliases"][0]["alias"] == "Bonn Forceps" and b["aliases"][0]["relation"] == "synonym"
    assert b["products"][0]["product_id"] == "Storz:E1809"


# ------------------------------------------------------------------------------------------------ fusion / claims / conflicts
def _fact(fid, sid, t, attr, val, scope="type_typical", status="directly_supported", **kw):
    return {"fact_id": fid, "entity_id": f"e:{sid}", "entity_label": t, "entity_level": "type", "mapping_status": "mapped_exact",
            "instrument_type_ids": [t], "attribute": attr, "value": val, "polarity": "present", "qualifier": [], "attribute_scope": scope,
            "source_id": sid, "evidence_status": status, "extraction_method": kw.pop("method", "llm:x"), **kw}


def test_claims_deduplicate_and_conflicts_are_kept(monkeypatch):
    monkeypatch.setattr(build, "v1_records", lambda kb_root=None: {})
    facts = [_fact("f1", "T01", "kelly_hemostatic_forceps", "locking_mechanism", "ratchet", method="rules:x"),
             _fact("f2", "T01", "kelly_hemostatic_forceps", "locking_mechanism", "ratchet"),          # same sentence, other method
             _fact("f3", "T06", "kelly_hemostatic_forceps", "locking_mechanism", "ratchet"),
             _fact("f4", "T02", "crile_hemostatic_forceps", "working_end_curvature", "curved"),
             _fact("f5", "T03", "crile_hemostatic_forceps", "working_end_curvature", "straight")]
    for f in facts:
        f["method_family"] = f["extraction_method"].split(":")[0]
    built = build.build({"facts": facts, "contrasts": [], "guidance": [], "entities": []}, lexicon=fusion.lexicon_v3())
    cl = fusion.claims(built["records"], {f["fact_id"]: f for f in facts}, {})
    rat = [c for c in cl if c["value"] == "ratchet"]
    assert len(rat) == 1 and rat[0]["independent_sources"] == 2 and rat[0]["methods"] == ["llm", "rules"]
    conf = [r for r in built["records"] if r["conflict"]]
    assert conf and {y["value"] for y in conf[0]["values"]} == {"curved", "straight"}                 # both sides kept
    kept = fusion.apply_claim_decisions([dict(f) for f in facts], {rat[0]["claim_id"]: "reject"})
    assert {f["fact_id"] for f in kept} == {"f4", "f5"}


def test_veterinary_needs_corroboration():
    vet = _fact("v1", "S08", "kelly_hemostatic_forceps", "pattern_weight", "heavy", source_domain="veterinary")
    vet2 = _fact("v2", "S08", "crile_hemostatic_forceps", "pattern_weight", "delicate", source_domain="veterinary")
    hum = _fact("h1", "T01", "crile_hemostatic_forceps", "pattern_weight", "delicate", source_domain="human", source_trust="professional_education")
    fusion.corroborate([vet, vet2, hum], {})
    assert vet["corroboration"] == "uncorroborated" and vet["evidence_status"] == "pending_review" and vet["can_refute"] is False
    assert vet2["corroboration"] == "corroborated_by_human_source" and vet2["evidence_status"] == "directly_supported"


def test_metrics_text_values_never_decide(tmp_path):
    rec = lambda t, a, v, origin, g="meso": {"record_id": f"{t}|{a}", "instrument_type_id": t, "attribute": a, "visual_granularity": g,  # noqa: E731
                                             "values": [{"value": v, "polarity": "present", "scope": "type_typical", "origin": origin,
                                                         "supporting_fact_ids": [f"{t}{a}"]}]}
    recs = [rec("mayo_scissors", "working_end_geometry", "long blades", "education"), rec("metzenbaum_scissors", "working_end_geometry", "short", "education"),
            rec("kelly_hemostatic_forceps", "tooth_pattern", "1x2", "kb_v1", "fine"), rec("crile_hemostatic_forceps", "tooth_pattern", "2x3", "kb_v1", "fine")]
    write_jsonl(tmp_path / "knowledge_records.jsonl", recs)
    write_jsonl(tmp_path / "educational_facts.jsonl", [{"fact_id": "mayo_scissorsworking_end_geometry", "evidence_status": "directly_supported"},
                                                       {"fact_id": "metzenbaum_scissorsworking_end_geometry", "evidence_status": "directly_supported"}])
    write_jsonl(tmp_path / "contrastive_cards.jsonl", [])
    write_jsonl(tmp_path / "observation_guidance.jsonl", [])
    fam = {"mayo_scissors": "scissors", "metzenbaum_scissors": "scissors", "kelly_hemostatic_forceps": "h", "crile_hemostatic_forceps": "h"}
    m = metrics.metrics(tmp_path, sorted(fam), fam, "all", {"working_end_geometry", "tooth_pattern"})
    assert m["8b_pairs_separable_any"] == 1 and m["9_pairs_separable_only_fine_or_micro"] == 1           # only the KB v1 codes decide


# ------------------------------------------------------------------------------------------------ cache / resume
def test_cache_resume_after_interruption(tmp_path):
    calls = []

    def responder(system, user):
        calls.append(1)
        if "Verdict" in system or "verdict" in system:
            return json.dumps({"verdict": "supported"})
        seg = re.search(r"\[(seg:[^\]]+)\]", user).group(1)
        return json.dumps({"instruments": [{"name": "Kelly", "facts": [{"attribute": "locking_mechanism", "value": "ratchet", "scope": "typical",
                                                                        "quote": "has a ratchet", "segment_id": seg}]}]})
    segs = [{"segment_id": "seg:S03:1:a", "source_id": "S03", "kind": "p", "locator": "h", "heading_path": ["Kelly"], "section_entity": "Kelly",
             "text": "The Kelly forceps has a ratchet."}]
    cfg = {"extraction_backend": "mock", "llm": {"provider": "mock", "model_name": "mock"}, "cache_dir": str(tmp_path / "cache"),
           "output_version": "v3_test", "prompt": "kb_v3_llm_facts_v2", "schema": "configs/kb_v3/llm_schema_v2.yaml"}
    llm_extract.run(cfg, REG, segs, ["S03"], execute=True, responder=responder, out_root=tmp_path, log=lambda *_: None)
    n = len(calls)
    (tmp_path / "v3_test" / "run_manifest.json").unlink()                     # an interrupted run has no manifest yet
    man = llm_extract.run(cfg, REG, segs, ["S03"], execute=True, responder=responder, out_root=tmp_path, log=lambda *_: None)
    assert len(calls) == n and man["from_cache"] == 1 and man["prompt_version"] == "kb_v3_llm_facts_v2"
    assert man["schema_version"] == "kb_v3_llm_schema_v2"


# ------------------------------------------------------------------------------------------------ isolation
def test_kb_v3_storage_is_separate_from_kb_v1_and_kb_v2():
    st = REG["v3"]["storage"]
    assert all(v.startswith("data/kb_v3") for v in st.values())
    assert not any(g.startswith("kb_v") for g in registry.KB_V1_GROUPS)
    assert Path(st["releases"]).resolve() != registry.storage(REG, "release").resolve()


def test_no_benchmark_gt_or_test_v2_access():
    """Static check: no KB v3 module or script reads test_v2, GT, annotations, benchmark images or experiment results;
    the only benchmark-side file used is the fixed type list (representatives.jsonl, type ids only)."""
    files = list((PROJECT_ROOT / "src/surgir_kb/kb_v3").glob("*.py")) + [PROJECT_ROOT / "scripts/build_kb_v3.py"]
    bad = re.compile(r"test_v2|dev_v2|/gt\b|_gt\.|annotations/|SurgIR_Bench/(?!knowledge/fineg_kb_v1/representatives\.jsonl)|results/", re.I)
    for f in files:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if bad.search(line) and "No benchmark image" not in line and "never a benchmark" not in line:
                raise AssertionError(f"{f.name}:{i}: {line.strip()}")


def test_release_guards_fix_mappings_and_hold_errata():
    def fact(label, tid, sid, seg="seg:x"):
        return {"entity_label": label, "instrument_type_ids": [tid], "mapping_status": "mapped_by_taxonomy_rule", "family": "f",
                "source_id": sid, "segment_id": seg, "evidence_status": "directly_supported"}
    b = {"facts": [fact("Coupland elevator", "periosteal_elevator", "T06"), fact("Molt periosteal elevator", "periosteal_elevator", "T06"),
                   fact("Elevator", "periosteal_elevator", "S01"),                                  # the T06 guard leaves other sources alone
                   fact("Spatula, cyclodialysis, double-ended Castroviejo", "castroviejo_scissors", "S15"),
                   fact("Castroviejo corneal scissors", "castroviejo_scissors", "S15"),
                   fact("Scissor, eye angular probe points", "surgical_probe", "S15"),
                   fact("Backhaus Towel Clamps", "backhaus_towel_clamp", "S08", "seg:S08:b1f39c:0018:aa406616"),
                   fact('Utility (Eye Angled Blades Probe Points) 4-1/2"', "surgical_probe", "S15"), fact("Bowman Probes", "surgical_probe", "S15"),
                   fact("Lane's tissue forceps", "bone_holding_forceps", "T02"), fact("Lane bone holding forceps", "bone_holding_forceps", "S09"),
                   dict(fact("Dean Periosteotome", "osteotome", "S15"), instrument_type_ids=["osteotome", "periosteal_elevator"], mapping_status="ambiguous"),
                   dict(fact("19 Gage Curved Lacrymal Cannula", "ophthalmic_cannula", "S15"), attribute_scope="type_typical"),
                   dict(fact("Moria Tying Curved", "ophthalmic_tying_forceps_other", "S15"), attribute_scope="variant_specific"),
                   dict(fact("Curved cannula", "ophthalmic_cannula", "S11"), attribute_scope="type_typical")],
         "contrasts": [{"source_id": "T06", "subject_label": "Cryer elevator", "subject_type_ids": ["periosteal_elevator"],
                        "compared_labels": ["Cross Bar elevator"], "compared_type_ids": ["periosteal_elevator"]},
                       {"source_id": "S03", "subject_label": None, "subject_type_ids": ["castroviejo_scissors"], "compared_type_ids": []}],
         "entities": [{"label": "Apexo elevator", "type_ids": ["periosteal_elevator"], "status": "mapped_by_taxonomy_rule", "source_id": "T06", "family": "x"}]}
    res = fusion.apply_guards(b)
    f = b["facts"]
    assert f[0]["instrument_type_ids"] == [] and f[0]["mapping_status"] == "unmapped" and f[0]["mapping_guard"][0]["type"] == "periosteal_elevator"
    assert f[1]["instrument_type_ids"] == ["periosteal_elevator"] and f[2]["instrument_type_ids"] == ["periosteal_elevator"]
    assert f[3]["instrument_type_ids"] == [] and f[4]["instrument_type_ids"] == ["castroviejo_scissors"] and f[5]["instrument_type_ids"] == []
    assert f[6]["instrument_type_ids"] == ["backhaus_towel_clamp"] and f[6]["evidence_status"] == "pending_review" and "Edna" in f[6]["source_erratum"]
    c = b["contrasts"]
    assert c[0]["subject_type_ids"] == [] and c[0]["compared_type_ids"] == [] and c[1]["subject_type_ids"] == ["castroviejo_scissors"]   # no label: unjudged
    assert b["entities"][0]["status"] == "unmapped" and res["applied"]["erratum_facts"] == 1
    assert f[7]["instrument_type_ids"] == [] and f[8]["instrument_type_ids"] == []
    assert f[9]["instrument_type_ids"] == [] and f[10]["instrument_type_ids"] == ["bone_holding_forceps"]
    assert f[11]["instrument_type_ids"] == ["periosteal_elevator"] and f[11]["mapping_status"] == "ambiguous"   # still for review
    assert f[12]["attribute_scope"] == "product_specific" and f[12]["scope_guard"]["from"] == "type_typical"
    assert f[13]["attribute_scope"] == "variant_specific" and f[14]["attribute_scope"] == "type_typical"   # listed variants / other sources
    assert res["applied"]["scope_facts"] == 1


def test_v3_value_compatibility_never_decides_or_conflicts():
    from surgir_kb.kb_v2 import build
    ext = fusion.COMPATIBLE_V3
    assert not build.differ("working_end_type", {"prong"}, {"hook"}, ext) and build.differ("working_end_type", {"prong"}, {"hook"})
    assert not build.differ("working_end_type", {"cutting_edge"}, {"blade"}, ext) and not build.differ("working_end_type", {"cutting_edge"}, {"jaws"}, ext)
    assert build.differ("working_end_type", {"blade"}, {"prong"}, ext) and build.differ("working_end_type", {"ring"}, {"jaws"}, ext)
    assert not build.differ("serration_coverage", {"partial"}, {"half_of_jaw"}, ext) and build.differ("serration_coverage", {"partial"}, {"full_jaw"}, ext)
    assert fusion.lexicon_v3()["compatible"] is ext
