"""KB v2 phase 2 offline tests: endpoint classification and the permission gate, LLM chunking / validation / mock run,
local textbooks, Wikimedia Commons parsing, review decisions with history, version metrics, phase-2 registry and
source audit signals. No network, no real model."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from surgir_kb.kb_v2 import audit_sources, commons, extract, llm_extract, local_books, permissions, registry, reviews, versions

REG = registry.load_full_registry()
TAX = {"families": {}, "types": [
    {"id": "kelly_hemostatic_forceps", "name": "Kelly Hemostatic Forceps", "family": "hemostatic_forceps", "match": "kelly", "require": "forceps|clamp",
     "aliases": ["Kelly Clamp"]},
    {"id": "crile_hemostatic_forceps", "name": "Crile Hemostatic Forceps", "family": "hemostatic_forceps", "match": "crile", "aliases": ["Crile Hemostat"]},
    {"id": "mayo_scissors", "name": "Mayo Dissecting Scissors", "family": "scissors", "match": "mayo", "require": "scissors", "aliases": ["Mayo Scissors"]}]}


def test_endpoint_classification():
    assert permissions.endpoint_class("http://127.0.0.1:8000/v1", "self_hosted")[0] == "self_hosted"
    assert permissions.endpoint_class("http://192.168.1.20:8000/v1", "self_hosted")[0] == "self_hosted"
    assert permissions.endpoint_class("http://gpu-box:8000/v1", "self_hosted")[0] == "self_hosted"
    assert permissions.endpoint_class("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "third_party")[0] == "third_party"
    with pytest.raises(ValueError):
        permissions.endpoint_class("https://api.example.com/v1", "self_hosted")            # declared self-hosted, public host
    assert permissions.endpoint_class("https://llm.mylab.org/v1", "self_hosted", ["llm.mylab.org"])[0] == "self_hosted"
    assert permissions.endpoint_class(None, "mock")[0] == "mock"


def test_permission_gate():
    s = REG["sources"]
    for ep in ("self_hosted", "third_party"):
        assert not permissions.decide("S06", s["S06"], ep, {})["allowed"]                 # AORN: never
        assert not permissions.decide("S07", s["S07"], ep, {})["allowed"]                 # blocked source
    assert permissions.decide("S01", s["S01"], "self_hosted", {})["allowed"]
    assert not permissions.decide("S01", s["S01"], "third_party", {})["allowed"]          # unclear licence
    assert not permissions.decide("S05", s["S05"], "third_party", {})["allowed"]          # WPI forbids transmission
    ok = {"S03": {"third_party_llm": "allowed", "basis": "written permission", "confirmed_by": "me", "confirmed_at": "2026-12-01"}}
    assert permissions.decide("S03", s["S03"], "third_party", ok)["allowed"]
    partial = {"S03": {"third_party_llm": "allowed", "basis": "written permission"}}
    assert not permissions.decide("S03", s["S03"], "third_party", partial)["allowed"]     # unconfirmed entry
    unblock = {"S06": {"third_party_llm": "allowed", "basis": "x", "confirmed_by": "me", "confirmed_at": "2026-12-01"}}
    assert not permissions.decide("S06", s["S06"], "third_party", unblock)["allowed"]     # cannot unblock prohibited local use
    assert permissions.decide("S13", s["S13"], "third_party", {}, item_licence="CC BY-SA 4.0")["allowed"]
    assert not permissions.decide("S13", s["S13"], "third_party", {}, item_licence=None)["allowed"]


def _segs():
    return [{"segment_id": "seg:S03:0001:a", "source_id": "S03", "kind": "p", "locator": "html:x#1", "heading_path": ["Other forceps", "Kelly"],
             "section_entity": "Kelly", "text": "Medium length forceps with small interlocking ridges lining long straight or curved jaws."},
            {"segment_id": "seg:S03:0002:b", "source_id": "S03", "kind": "p", "locator": "html:x#2", "heading_path": ["Other forceps", "Kelly"],
             "section_entity": "Kelly", "text": "Heavier than a Crile hemostat."},
            {"segment_id": "seg:S01:p2:b01:c", "source_id": "S01", "kind": "pdf_instrument_block", "locator": "pdf:page=2", "page": 2,
             "heading_path": ["Mayo Scissors"], "section_entity": "Mayo Scissors", "text": "Heavy scissors."},
            {"segment_id": "seg:S01:p2:b02:d", "source_id": "S01", "kind": "pdf_instrument_block", "locator": "pdf:page=2", "page": 2,
             "heading_path": ["Iris Scissors"], "section_entity": "Iris Scissors", "text": "Fine scissors."}]


def test_chunks_and_values():
    cks = llm_extract.chunks(_segs(), 6000)
    assert [c["source_id"] for c in cks] == ["S03", "S01"] and len(cks[1]["segments"]) == 2      # PDF blocks of a page together
    assert all(len({s.split(":")[1] for s in c["segments"]}) == 1 for c in cks)                 # never mixes sources
    t = cks[1]["text"]                                                                           # headings sit above their segments
    assert t.index("## Mayo Scissors") < t.index("Heavy scissors.") < t.index("## Iris Scissors") < t.index("Fine scissors.")
    sch = llm_extract.load_schema()
    assert llm_extract.normalise_value("working_end_curvature", "Right-angled", sch) == ("angled", None)
    assert llm_extract.normalise_value("locking_mechanism", "non-locking", sch) == ("non_locking", None)
    assert llm_extract.normalise_value("prong_count", "three", sch) == (3, None)
    assert llm_extract.normalise_value("overall_length", "18 cm", sch) == (180.0, None)
    assert llm_extract.normalise_value("jaw_surface", "bumpy", sch)[0] is None
    assert llm_extract.normalise_value("colour", "gold", sch)[1].startswith("attribute_not_in_schema")


def _responder(system, user):
    if system.startswith("You check one extracted claim"):
        return json.dumps({"verdict": "not_supported" if "Value: delicate" in user else "supported", "reason": "test"})
    return json.dumps({"instruments": [
        {"name": "Kelly", "facts": [
            {"attribute": "jaw_surface", "value": "serrated", "polarity": "present", "scope": "general", "quote": "small interlocking ridges lining long", "segment_id": "seg:S03:0001:a"},
            {"attribute": "working_end_curvature", "value": "curved", "scope": "variant", "quote": "long straight or curved jaws", "segment_id": "seg:S03:0001:a"},
            {"attribute": "jaw_surface", "value": "smooth", "quote": "smooth jaws that do not exist", "segment_id": "seg:S03:0001:a"},
            {"attribute": "pattern_weight", "value": "heavy", "quote": "Heavier than a Crile hemostat", "segment_id": "seg:S03:0002:b"},
            {"attribute": "pattern_weight", "value": "delicate", "quote": "Medium length forceps", "segment_id": "seg:S03:0001:a"}],
         "comparisons": [{"other_instruments": ["Crile hemostat"], "attribute": "pattern_weight", "relation": "heavier than",
                          "quote": "Heavier than a Crile hemostat.", "segment_id": "seg:S03:0002:b"}],
         "aliases": [{"alias": "Kelly clamp", "relation": "synonym", "quote": "invented quote", "segment_id": "seg:S03:0001:a"}]}]})


def test_mock_run_end_to_end(tmp_path, monkeypatch):
    cfg = {"extraction_backend": "mock", "llm": {"provider": "mock", "model_name": "mock"}, "cache_dir": str(tmp_path / "cache"),
           "output_version": "test_llm", "verify_with_llm": True}
    dry = llm_extract.run(cfg, REG, _segs()[:2], ["S03"], execute=False, out_root=tmp_path)
    assert dry["dry_run"] and dry["chunks"] == 1 and not (tmp_path / "test_llm").exists()
    man = llm_extract.run(cfg, REG, _segs()[:2], ["S03"], execute=True, responder=_responder, out_root=tmp_path, log=lambda *_: None)
    out = tmp_path / "test_llm"
    facts = [json.loads(x) for x in (out / "facts.jsonl").read_text().splitlines()]
    rej = [json.loads(x) for x in (out / "rejected.jsonl").read_text().splitlines()]
    assert {(f["attribute"], f["value"]) for f in facts} == {("jaw_surface", "serrated"), ("working_end_curvature", "curved"), ("pattern_weight", "heavy")}
    assert {r["reason"] for r in rej} >= {"quote_not_found_verbatim", "verifier_not_supported"}
    w = next(f for f in facts if f["attribute"] == "working_end_curvature")
    assert w["attribute_scope"] == "variant_specific" and w["extraction_method"].startswith("llm:mock/") and w["verifier_verdict"] == "supported"
    h = next(f for f in facts if f["attribute"] == "pattern_weight")
    assert h["evidence_status"] == "pending_review" and h["relative"]                      # another instrument named in the quote
    con = [json.loads(x) for x in (out / "contrasts.jsonl").read_text().splitlines()]
    assert con and con[0]["relative_morphology"] and con[0]["contrast_origin"] == "direct"
    assert (out / "aliases.jsonl").read_text().strip() == ""                               # alias with an invented quote dropped
    assert man["endpoint_class"] == "mock" and man["decisions"]["S03"]["allowed"]
    with pytest.raises(SystemExit):                                                        # a finished version is never overwritten
        llm_extract.run(cfg, REG, _segs()[:2], ["S03"], execute=True, responder=_responder, out_root=tmp_path, log=lambda *_: None)
    cid = llm_extract.chunks(_segs()[:2], 6000)[0]["chunk_id"]                             # retry: only the named chunks
    retry = dict(cfg, output_version="test_llm_r1", retry_of={"version": "test_llm", "chunks": [cid]})
    assert llm_extract.run(retry, REG, _segs()[:2], ["S03"], execute=False, out_root=tmp_path, only_chunks={cid})["chunks"] == 1
    assert llm_extract.run(retry, REG, _segs()[:2], ["S03"], execute=False, out_root=tmp_path, only_chunks=set())["chunks"] == 0
    with pytest.raises(SystemExit):                                                        # a chunk the segments no longer have
        llm_extract.run(retry, REG, _segs()[:2], ["S03"], execute=False, out_root=tmp_path, only_chunks={"chunk:S03:gone"})
    m2 = llm_extract.run(retry, REG, _segs()[:2], ["S03"], execute=True, responder=_responder, out_root=tmp_path, log=lambda *_: None,
                         only_chunks={cid})
    assert m2["chunks"] == 1 and m2["retry_of"]["version"] == "test_llm"


def test_local_textbook_needs_confirmed_permission(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    monkeypatch.setattr(local_books, "REG", tmp_path / "books.jsonl")
    monkeypatch.setattr(local_books, "OUT", tmp_path / "derived_local")
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((50, 80), "Kelly Forceps", fontname="hebo", fontsize=14)
    pg.insert_text((50, 110), "Serrations cover the distal half of the jaws.", fontname="helv", fontsize=10)
    pdf = tmp_path / "book.pdf"
    doc.save(pdf)
    man = tmp_path / "perm.yaml"
    man.write_text("sources: {}\n")
    r = local_books.register(str(pdf), "T01", "Test book", str(man))
    assert r["status"] == "registered_awaiting_permission" and not (tmp_path / "derived_local" / "T01").exists()
    man.write_text("sources:\n  T01: {local_extraction: allowed, basis: licence, confirmed_by: me, confirmed_at: '2026-12-01'}\n")
    r = local_books.register(str(pdf), "T01", "Test book", str(man))
    assert r["status"] == "parsed" and r["segments"] == 1
    seg = json.loads((tmp_path / "derived_local" / "T01" / "segments.jsonl").read_text().splitlines()[0])
    assert seg["section_entity"] == "Kelly Forceps" and seg["locator"].startswith("pdf:page=1")
    reg = local_books.extend_registry(REG, ["T01"], permissions.load_manifest(man))
    assert permissions.decide("T01", reg["sources"]["T01"], "self_hosted", {})["allowed"]
    assert not permissions.decide("T01", reg["sources"]["T01"], "third_party", {})["allowed"]


def test_commons_parsing():
    html = b"""<html><body><table><tr><td id='fileinfotpl_aut'>Author</td><td>Jane Doe</td></tr></table>
    <td class='description'>Kelly forceps, curved, jaws closed</td><span class='licensetpl_short'>CC BY-SA 4.0</span>
    <span class='licensetpl_link'>https://creativecommons.org/licenses/by-sa/4.0</span>
    <div class='fullImageLink'><a href='https://upload.wikimedia.org/x.jpg'><img src='https://thumb.wikimedia.org/x/800px-x.jpg'></a></div></body></html>"""
    i = commons.file_info(html, "https://commons.wikimedia.org/wiki/File:Kelly_forceps_tips.jpg")
    assert i["licence"] == "CC BY-SA 4.0" and i["author"] == "Jane Doe" and i["preview_url"].startswith("https://thumb.wikimedia.org")
    assert commons.OPEN.match("CC BY-SA 4.0") and commons.OPEN.match("CC0") and not commons.OPEN.match("All rights reserved")
    assert commons.part_of(i["title"]) == "tip" and commons.part_of("Mayo scissors.jpg") == "whole_instrument_or_unknown"
    cat = b"""<div id='mw-category-media'><a href='/wiki/File:Kelly.jpg'>a</a><a href='/wiki/File:De-K%C3%BCrette.ogg'>b</a>
    <a href='/wiki/File:Mayo.PNG'>c</a></div>"""
    assert [u.rsplit(":", 1)[1] for u in commons.file_links(cat, 5)] == ["Kelly.jpg", "Mayo.PNG"]                # audio files skipped
    assert commons.identity_confidence("Surgical forceps", "mapped_exact") == "generic_category"     # broad category: family-level only
    assert commons.identity_confidence("Adson forceps", "mapped_exact") == "exact_name"
    assert commons.identity_confidence("Towel clamps", "mapped_by_taxonomy_rule") == "taxonomy_rule"


def test_review_log_history_and_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(reviews, "LOG", tmp_path / "log.jsonl")
    f = tmp_path / "d.json"
    f.write_text(json.dumps({"release": "r", "reviewer": "A", "decisions": [{"item_id": "llmfact:1", "item_type": "type_attribute_fact", "decision": "reject",
                                                                            "error_type": "scope_error"},
                                                                           {"item_id": "llmfact:2", "decision": "accept"}]}))
    assert reviews.apply(f) == {"reject": 1, "accept": 1}
    f.write_text(json.dumps({"release": "r", "reviewer": "B", "decisions": [{"item_id": "llmfact:1", "decision": "accept"}]}))
    reviews.apply(f)
    log = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert len(log) == 3 and log[-1]["previous"] == "reject"                                # history kept
    b = reviews.apply_to_bundle({"facts": [{"fact_id": "llmfact:1"}, {"fact_id": "llmfact:2"}, {"fact_id": "llmfact:3"}], "contrasts": []})
    assert [x.get("review_status") for x in b["facts"]] == ["human_verified", "human_verified", None]
    assert reviews.summary()["reviewed_items"] == 2
    f.write_text(json.dumps({"decisions": [{"item_id": "x", "decision": "accept"}]}))
    with pytest.raises(SystemExit):
        reviews.apply(f)                                                                     # reviewer required


def test_version_metrics(tmp_path):
    rec = lambda t, a, g, v, origin, fid: {"instrument_type_id": t, "attribute": a, "visual_granularity": g, "values": [  # noqa: E731
        {"value": v, "polarity": "present", "scope": "type_typical", "origin": origin, "supporting_fact_ids": [fid], "source_ids": ["S03"]}]}
    w = lambda name, rows: (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))  # noqa: E731
    w("knowledge_records.jsonl", [rec("a", "pattern_weight", "meso", "heavy", "education", "f1"), rec("b", "pattern_weight", "meso", "delicate", "education", "f2"),
                                  rec("a", "jaw_surface", "micro", "serrated", "kb_v1", "v1"), rec("b", "jaw_surface", "micro", "smooth", "kb_v1", "v2")])
    w("educational_facts.jsonl", [{"fact_id": "f1", "evidence_status": "directly_supported"}, {"fact_id": "f2", "evidence_status": "pending_review"}])
    for n in ("contrastive_cards.jsonl", "observation_guidance.jsonl", "image_manifest.jsonl"):
        w(n, [])
    fam = {"a": "f", "b": "f"}
    all_ = versions.metrics(tmp_path, ["a", "b"], fam, "all")
    rel = versions.metrics(tmp_path, ["a", "b"], fam, "reliable")
    v1 = versions.metrics(tmp_path, ["a", "b"], fam, "v1")
    assert all_["same_family_separable"] == 1 and all_["same_family_relative_morphology"] == 1
    assert rel["same_family_relative_morphology"] == 0 and rel["same_family_only_fine_or_micro"] == 1     # pending-only value not reliable
    assert v1["same_family_separable"] == 1 and v1["same_family_relative_morphology"] == 0


def test_phase2_registry_and_audit_signals():
    assert tuple(s for s in REG["sources"] if s in registry.PHASE2_IDS) == registry.PHASE2_IDS
    assert REG["sources"]["S08"]["domain"] == "veterinary" and REG["sources"]["S07"]["licence"]["local_research"] == "not_allowed"
    sig = audit_sources.audit_html(b"""<html><head><title>T</title><meta name='author' content='Dr X'></head><body><main><h1>Forceps</h1>
        <p>Used in canine surgery. This article was AI-generated.</p><a href='https://creativecommons.org/licenses/by/4.0/'>CC</a>
        <a href='/terms'>Terms of use</a></main></body></html>""", "https://example.org/a")
    assert sig["cc_licences"] == ["CC BY 4.0"] and sig["ai_disclosure"] and "canine" in sig["veterinary_terms"]
    assert sig["author_meta"] == {"author": "Dr X"} and sig["terms_links"]


def test_parse_json_tolerates_fences_and_thought():
    assert llm_extract.parse_json('```json\n{"instruments": []}\n```') == {"instruments": []}
    assert llm_extract.parse_json('<think>maybe {"x": 1}</think>\n{"instruments": [{"name": "a"}]}') == {"instruments": [{"name": "a"}]}
    assert llm_extract.parse_json("no json here") is None


def test_commons_images_enter_review_queue_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(reviews, "LOG", tmp_path / "log.jsonl")
    f = tmp_path / "images.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [
        {"image_id": "cimg:a", "category": "Adson forceps", "instrument_type": "adson_forceps", "identity_confidence": "exact_name",
         "part": "whole_instrument_or_unknown", "licence": "CC0", "local_path": "data/x.jpg", "activated": False},
        {"image_id": "cimg:b", "category": "Surgical forceps", "instrument_type": "standard_tissue_forceps_toothed",
         "identity_confidence": "generic_category", "licence": "CC BY-SA 4.0", "activated": False}]))
    it = {x["item_id"]: x for x in reviews.commons_items(f)}
    assert it["cimg:a"]["priority_score"] > it["cimg:b"]["priority_score"] and it["cimg:a"]["item_type"] == "commons_image"
    assert all(x["latest_decision"] is None for x in it.values())
