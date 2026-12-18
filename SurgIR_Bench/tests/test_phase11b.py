"""Phase 11A.2 / 11B (KAVE): knowledge v1.2, rules, prompts, parsing, acquisition / verification policy, inputs, engine with
the mock backend end to end, evaluation. Offline; no model, no answer key."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "scripts"))

from surgir_bench.common import read_jsonl, resolve_path  # noqa: E402
from surgir_bench.kave import engine as EN  # noqa: E402
from surgir_bench.kave import evaluate as EV  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.kave import knowledge as K  # noqa: E402
from surgir_bench.kave import parse as PA  # noqa: E402
from surgir_bench.kave import policy as POL  # noqa: E402
from surgir_bench.kave import prompts as PR  # noqa: E402
from surgir_bench.kave.rules import check_observation  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402

V11 = resolve_path("../reports/phase11a1_contrastive_kb.jsonl")
OVERLAY = resolve_path("configs/phase11a2_knowledge_revision.yaml")
NAMES = ("Kelly", "Crile", "Babcock", "Allis")


def v11_cards():
    return read_jsonl(V11)


def overlay():
    from surgir_bench.common import load_yaml
    return load_yaml(OVERLAY)


def fake_review(cards):
    attrs = K.attr_index(cards)
    ids = ["P03.serration_extent", "P05.jaw_closure_shape", "P05.tip_teeth", "P05.grasping_end_geometry",
           "P06.serration_extent", "P06.tip_teeth", "P07.gripping_structure", "P09.working_end_form"]
    kn = [{"attribute_id": i, "attribute_sha256": attrs[i]["attribute_sha256"], "ai_suggestion": {"ai_suggestion": "confirm_as_written"},
           "review": {"decision": "confirm_as_written", "role": "primary_typical", "method": "professional_judgment", "note": "",
                      "human_review": {"status": "confirmed", "reviewer": "T", "provenance": "human_review_of_ai_draft"}}} for i in ids]
    vi = [{"id": "V900", "pair": "P05", "review": {"B": {"states": {"jaw_state": {"value": "closed"}}, "obs": {
        "P05.jaw_closure_shape": {"value": "gap_between_bowed_jaws", "visibility": "whole_region_visible",
                                  "attribute_sha256": attrs["P05.jaw_closure_shape"]["attribute_sha256"]}}},
        "human_review": {"status": "confirmed"}}}]
    return {"schema": "phase11a1-ai-assisted-human-review/v1", "annotation_source": "AI_DRAFT_WITH_HUMAN_REVIEW",
            "knowledge_version_hash": K.knowledge_version_hash(cards), "whitelist_sha256": "x", "knowledge": kn, "visual": vi, "limitations": ["test"]}


def v12():
    cards = v11_cards()
    return K.build_v12(cards, overlay(), fake_review(cards), "2026-01-01T00:00:00+00:00")


# ---------------------------------------------------------------------------------------------------------------------------
def test_rules_match_11a1_implementation():
    import phase11a1_common as C1
    cards = v11_cards()
    attrs = K.attr_index(cards)
    reasons = cards[0]["unknown_reasons"]
    cases = [("P03.serration_extent", {"value": "distal_half_only", "visibility": "partial_visible"}, {}),
             ("P03.serration_extent", {"value": "unknown", "visibility": "partial_visible", "unknown_reason": "partial_view"}, {}),
             ("P05.jaw_closure_shape", {"value": "gap_between_bowed_jaws", "visibility": "whole_region_visible"}, {"jaw_state": "open"}),
             ("P05.jaw_closure_shape", {"value": "unknown", "visibility": "whole_region_visible", "unknown_reason": "state_not_applicable"}, {"jaw_state": "open"}),
             ("P05.tip_teeth", {"value": "no_teeth", "visibility": "tip_end_partial"}, {}),
             ("P05.tip_teeth", {"value": "unknown", "visibility": "tip_end_not_visible", "unknown_reason": "other", "reason_text": ""}, {})]
    for aid, o, st in cases:
        assert check_observation(attrs[aid], o, st, reasons) == C1.check_observation(attrs[aid], o, st, reasons)


def test_kb_v12_build_roles_and_hashes():
    cards, ver, rec = v12()
    again, ver2, _ = v12()
    assert ver["knowledge_version_hash"] == ver2["knowledge_version_hash"] == K.knowledge_version_hash(cards)
    assert ver["base_knowledge_version_hash"] == K.knowledge_version_hash(v11_cards())
    a = K.attr_index(cards)
    assert a["P05.jaw_closure_shape"]["value_to_candidate"] == {"gap_between_bowed_jaws": "a"}
    assert a["P05.jaw_closure_shape"]["observation_only_values"] == ["no_visible_gap"]
    assert a["P05.grasping_end_geometry"]["decision_use"] == "none"
    assert a["P03.serration_extent"]["decision_use"] == "two_sided"
    assert a["P03.jaw_to_shank_length_ratio"]["role_v12"] == "not_in_pilot"
    assert all(x.get("review_status") != "VERIFIED" for x in a.values())
    assert a["P03.serration_extent"]["attribute_sha256"] == K.attribute_sha256(a["P03.serration_extent"])
    pilot = {r["attribute_id"] for r in rec["attributes"] if r["in_pilot"]}
    assert pilot == {"P03.serration_extent", "P05.tip_teeth", "P05.jaw_closure_shape", "P05.grasping_end_geometry"}


def test_committed_v12_matches_its_version():
    p = resolve_path("../reports/phase11a2_contrastive_kb.jsonl")
    if not p.exists():
        pytest.skip("KB v1.2 not built")
    ver = json.loads(resolve_path("../reports/phase11a2_knowledge_version.json").read_text())
    assert K.knowledge_version_hash(read_jsonl(p)) == ver["knowledge_version_hash"]
    assert ver["verified"] == 0


def test_review_audit_detects_problems():
    cards = v11_cards()
    r = fake_review(cards)
    exp = {"schema": r["schema"], "annotation_source": r["annotation_source"], "knowledge_version_hash": r["knowledge_version_hash"], "n_knowledge": 8, "n_visual": 1}
    assert K.audit_review(r, cards, exp)["ok"]
    bad = copy.deepcopy(r)
    bad["knowledge"][0]["attribute_sha256"] = "0" * 64
    bad["visual"][0]["review"]["B"]["states"]["jaw_state"]["value"] = "open"      # gap while open -> violation
    a = K.audit_review(bad, cards, exp)
    assert not a["ok"] and a["consistency_violations"] and not a["checks"]["knowledge attribute hashes"]


def test_pilot_view_flips_with_item_order():
    cards, _, _ = v12()
    p05 = next(c for c in cards if c["pair_id"] == "P05")
    v_ab = K.pilot_view(p05, p05["candidate_a"])
    v_ba = K.pilot_view(p05, p05["candidate_b"])
    t_ab = next(a for a in v_ab["attributes"] if a["short_id"] == "tip_teeth")
    t_ba = next(a for a in v_ba["attributes"] if a["short_id"] == "tip_teeth")
    assert t_ab["value_to_candidate"]["teeth_present"] == "B" and t_ba["value_to_candidate"]["teeth_present"] == "A"
    assert [a["short_id"] for a in K.decision_attributes(v_ab)] == ["jaw_closure_shape", "tip_teeth"]


def test_prompts_name_blind_observation_and_knowledge_block():
    cards, _, _ = v12()
    p05 = next(c for c in cards if c["pair_id"] == "P05")
    view = K.pilot_view(p05, p05["candidate_a"])
    obs = PR.observe_prompt(["top"], view["attributes"])
    assert not any(n in obs for n in NAMES) and "candidate" not in obs.lower()
    kb = PR.contrastive_block(K.decision_attributes(view))
    assert "fenestrated" not in kb.lower() and "Grasping-end" not in kb          # exploratory never enters a knowledge prompt
    assert "Beasley-Babcock" in kb and "Applies only when jaw_state = closed" in kb
    ch = PR.choice_prompt(["top", "side"], {"A": "X forceps", "B": "Y forceps"}, kb)
    assert ch.index("A: X forceps") < ch.index("B: Y forceps") and "Image 2: a side-view" in ch


def test_parse_choice_and_observation():
    assert PA.parse_choice('```json\n{"choice": "b", "reason": "x"}\n```')["choice"] == "B"
    assert PA.parse_choice("A")["choice"] == "A"
    assert PA.parse_choice('{"choice": "maybe"}')["choice"] == "UNKNOWN"
    assert PA.parse_choice("no idea")["status"] == "parse_error"
    cards, _, _ = v12()
    p03 = next(c for c in cards if c["pair_id"] == "P03")
    attrs = K.pilot_view(p03, p03["candidate_a"])["attributes"]
    o = PA.parse_observation('{"jaw_state": {"value": "open"}, "attributes": [{"attribute_id": "serration_extent", '
                             '"visibility": "complete_extent_visible", "observed_value": "Full jaw length"}]}', attrs)
    assert o["attributes"]["serration_extent"]["value"] == "full_jaw_length" and o["jaw_state"]["value"] == "open"
    o2 = PA.parse_observation('{"attributes": [{"attribute_id": "serration_extent", "visibility": "x", "observed_value": "half"}]}', attrs)
    assert o2["attributes"]["serration_extent"]["value"] == "unknown" and not o2["attributes"]["serration_extent"]["enum_ok"]
    assert PA.parse_observation("garbage", attrs)["status"] == "parse_error"


def _view(pair):
    cards, _, _ = v12()
    c = next(x for x in cards if x["pair_id"] == pair)
    return K.pilot_view(c, c["candidate_a"])["attributes"]


def _ev(attrs, jaw, obs):
    parsed = {"status": "ok", "jaw_state": {"value": jaw}, "attributes": {
        a["short_id"]: {"value": "unknown", "visibility": None, "unknown_reason": "other", "reason_text": "n/a"} for a in attrs}}
    for k, v in obs.items():
        parsed["attributes"][k] = {"unknown_reason": None, "reason_text": "", **v}
    return POL.view_evidence(parsed, attrs)


def test_policy_p03_two_sided_and_partial_view():
    at = _view("P03")
    e = _ev(at, "open", {"serration_extent": {"value": "distal_half_only", "visibility": "partial_visible"}})
    assert not e["serration_extent"]["definitive"] and e["serration_extent"]["reason"] == "invalid_observation"
    e = _ev(at, "open", {"serration_extent": {"value": "distal_half_only", "visibility": "complete_extent_visible"}})
    v = POL.verify(POL.fuse([("top", e)], at), at)
    assert v["decision"] == "A" and v["attributes"]["serration_extent"]["B"] == "CONTRADICT"       # card a = Kelly


def test_policy_p05_support_only_state_and_conflicts():
    at = _view("P05")
    e = _ev(at, "open", {"tip_teeth": {"value": "teeth_present", "visibility": "tip_end_partial"}})
    v = POL.verify(POL.fuse([("top", e)], at), at)
    assert v["decision"] == "B" and v["attributes"]["tip_teeth"]["A"] == "UNKNOWN"                # supportive: no CONTRADICT
    e = _ev(at, "open", {"jaw_closure_shape": {"value": "gap_between_bowed_jaws", "visibility": "whole_region_visible"}})
    assert not e["jaw_closure_shape"]["definitive"]                                                # open jaws: not applicable
    e = _ev(at, "closed", {"jaw_closure_shape": {"value": "no_visible_gap", "visibility": "whole_region_visible"}})
    v = POL.verify(POL.fuse([("side", e)], at), at)
    assert v["decision"] is None and "observation only" in v["attributes"]["jaw_closure_shape"]["note"]
    e1 = _ev(at, "closed", {"jaw_closure_shape": {"value": "gap_between_bowed_jaws", "visibility": "whole_region_visible"},
                            "tip_teeth": {"value": "teeth_present", "visibility": "tip_end_clear"}})
    v = POL.verify(POL.fuse([("side", e1)], at), at)
    assert v["decision"] is None and v["why"] == "both candidates supported"
    e2 = _ev(at, "open", {"tip_teeth": {"value": "no_teeth", "visibility": "tip_end_clear"}})
    e3 = _ev(at, "open", {"tip_teeth": {"value": "teeth_present", "visibility": "tip_end_clear"}})
    v = POL.verify(POL.fuse([("top", e2), ("side", e3)], at), at)
    assert v["conflict_attributes"] == ["tip_teeth"] and v["decision"] is None
    assert POL.final_choice(None, ["B", "A"])["choice"] == "B"


def test_acquisition_rules():
    from surgir_bench.common import load_yaml
    acq = load_yaml(resolve_path("configs/phase11b.yaml"))["acquisition"]
    at = _view("P05")
    small = _ev(at, "open", {"tip_teeth": {"value": "unknown", "visibility": "tip_end_partial", "unknown_reason": "resolution_insufficient"}})
    f = POL.fuse([("top", small)], at)
    assert POL.next_view(f, at, ["top"], {"crop": True, "side": True}, acq, "ufg_dual_view")[0] == "crop"
    view = _ev(at, "open", {"tip_teeth": {"value": "unknown", "visibility": "tip_end_partial", "unknown_reason": "viewpoint_unsuitable"}})
    f = POL.fuse([("top", view)], at)
    assert POL.next_view(f, at, ["top"], {"crop": True, "side": True}, acq, "ufg_dual_view")[0] == "side"
    assert POL.next_view(f, at, ["top"], {"crop": True, "side": True}, acq, "hospi")[0] == "crop"        # no SideView in HOSPI
    assert POL.next_view(f, at, ["top", "crop", "side"], {"crop": True, "side": True}, acq, "ufg_dual_view")[0] is None
    ok = _ev(at, "open", {"tip_teeth": {"value": "teeth_present", "visibility": "tip_end_clear"}})
    assert POL.next_view(POL.fuse([("top", ok)], at), at, ["top"], {"crop": True, "side": True}, acq, "ufg_dual_view") == (None, "evidence sufficient")


def test_inputs_box_crop_and_hash():
    from PIL import Image
    row = {"size": [800, 1000], "normalization": {"S": 1000, "pad_x": 100, "pad_y": 0},
           "parsed_p2": {"regions": {"working_end": {"status": "OK", "visibility": "visible", "bbox": [200, 100, 400, 300]}}}}
    box, _ = IN.grounding_box(row)
    assert box == [100.0, 100.0, 300.0, 300.0]
    cb = IN.crop_box(box, 800, 1000, 0.25)
    assert cb == [50, 50, 350, 350]
    img = Image.new("RGB", (800, 1000), (10, 20, 30))
    native, sent = IN.make_crop(img, [50, 50, 350, 200], 1000)
    assert native.size == (300, 150) and sent.size == (1000, 500)
    assert IN.pixel_sha256(native) == IN.pixel_sha256(img.crop((50, 50, 350, 200)))


def _toy(tmp_path):
    """Two items (P03, P05) with synthetic images, a manifest without answers, and the v1.2 cards."""
    from PIL import Image
    cards, ver, _ = v12()
    by = {c["pair_id"]: c for c in cards}
    items = []
    for k, pair in enumerate(("P03", "P05")):
        c = by[pair]
        recs = {}
        for v in ("top", "side"):
            p = tmp_path / f"{pair}_{v}.png"
            Image.new("RGB", (100, 100), (k * 50, 80 if v == "top" else 160, 30)).save(p)
            from surgir_bench.common import sha256_file
            recs[v] = {"path": p.name, "sha256": sha256_file(p), "size": [100, 100], "ok": True}
        cand = {s: {"eval_type": c["evaluation_type_mapping"][x], "name": f"name-{x}", "general": f"general-{x}", "kb_types": []}
                for s, x in (("A", "a"), ("B", "b"))}
        items.append({"id": f"T{k}", "pair": pair, "split": "dev", "candidates": cand, "top": recs["top"], "side": recs["side"],
                      "crop": {"box": [10, 10, 60, 40], "source": "test"}, "baseline": {"order": ["B", "A"]}})
    return {"items": items, "knowledge_version_hash": ver["knowledge_version_hash"]}, by


def test_engine_end_to_end_with_mock(tmp_path):
    from surgir_bench.common import load_yaml
    cfg = load_yaml(resolve_path("configs/phase11b.yaml"))
    man, cards = _toy(tmp_path)
    obs = json.dumps({"jaw_state": {"value": "open"}, "attributes": [
        {"attribute_id": "serration_extent", "visibility": "partial_visible", "observed_value": "unknown", "unknown_reason": "resolution_insufficient"},
        {"attribute_id": "tip_teeth", "visibility": "tip_end_partial", "observed_value": "teeth_present"}]})
    client = make_client({"backend": "mock", "name": "m", "responses": ['{"choice": "B"}'],
                          "prompt_rules": [{"contains": "Describe only what is visible", "responses": [obs]}]}, cfg["generation"]["choice"])
    store = IN.InputStore(man, tmp_path, cfg["inputs"]["crop"])
    eng = EN.Engine(client, client.fingerprint(), tmp_path / "cache", cfg["generation"], store, man, cards, cfg["acquisition"])
    for iid in ("T0", "T1"):
        for v in (["top"], ["crop"], ["side"], ["top", "side"]):
            eng.observe("AO", iid, v)
    calls = eng.n_calls
    k0 = eng.kave("B08", "T0", "ufg_dual_view")
    k1 = eng.kave("B08", "T1", "ufg_dual_view")
    assert eng.n_calls == calls                                           # KAVE observations = AO1-AO3 calls (cache)
    assert k0["acquired"] == ["top", "crop", "side"] and k0["decision_source"] == "fallback" and k0["choice"] == "B"
    assert k1["acquired"] == ["top"] and k1["decision_source"] == "evidence" and k1["choice"] == "B"
    r = eng.choice("B01", "T0", ["top"], "BA", "contrastive")
    assert r["choice_shown"] == "B" and r["choice"] == "A"                # shown B in order BA = item A
    before = eng.n_calls
    eng.choice("B04", "T0", ["top", "crop"], "AB", "none")
    rp = eng.replay("R08", "T0", {"method": "B08", "acquired": ["top", "crop"]}, "AB")
    assert eng.n_calls == before + 1 and rp["calls"][0]["cache_hit"]       # replay of top+crop = the B04 call
    for rec in client.received:
        assert "png" not in " ".join(rec["texts"]).lower() and not any(n in " ".join(rec["texts"]) for n in ("T0", "T1"))
        assert all(not a["filename"] and not a["info"] for a in rec["image_attrs"])
    assert all("name-" not in t for rec in client.received if "Describe only what is visible" in rec["prompt"] for t in rec["texts"])


def test_evaluation_metrics():
    rows = [{"item": "x", "order": "AB", "choice": "A"}, {"item": "x", "order": "BA", "choice": "A"},
            {"item": "y", "order": "AB", "choice": "UNKNOWN"}, {"item": "y", "order": "BA", "choice": "B"}]
    r = EV.choice_method(rows, {"x": "A", "y": "B"}, {"x": "B", "y": "B"})
    assert r["both_orders_correct"]["k"] == 1 and r["both_orders_correct_with_fallback"]["k"] == 2 and r["coverage"]["k"] == 3
    assert EV.mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert EV.holm({"a": 0.01, "b": 0.04})["b"] == pytest.approx(0.04)
    c = EV.compare({"x": True, "y": False}, {"x": False, "y": False})
    assert c["first_only_correct"] == 1 and c["second_only_correct"] == 0


def test_manifest_has_no_answer():
    p = resolve_path("retrieval/phase11b/inference_manifest.json")
    if not p.exists():
        pytest.skip("manifest not built (local data)")
    m = json.loads(p.read_text())
    assert m["contains_answer"] is False and m["n_items"] == 28
    assert not any({"answer", "gt_eval_type", "kind"} & set(i) for i in m["items"])
