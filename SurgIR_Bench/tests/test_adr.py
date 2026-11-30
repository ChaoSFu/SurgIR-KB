"""ADR (Phase 4) offline tests: knowledge scope, discriminability with the all-pairs denominator, the three selection
strategies, contrastive evidence, strict parsing, evidence reranking (no penalty for missing knowledge), an index built
from a synthetic KB, anonymised prompts, and isolation from ground truth and test splits."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
from conftest import BENCH
from PIL import Image

from surgir_bench.adr import index as I
from surgir_bench.adr import observe as O
from surgir_bench.adr import plan as P
from surgir_bench.adr import rerank as R
from surgir_bench.common import load_yaml
from surgir_bench.models.base import PreparedImage

CFG = load_yaml(BENCH / "configs/adr_v1.yaml")
CP = I.compat_pairs(CFG)
SC = CFG["index"]["scope"]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rec(t, attr, vals, scope="type_common", refute=True, imgs=()):
    return {"index_id": f"{t}|{attr}", "instrument_type_id": t, "attribute_name": attr, "attribute_values": sorted(vals), "attribute_scope": scope,
            "can_support": scope in CFG["index"]["usable_scopes"], "can_refute": refute and scope in ("type_common", "variant"),
            "supporting_fact_ids": [f"fact:{t}:{attr}"], "reference_image_ids": [i["image_id"] for i in imgs],
            "reference_images": [dict(i, status="usable_pending_review") for i in imgs], "required_observation": []}


def test_scope_classification_and_refutation_rules():
    c = lambda bp, conf=(): I.classify("curvature", bp, list(conf), SC, CP)  # noqa: E731
    assert c({"aesculap:1": {"curved"}, "sklar:2": {"curved"}})["attribute_scope"] == "type_common"
    assert c({"aesculap:1": {"curved"}, "sklar:2": {"curved"}})["can_refute"]
    assert c({"sklar:1": {"curved"}, "sklar:2": {"curved"}})["attribute_scope"] == "type_typical"
    assert not c({"sklar:1": {"curved"}, "sklar:2": {"curved"}})["can_refute"]
    assert c({"sklar:1": {"curved"}})["attribute_scope"] == "sku_specific"
    assert c({"sklar:1": {"curved"}, "sklar:2": {"curved_sideways"}})["attribute_scope"] == "type_typical"   # compatible values
    v = c({"sklar:1": {"curved"}, "aesculap:2": {"straight"}})
    assert v["attribute_scope"] == "variant" and v["can_refute"]
    assert not c({"sklar:1": {"curved"}, "sklar:2": {"straight"}})["can_refute"]          # variant from one manufacturer
    assert c({}, ["sklar:3"])["attribute_scope"] == "conflict" and c({})["attribute_scope"] == "unknown"
    assert I.incompatible_sets("jaw_surface", ["smooth"], ["serrated"], CP)
    assert not I.incompatible_sets("jaw_surface", ["atraumatic"], ["serrated"], CP)
    assert not I.incompatible_sets("jaw_surface", ["smooth"], [], CP)


def _index():
    img = lambda i, v, t="part_spot_checked": {"image_id": i, "file": f"e4_kb_v1/images/{i}.jpg", "values": [v], "tier": t,  # noqa: E731
                                                "modality": "illustration", "fact_ids": [], "products": ["p"]}
    recs = [rec("type:a", "jaw_surface", ["serrated"], imgs=[img("img:a1", "serrated")]),
            rec("type:b", "jaw_surface", ["smooth"], imgs=[img("img:b1", "smooth")]),
            rec("type:c", "jaw_surface", ["serrated"], "type_typical"),
            rec("type:a", "handle_design", ["ring_handle"], "type_typical"), rec("type:b", "handle_design", ["ring_handle"], "type_typical"),
            rec("type:c", "curvature", ["curved", "straight"], "variant", refute=False), rec("type:d", "curvature", ["straight"]),
            rec("type:d", "jaw_surface", ["fine_teeth"], "sku_specific")]
    return {r["index_id"]: r for r in recs}


ROW = {"sample_id": "s1", "image_pair": "h", "candidates": [{"type_id": t} for t in ("type:a", "type:b", "type:c", "type:d", "type:e")]}


def test_discriminability_counts_all_pairs_and_ignores_unknown():
    st = {s["attribute"]: s for s in P.attribute_stats([c["type_id"] for c in ROW["candidates"]], _index(), CFG)}
    js = st["jaw_surface"]
    assert js["candidate_pairs"] == 10 and js["known_candidate_count"] == 3                 # sku_specific type:d is not known
    assert js["discriminable_candidate_pairs"] == 2 and js["discriminability_score"] == pytest.approx(0.2)   # a-b, b-c
    assert st["handle_design"]["discriminable_candidate_pairs"] == 0 and st["handle_design"]["valid"]
    assert st["curvature"]["discriminable_candidate_pairs"] == 0                          # {curved, straight} overlaps {straight}
    assert st["curvature"]["observation_score"] == pytest.approx(0.0)


def test_selection_strategies():
    idx = _index()
    a1 = P.make_plan(ROW, "A1", idx, CFG)
    assert [s["attribute"] for s in a1["selected"]] == ["curvature", "handle_design", "jaw_surface"]   # fixed priority among valid
    assert a1["n_effective"] == 1
    a2 = P.make_plan(ROW, "A2", idx, CFG)
    assert [s["attribute"] for s in a2["selected"]] == ["jaw_surface"]                    # only discriminative attributes
    a3 = P.make_plan(ROW, "A3", idx, CFG)
    assert [s["attribute"] for s in a3["selected"]] == ["jaw_surface"]
    st = {s["attribute"]: s for s in a2["attribute_stats"]}
    assert st["handle_design"]["selected_status"] == "not_selected:no_discriminable_pair"
    ev = a2["selected"][0]["evidence"]
    assert [e["value"] for e in ev] == ["serrated", "smooth"] and [e["ref_label"] for e in ev] == ["A", "B"]
    assert {e["image_id"] for e in ev} == {"img:a1", "img:b1"} and all(e["knowledge_modality"] == "image+text" for e in ev)
    assert a2["plan_hash"] == P.make_plan(copy.deepcopy(ROW), "A2", idx, CFG)["plan_hash"]


def test_parse_is_strict():
    plan = {"selected": [{"attribute": a} for a in ("jaw_surface", "curvature", "tip_profile", "locking_mechanism", "handle_design")]}
    vocab = {"jaw_surface": ["serrated", "smooth"], "curvature": ["curved", "straight"], "tip_profile": ["blunt/blunt"],
             "locking_mechanism": ["ratchet"], "handle_design": ["ring_handle"]}
    txt = json.dumps({"observations": [
        {"attribute": "jaw_surface", "observed_value": "Serrated", "visibility": "visible", "source_view": "top", "reason": "x"},
        {"attribute": "curvature", "observed_value": "slightly curved", "visibility": "visible", "source_view": "side"},
        {"attribute": "tip_profile", "observed_value": "blunt/blunt", "visibility": "insufficient", "source_view": "side"},
        {"attribute": "locking_mechanism", "observed_value": "ratchet", "visibility": "visible", "source_view": "image 1"}]})
    obs, st = O.parse("Here: " + txt, plan, vocab)
    assert st == "ok"
    assert [o["status"] for o in obs] == ["observed", "invalid_value", "insufficient", "invalid_view", "missing"]
    assert obs[0]["observed_value"] == "serrated"
    assert O.parse("no json at all", plan, vocab)[1] == "no_json"


def test_rerank_rules():
    idx = _index()
    cands = [c["type_id"] for c in ROW["candidates"]]
    plan = {"selected": [{"attribute": "jaw_surface"}, {"attribute": "curvature"}]}
    out = R.rerank(cands, plan, [{"attribute": "jaw_surface", "status": "observed", "observed_value": "smooth"}], idx, CFG)
    per = {p["type_id"]: p for p in out["candidates"]}
    assert per["type:b"]["evidence"] == pytest.approx(0.5)          # support / 2 selected attributes
    assert per["type:a"]["evidence"] == pytest.approx(-0.5)         # type_common refutes
    assert per["type:c"]["evidence"] == 0                            # type_typical cannot refute
    assert per["type:d"]["evidence"] == 0 and per["type:e"]["evidence"] == 0   # sku_specific / unknown: never penalised
    assert out["ranking"][0] == "type:b" and out["denominator"] == 2
    same = R.rerank(cands, plan, [{"attribute": "jaw_surface", "status": "unknown", "observed_value": None}], idx, CFG)
    assert same["ranking"] == cands and not same["changed"]
    assert R.judge(idx["type:c|curvature"], "angled", "curvature", CP) == (0, "incompatible_but_not_refutable")


def test_prompt_is_anonymous(tmp_path):
    idx = _index()
    p = P.make_plan(ROW, "A2", idx, CFG)
    tpl = load_yaml(BENCH / "prompts/adr_observe_v1.yaml")
    im = PreparedImage(image=Image.new("RGB", (8, 8)), original_size=(8, 8), sent_size=(8, 8))
    vocab = {a: sorted({v for r in idx.values() if r["attribute_name"] == a for v in r["attribute_values"]}) for a in CFG["index"]["attributes"]}
    parts, shown = O.build_parts(p, [im, im], lambda f: im, tpl, CFG, vocab, {})
    text = "\n".join(x for x in parts if isinstance(x, str))
    assert shown["n_images"] == 4 and "type:" not in text and "rank" not in text.lower()
    assert 'Reference 1A: "jaw_surface" = "serrated"' in text and "Do not name the instrument" in text
    assert O.call_key(parts, {"m": 1}) == O.call_key(list(parts), {"m": 1}) != O.call_key(parts, {"m": 2})


def test_index_from_synthetic_kb(tmp_path):
    kb, e4, fg = tmp_path / "kb", tmp_path / "e4", tmp_path / "fg"
    for d in (kb / "data/knowledge_cards", kb / "data/processed", kb / "configs", e4, fg):
        d.mkdir(parents=True, exist_ok=True)
    w = lambda p, rows: p.write_text("".join(json.dumps(r) + "\n" for r in rows))  # noqa: E731
    w(kb / "data/knowledge_cards/instrument_type_cards.jsonl",
      [{"instrument_type_id": "type:k", "family": "hemostatic_forceps", "product_ids": ["aesculap:1", "sklar:2", "sklar:3"]}])
    f = lambda i, p, a, v, st="explicitly_documented": {"fact_id": f"fact:{i}", "product_id": p, "attribute": a, "value": v,  # noqa: E731
                                                         "evidence_status": st, "source_ref_id": "src:x", "conflicts_with": []}
    w(kb / "data/processed/facts.jsonl", [f(1, "aesculap:1", "jaw_surface", "serrated"), f(2, "sklar:2", "jaw_surface", "serrated"),
                                         f(3, "sklar:3", "locking_mechanism", "ratchet"), f(4, "sklar:3", "locking_mechanism", "none"),
                                         f(5, "sklar:2", "overall_length", 140.0)])
    w(kb / "data/knowledge_cards/part_visual_cards.jsonl", [
        {"product_id": "sklar:2", "parent_image_id": "img:p1", "review_status": "assistant_spot_checked", "quality_status": "ok",
         "attributes": [{"attribute": "jaw_surface", "value": "serrated", "evidence_status": "explicitly_documented", "fact_ids": ["fact:2"]}]},
        {"product_id": "aesculap:1", "parent_image_id": "img:p2", "review_status": "pending_review", "quality_status": "low_resolution",
         "attributes": [{"attribute": "jaw_surface", "value": "serrated", "evidence_status": "explicitly_documented", "fact_ids": ["fact:1"]}]}])
    (kb / "configs/observability.yaml").write_text("rules:\n  jaw_surface:\n    - {id: obs.jaw.1, requirement: jaws visible}\n")
    w(e4 / "part_refs.jsonl", [{"image_id": "img:p1", "file": "images/p1.jpg", "modality": "photo", "part_names": ["jaws"]},
                               {"image_id": "img:p2", "file": "images/p2.jpg", "modality": "photo", "part_names": ["jaws"]}])
    w(fg / "representatives.jsonl", [])
    recs, links, prov = I.build(kb, e4, fg, CFG)
    by = {r["index_id"]: r for r in recs}
    js = by["type:k|jaw_surface"]
    assert js["attribute_scope"] == "type_common" and js["can_refute"] and js["supporting_fact_ids"] == ["fact:1", "fact:2"]
    assert js["reference_image_ids"] == ["img:p1"]                                         # low-res close-up unusable for fine detail
    assert {x["image_id"]: x["status"] for x in links}["img:p2"] == "unusable:low_resolution_for_fine_detail"
    assert by["type:k|locking_mechanism"]["attribute_scope"] == "conflict"                 # none + ratchet on one product
    assert "type:k|overall_length" not in by and len(recs) == len(CFG["index"]["attributes"])
    assert js["required_observation"] == [{"id": "obs.jaw.1", "requirement": "jaws visible"}]
    assert I.vocabulary(recs)["jaw_surface"] == ["serrated"]


def test_isolation_and_test_split_refusal():
    src = "".join((BENCH / p).read_text() for p in ("src/surgir_bench/adr/index.py", "src/surgir_bench/adr/plan.py",
                                                     "src/surgir_bench/adr/observe.py", "src/surgir_bench/adr/rerank.py",
                                                     "scripts/adr_run.py", "scripts/adr_plan.py", "scripts/adr_freeze_candidates.py",
                                                     "scripts/adr_build_index.py"))
    assert "ground_truth" not in src.replace("ground_truth_read", "")
    for name in ("adr_run", "adr_freeze_candidates"):
        with pytest.raises(SystemExit):
            _script(name).refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2"})
    rows = [{"sample_id": f"s{i}", "image_pair": f"p{i // 2}"} for i in range(10)]
    pil = _script("adr_plan").pilot_ids(rows, 3, "salt")
    assert len(pil) == 3 and len({int(s[1:]) // 2 for s in pil}) == 3 and pil == _script("adr_plan").pilot_ids(rows, 3, "salt")


def test_observation_checks_use_class_name_curvature_only():
    ev = _script("eval_adr")
    assert ev.stated_curvature("SCISSORS METZ CURVED 7") == {"curved", "curved_sideways"}
    assert ev.stated_curvature("RIGHT ANGLE REGULAR TIP 75") == {"angled"} and ev.stated_curvature("FORCEP SMOOTH 6") is None
    o = lambda a, v, st="observed", view="side": {"attribute": a, "observed_value": v, "status": st, "source_view": view}  # noqa: E731
    rows = {"A0": {}, "A1": {"s1": {"call_key": "k1", "observations": [o("curvature", "straight", view="top"), o("jaw_surface", "smooth")]},
                             "s2": {"call_key": "k3", "observations": [o("curvature", None, "unknown")]}},
            "A2": {"s1": {"call_key": "k2", "observations": [o("curvature", "curved"), o("jaw_surface", "smooth")]},
                   "s2": {"call_key": "k3", "observations": [o("curvature", None, "unknown")]}}}
    gt = {"s1": {"original_label": "CLAMP MOSQUITO CURVED 5"}, "s2": {"original_label": "SCISSORS MAYO STRAIGHT 7"}}
    c = ev.observation_checks(rows, ["s1", "s2"], gt)
    assert c["seen_in_several_calls"] == 2 and c["same_value_every_call"] == 1        # curvature flips, jaw surface stable
    assert c["curvature_vs_class_name"] == {"disagree_top_view": 1, "agree_side_view": 1, "not_observed": 1}   # call k3 counted once


CFG2 = load_yaml(BENCH / "configs/adr_v2.yaml")


def test_adr_v2_options():
    idx = _index()
    # text-only fine-detail evidence, same selection as adr_v1
    p1, p2 = P.make_plan(ROW, "A2", idx, CFG), P.make_plan(ROW, "A2", idx, CFG2)
    assert [s["attribute"] for s in p2["selected"]] == [s["attribute"] for s in p1["selected"]] == ["jaw_surface"]
    assert all(e["knowledge_modality"] == "text" and not e.get("file") for e in p2["selected"][0]["evidence"])
    # prompt: not_applicable answer and view hint in v2 only
    im = PreparedImage(image=Image.new("RGB", (8, 8)), original_size=(8, 8), sent_size=(8, 8))
    vocab = {a: ["curved", "straight"] if a == "curvature" else ["serrated", "smooth"] for a in CFG["index"]["attributes"]}
    plan = {"selected": [{"slot": 1, "attribute": "curvature", "evidence": []}]}
    t1 = "\n".join(x for x in O.build_parts(plan, [im, im], lambda f: im, load_yaml(BENCH / "prompts/adr_observe_v1.yaml"), CFG, vocab, {})[0]
                   if isinstance(x, str))
    t2 = "\n".join(x for x in O.build_parts(plan, [im, im], lambda f: im, load_yaml(BENCH / "prompts/adr_observe_v2.yaml"), CFG2, vocab, {})[0]
                   if isinstance(x, str))
    assert "not_applicable" not in t1 and "Usually judged" not in t1
    assert '"not_applicable" (the target has no such part' in t2 and "Usually judged best in Image 2 (side view)." in t2
    obs, _ = O.parse(json.dumps({"observations": [{"attribute": "curvature", "observed_value": "Not_Applicable", "visibility": "visible",
                                                   "source_view": "side"}]}), plan, vocab, "not_applicable")
    assert obs[0]["status"] == "not_applicable" and obs[0]["observed_value"] is None
    assert O.parse(json.dumps({"observations": [{"attribute": "curvature", "observed_value": "not_applicable", "visibility": "visible",
                                                 "source_view": "side"}]}), plan, vocab)[0][0]["status"] == "invalid_value"   # adr_v1
    # rerank: a trait shared by every documented candidate no longer scores
    cands = [c["type_id"] for c in ROW["candidates"]]
    shared = [{"attribute": "handle_design", "status": "observed", "observed_value": "ring_handle"}]
    pl = {"selected": [{"attribute": "handle_design"}]}
    assert R.rerank(cands, pl, shared, idx, CFG)["candidates"][0]["evidence"] == 1.0                     # adr_v1: type:a +1
    r2 = R.rerank(cands, pl, shared, idx, CFG2)
    assert all(c["evidence"] == 0 for c in r2["candidates"]) and r2["ranking"] == cands and r2["splitting_attributes"] == []
    split = R.rerank(cands, {"selected": [{"attribute": "jaw_surface"}]},
                     [{"attribute": "jaw_surface", "status": "observed", "observed_value": "smooth"}], idx, CFG2)
    assert split["ranking"][0] == "type:b" and split["splitting_attributes"] == ["jaw_surface"]
