"""Phase 12.1: failure-analysis helpers, the merged-type evaluator fix and the fixed-candidate re-matching."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import read_jsonl  # noqa: E402
from surgir_bench.v2k import describe as D  # noqa: E402
from surgir_bench.v2k import diagnose as G  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402
from surgir_bench.v2k import match as MT  # noqa: E402

import eval_phase12v2k as EVV  # noqa: E402
import phase12v2k_match as MM  # noqa: E402


def test_random_rank_gap_and_displacement():
    assert G.random_top1([["a", "b"], ["a", "b", "c", "d"]], ["a", "z"]) == pytest.approx(0.25)
    c = ["a", "b", "c"]
    assert G.sem_order(c, [0.1, 0.3, 0.3]) == ["b", "c", "a"]              # ties keep the first-stage order
    assert G.sem_order(c, [None, 0.2, 0.1]) == ["b", "c", "a"]             # missing scores last
    assert G.rank_of(["b", "c", "a"], "a") == 3 and G.rank_of(c, "z") is None
    assert G.gap(c, [0.5, 0.2, 0.4], "a") == pytest.approx(0.1)
    assert G.gap(c, [None, 0.2, 0.4], "a") is None
    assert G.displacement(["a", "b", "c"], ["c", "b", "a"]) == pytest.approx(4 / 3)
    k = G.concentration(["x", "x", "y", "z"])
    assert k["top_share"] == 0.5 and k["distinct"] == 3


def test_nmi_and_nearest_neighbour():
    assert G.nmi(["a", "a", "b", "b"], [1, 1, 2, 2]) == pytest.approx(1.0)
    assert G.nmi(["a", "a", "a", "a"], [1, 2, 1, 2]) == 0.0
    assert G.nmi(["a", "b", "a", "b"], [1, 1, 2, 2]) == pytest.approx(0.0, abs=1e-9)
    v = np.array([[1, 0], [1, 0], [0.9, 0.1], [0, 1]], dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # item 0's nearest neighbour is item 1, but both are the same instrument (group g1): the neighbour comes from another group
    assert G.nn_accuracy(v, ["A", "A", "A", "B"], ["g1", "g1", "g2", "g3"]) == pytest.approx(0.75)
    ps = G.pair_similarity(v, ["A", "A", "A", "B"], ["g1", "g1", "g2", "g3"], ["F", "F", "F", "F"])
    assert ps["same_instrument"]["pairs"] == 1 and ps["same_class_other_instrument"]["pairs"] == 2 and ps["same_family_other_class"]["pairs"] == 3


def test_human_merged_never_converts_unknown():
    obs = {"P05.tip_teeth": {"value": "teeth_present"}, "P05.grasping_end_geometry": {"value": "unknown"},
           "P05.jaw_closure_shape": {"value": "full_contact"}, "P03.serration_extent": {"value": "distal_half_only"}}
    m = G.human_merged(obs, EVV.HUMAN_MAP)
    assert D.observed(m) == {("working_end", "tip_teeth"): "present", ("working_end", "serration_extent"): "partial"}
    assert all(not blk["description"] for blk in m.values())
    assert set(D.query_texts(m)["flat"].split("; ")) == {"working end serration extent: partial", "working end tip teeth: yes"}


def test_strip_and_type_only():
    m = {"working_end": {"description": "jaws", "attributes": {"tip_teeth": {"value": "absent", "source": "top", "conflict": None},
                                                               "curvature": {"value": "curved", "source": "top", "conflict": None}}}}
    a = G.strip(m, descriptions=False, keys={("working_end", "curvature")})
    assert a["working_end"]["description"] == "" and list(a["working_end"]["attributes"]) == ["curvature"]
    b = G.strip(m, attributes=False)
    assert b["working_end"]["description"] == "jaws" and not b["working_end"]["attributes"]
    k = {"facts": [{"level": "type"}, {"level": "variant"}, {"level": "product"}]}
    assert [f["level"] for f in G.type_only(k)["facts"]] == ["type", "product"]


def _kn():
    f = lambda t, a, v, lvl="type": KI._fact(t, "working_end", a, v, a, lvl, "kb1", [])  # noqa: E731
    facts = {"type:a": [f("type:a", "curvature", "curved"), f("type:a", "tip_teeth", "present")],
             "type:b": [f("type:b", "curvature", "straight"), f("type:b", "tip_teeth", "present")],
             "type:c": []}
    return {t: {"eval_type": t, "members": [t], "facts": fs, "names": [t], "family": None, "functions": []} for t, fs in facts.items()}


def test_knowledge_profile_counts():
    p = G.knowledge_profile(["type:a", "type:b", "type:c"], _kn(), {("working_end", "curvature"): "curved", ("working_end", "type"): "jaws"})
    assert p["with_matchable"] == 2 and p["keys_common"] == 1 and p["keys_differ"] == 1
    assert p["observed_documented_1"] == 1 and p["observed_discriminative"] == 1


TAX = {"eval_type": {"type:d1": "merged:d1+d2", "type:d2": "merged:d1+d2", "type:x": "type:x"},
       "merged_eval_types": [{"eval_type": "merged:d1+d2", "members": ["type:d1", "type:d2"]}]}


def test_kb_view_keeps_the_evaluation_order():
    r = ["merged:d1+d2", "type:x"]
    assert EVV.kb_view(r, TAX) == ["type:d1", "type:x"]
    assert U.as_eval_types(EVV.kb_view(r, TAX), TAX) == r


TAXONOMY = ROOT / "benchmark/phase1_taxonomy_v1.json"


@pytest.mark.skipif(not TAXONOMY.exists(), reason="taxonomy not present")
def test_merged_top1_scored_correct_only_after_the_fix():
    from surgir_bench.bp1 import taxonomy as bp1tax
    tax = bp1tax.load(TAXONOMY)
    m = tax["merged_eval_types"][0]
    other = next(t for t in sorted(tax["eval_type"].values()) if t != m["eval_type"])
    rk = {"s1": [m["eval_type"], other]}
    gtl = {"s1": {"type": m["eval_type"], "L1": m["L1"]}}
    gt = {"s1": {"sample_id": "s1", "duplicate_group": "s1", "folder": "f"}}
    _, before = EVV.metrics(rk, ["s1"], gtl, gt, tax, (1,), fixed=False)
    _, after = EVV.metrics(rk, ["s1"], gtl, gt, tax, (1,), fixed=True)
    assert before["s1"]["correct"] is False and before["s1"]["rank"] == 1       # the pre-fix behaviour (rank right, top-1 wrong)
    assert after["s1"]["correct"] is True and after["s1"]["rank"] == 1


def test_run_mode_with_fixed_candidates(tmp_path):
    top = D.parse("top", json.dumps({"working_end": {"description": "jaws", "attributes": {"curvature": "straight"}}}))
    side = D.parse("side", json.dumps({"working_end": {"description": "close", "attributes": {"curvature": "curved"}}}))
    man = {"records": {"s1": {"top": "T1", "side": "S1", "stages": ["B"]}}}
    C = {"records": {"s1": {"top": {"top_k": ["type:b", "type:a"], "full": ["type:b", "type:a", "type:c"]},
                            "dual": {"top_k": ["type:c", "type:a"], "full": ["type:c", "type:a", "type:b"]}}}}
    calls = {("top", "T1"): top, ("side", "side:S1"): side}
    enc = MT.TextEncoder("mock", {}, None)
    info = MM.run_mode(tmp_path, "V03F", {"setting": "top", "calls": ["top", "side"], "merge": "V03"}, man, C, calls, _kn(), enc,
                       {"rrf_k": 60, "selective": {"tau": 0.5, "margin": 0.25}})
    t = next(iter(read_jsonl(tmp_path / "traces.jsonl")))
    assert info["setting"] == "top" and t["candidates"] == ["type:b", "type:a"]          # the TopCam candidates, not the dual ones
    assert t["close_up_available"]["side"] is True
    assert t["observed"] == {}                                                          # straight (top) vs curved (side): a conflict, no evidence
    r = next(iter(read_jsonl(tmp_path / "M00.jsonl")))
    assert r["ranking"] == ["type:b", "type:a", "type:c"]
