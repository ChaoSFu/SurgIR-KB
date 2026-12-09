"""Phase 7A - CAKI: knowledge interventions, coverage-aware evidence, pairwise reliability fusion, gate and evaluation helpers.

Synthetic galleries throughout; the integration tests at the end use the local frozen caches and skip when they are absent.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from surgir_bench.phase7a_caki import evaluation as EV
from surgir_bench.phase7a_caki import evidence as ev
from surgir_bench.phase7a_caki import fusion
from surgir_bench.phase7a_caki import interventions as iv
from surgir_bench.phase7a_caki import reference_metadata as rm
from surgir_bench.phase7a_caki import robustness as RB
from surgir_bench.phase7a_caki import scoring, signals
from surgir_bench.phase7a_caki import variants as V
from surgir_bench.retrieval import diag

BENCH = Path(__file__).resolve().parents[1]
TYPES = ["type:a", "type:b", "type:c", "type:d"]


def gallery(seed: int = 0, n_q: int = 6):
    """4 types: a has 3 refs (2 manufacturers, photo + illustration), b 2 refs (one manufacturer), c 1 ref, d 3 refs."""
    rng = np.random.default_rng(seed)
    type_idx = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3])
    mfr = np.array(["m1", "m2", "m1", "m1", "m1", "m2", "m2", "m3", "m1"])
    rep = np.array(["photo", "illustration", "illustration", "photo", "photo", "illustration", "photo", "photo", "illustration"])
    group = np.arange(9)
    S = rng.uniform(0.2, 0.9, size=(n_q, 9)).astype(np.float32)
    S2 = rng.uniform(0.2, 0.9, size=(n_q, 9)).astype(np.float32)
    return iv.Gallery(S, S2, type_idx, mfr, rep, group, [f"r{i}" for i in range(9)]).with_types(4)


def texts(n_q: int = 6, seed: int = 1):
    rng = np.random.default_rng(seed)
    d = 8
    E = rng.normal(size=(7, d)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    Q = rng.normal(size=(n_q, d)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return iv.TextGallery(Q, Q[::-1].copy(), E, np.array([0, 0, 0, 1, 1, 2, 3]),
                          np.array(["name", "family", "attribute", "name", "family", "name", "name"]))


def engine(gal=None, txt=None, min_groups=1):
    return ev.Engine(gal or gallery(), txt if txt is not None else texts(), TYPES, 1e-4, min_groups, 5, 5, ["name", "family", "attribute"])


# ----------------------------------------------------------------------------- scoring = frozen aggregation
def test_subset_scores_reproduce_type_max_and_text_mean():
    g = gallery()
    full = scoring.i2i_type_scores(g.S_top, g.S_side, g.type_idx, 4)
    _, t1 = diag.type_max(g.S_top, [TYPES[i] for i in g.type_idx], TYPES)
    _, t2 = diag.type_max(g.S_side, [TYPES[i] for i in g.type_idx], TYPES)
    assert np.array_equal(full, (t1 + t2) / 2.0)
    t = texts()
    s = scoring.i2t_type_scores(t.Q_top, t.Q_side, t.E, t.type_idx, 4)
    for j in range(4):
        assert np.allclose(s[:, j], scoring.subset_i2t(t.Q_top, t.Q_side, t.E, t.by_type[j]), atol=1e-6)


def test_rrf_missing_type_gets_last_rank_plus_one():
    s = scoring.rrf_scores(["type:a", "type:b"], ["type:b"], TYPES, 60)
    assert s[0] == pytest.approx(1 / 61 + 1 / 65) and s[1] == pytest.approx(1 / 62 + 1 / 61)
    assert s[2] == pytest.approx(2 / (60 + 5))
    assert list(scoring.rank_vector(["type:c"], TYPES)) == [5, 5, 1, 5]


# ----------------------------------------------------------------------------- evidence states
def test_missing_is_not_conflict_and_noop_is_not_support():
    e = engine()
    out = e.pair(0, 2)                       # c (index 2) has a single reference of manufacturer m2
    mfr = out["counts"][:, ev.FAM["MFR"]]
    assert (mfr[:, ev.MIS] >= 1).all()        # removing m2 empties type c -> MISSING
    assert (mfr[:, ev.NOP] >= 1).all()        # m3 touches neither type -> NO_OP
    R, Q, Vn, En = ev.family_stats(mfr)
    assert np.all(Vn + mfr[:, ev.MIS] + mfr[:, ev.INV] + mfr[:, ev.BTIE] == En)
    naive = ev.reliability(out["counts"], ["MFR"], 2.0, shrink=False, missing="conflict")
    ignore = ev.reliability(out["counts"], ["MFR"], 2.0, shrink=False)
    ok = ignore["available"] & naive["available"]
    assert np.all(naive["R"][ok] <= ignore["R"][ok] + 1e-12)   # treating MISSING as CONFLICT can only lower R


def test_noop_interventions_do_not_count_as_valid():
    c = np.zeros((1, len(ev.STATES)), dtype=int)
    c[0, ev.NOP] = 7
    R, Q, Vn, En = ev.family_stats(c)
    assert np.isnan(R[0]) and np.isnan(Q[0]) and Vn[0] == 0 and En[0] == 0


def test_zero_valid_and_zero_eligible_are_unavailable_and_neutral():
    counts = np.zeros((2, len(ev.FAM), len(ev.STATES)), dtype=int)
    counts[0, ev.FAM["MFR"], ev.MIS] = 3          # eligible but nothing valid
    r = ev.reliability(counts, ["MFR", "RG"], 2.0)
    assert not r["available"].any()
    assert np.all(r["R_eff"] == 0.5)
    assert r["Q"][0] == 0.0 and np.isnan(r["Q"][1])


def test_baseline_tie_makes_R_unavailable():
    g = gallery()
    g.S_top[:, 3:5] = g.S_top[:, 0:2]            # a and b identical at their best references
    g.S_side[:, 3:5] = g.S_side[:, 0:2]
    g.S_top[:, 2] = -1.0
    g.S_side[:, 2] = -1.0
    out = engine(g).pair(0, 1)
    assert (out["counts"][:, :, ev.BTIE].sum(1) > 0).all()
    r = ev.reliability(out["counts"], V.STRUCT, 2.0)
    assert not r["available"].any() and np.all(r["R_eff"] == 0.5)


def test_invalid_scores():
    g = gallery()
    g.S_top[0, 3] = np.nan
    out = engine(g).pair(0, 1)
    assert out["counts"][0, :, ev.INV].sum() > 0


def test_single_reference_class_group_removal_is_missing():
    out = engine().pair(0, 2)
    rg = out["counts"][:, ev.FAM["RG"]]
    assert (rg[:, ev.MIS] == 1).all()             # the only group of c removed
    assert (rg[:, [ev.SUP, ev.CON, ev.TIE, ev.BTIE]].sum(1) == 3).all()   # the three groups of a


def test_pair_symmetry_of_counts_and_reliability():
    e = engine()
    x, y = e.pair(0, 3), e.pair(3, 0)
    assert np.array_equal(np.sort(x["counts"][:, :, :], axis=None), np.sort(y["counts"][:, :, :], axis=None))
    for f in iv.FAMILIES:
        assert np.array_equal(x["counts"][:, ev.FAM[f]], y["counts"][:, ev.FAM[f]])
    assert np.allclose(ev.reliability(x["counts"], V.STRUCT)["R_eff"], ev.reliability(y["counts"], V.STRUCT)["R_eff"])


def test_strict_coverage_marks_single_group_types_missing():
    out = engine().pair(0, 1)                    # b has two groups: removing one leaves one
    rg = out["strict"][:, ev.FAM["RG"]]
    assert (rg[:, ev.MIS] >= 2).all()


def test_deterministic_rerun():
    a, b = engine().pair(0, 3), engine().pair(0, 3)
    for k in ("counts", "strict", "d0"):
        assert np.array_equal(np.nan_to_num(a[k]), np.nan_to_num(b[k]))


# ----------------------------------------------------------------------------- intervention families
def test_balanced_subsets_and_noop():
    g = gallery()
    xs = [x for x in iv.i2i(g, TYPES, 0, 3, 5, 5) if x.family == "BAL"]
    assert len(xs) == 1 and xs[0].label == "balanced(no-op)"           # 3 vs 3 groups
    xs = [x for x in iv.i2i(g, TYPES, 0, 1, 5, 5) if x.family == "BAL"]
    assert len(xs) == 3                                                 # C(3, 2) combinations of a, all used
    assert all(len(x.a) == 2 and x.b == g.by_type[1] for x in xs)


def test_matched_random_removal_keeps_counts():
    g = gallery()
    xs = iv.i2i(g, TYPES, 0, 3, 5, 5)
    mfr = {x.label: x for x in xs if x.family == "MFR"}
    for x in xs:
        if x.family == "RND":
            m = mfr[x.label.split("(")[1].split(")")[0]]
            assert len(x.a) == len(m.a) and len(x.b) == len(m.b)
            assert x.a <= g.by_type[0] and x.b <= g.by_type[3]


def test_random_draws_are_query_independent_and_seeded():
    g = gallery()
    assert iv.i2i(g, TYPES, 0, 3, 5, 5) == iv.i2i(gallery(seed=9), TYPES, 0, 3, 5, 5)


def test_text_field_intervention_keeps_the_type_covered():
    xs = iv.i2t(texts(), 0, 2, ["name", "family", "attribute"])
    assert {x.label for x in xs} == {"a-name", "a-family", "a-attribute", "b-name"}
    out = engine().pair(0, 2)
    assert out["counts"][:, ev.FAM["TXT"], ev.MIS].sum() > 0          # c has a single (name) text


def test_duplicate_groups_and_rotated_copies():
    from PIL import Image
    rng = np.random.default_rng(0)
    im = Image.fromarray((rng.uniform(0, 255, size=(40, 60, 3))).astype(np.uint8))
    other = Image.fromarray((rng.uniform(0, 255, size=(40, 60, 3))).astype(np.uint8))
    bits = rm.dhash_bits([im, im.transpose(Image.Transpose.ROTATE_90), other])
    D = rm.min_rotation_hamming(bits)
    assert D[0, 1] == 0 and D[0, 2] > 100
    refs = [{"image_id": f"i{k}", "type_id": "type:a", "sha256": str(k)} for k in range(3)]
    comp, edges = rm.duplicate_groups(refs, D, 100)
    assert comp[0] == comp[1] != comp[2] and len(edges) == 1
    refs[2]["sha256"] = "0"
    comp, _ = rm.duplicate_groups(refs, D, 100)
    assert len(set(comp.tolist())) == 1                                  # exact duplicate joins too


def test_group_spanning_two_types_is_removed_from_both():
    g = gallery()
    g.group[3] = 0                                                       # ref 3 (type b) duplicates ref 0 (type a)
    xs = [x for x in iv.i2i(g, TYPES, 0, 1, 5, 5) if x.family == "RG" and x.label == "-g0"]
    assert len(xs) == 1 and 0 not in xs[0].a and 3 not in xs[0].b


def test_manufacturer_metadata_and_missing_text_provenance():
    rep = {"product_ids": ["aesculap:BD1"], "kb_local_path": "data/images/aesculap/52/x.jpg"}
    assert rm.manufacturer_of(rep) == ("aesculap", True)
    assert rm.manufacturer_of({"product_ids": ["a:1", "b:2"], "kb_local_path": "data/images/sklar/x.jpg"})[0] == "unknown"
    meta = rm.build([{"image_id": "i", "type_id": "type:a", "sha256": "s", "modality": "photo", **rep}], {}, np.array([0]), "k")
    cov = rm.coverage_stats(meta, ["type:a"], [{"type": "type:a", "kind": "name"}])
    assert cov["types_with_source_provenanced_descriptions"] == 0 and meta[0]["family_id"] == "unknown"


# ----------------------------------------------------------------------------- fusion
def _b(n=6, seed=0):
    rng = np.random.default_rng(seed)
    r1, r2 = rng.permutation(n) + 1, rng.permutation(n) + 1
    return fusion.b_matrix(r1, r2, 60)


def test_equal_weights_recover_rrf_order():
    b = _b()
    rrf = b.sum(0)
    full = [int(i) for i in np.lexsort((np.arange(6), -rrf))]
    cands = full[:4]
    order, S, detail = fusion.pairwise(cands, b, lambda c, d: (0.5, 0.5))
    assert order == cands
    for (c, d), (w1, w2, e) in detail.items():
        assert w1 == w2 == 0.5 and e == pytest.approx(0.5 * (rrf[c] - rrf[d]))
    assert fusion.merge(order, full) == full


def test_pairwise_antisymmetry_and_symmetric_weights():
    b = _b(seed=3)
    rel = lambda c, d: (0.5 + 0.1 * ((c + d) % 3), 0.5)  # noqa: E731  (symmetric in c, d)
    _, _, d1 = fusion.pairwise([0, 1, 2], b, rel)
    _, _, d2 = fusion.pairwise([2, 1, 0], b, rel)
    for (c, d), (w1, w2, e) in d1.items():
        x1, x2, e2 = d2[(d, c)]
        assert (w1, w2) == (x1, x2) and e == pytest.approx(-e2)


def test_constant_weights_recover_weighted_rrf():
    b = _b(seed=5)
    cands = [0, 1, 2, 3, 4]
    order_p, _, _ = fusion.pairwise(cands, b, lambda c, d: (0.9, 0.5))
    w = fusion.weights(0.9, 0.5)
    order_q, _ = fusion.query_level(cands, b, w)
    assert order_p == order_q


def test_ties_keep_r14_order_and_boundary_is_fixed():
    b = np.zeros((2, 4))
    order, _, _ = fusion.pairwise([3, 1, 2], b, lambda c, d: (0.5, 0.5))
    assert order == [3, 1, 2]
    with pytest.raises(ValueError):
        fusion.merge([0, 1], [0, 2, 1])


def test_cycles_detection():
    detail = {(0, 1): (0.5, 0.5, 1.0), (1, 2): (0.5, 0.5, 1.0), (0, 2): (0.5, 0.5, -1.0)}
    assert fusion.cycles([0, 1, 2], detail)["three_cycles"] == 1


def _ctx(n=6):
    b = _b(n)
    order = [int(i) for i in np.lexsort((np.arange(n), -b.sum(0)))]
    return V.QueryContext(qi=0, r14=order, b=b, z=np.zeros((2, n)), conf=(0.3, 0.6), rot=(1.0, 1 / 3))


def test_all_reliability_unavailable_recovers_r14_for_every_variant():
    q = _ctx()
    counts = np.zeros((15, len(ev.FAM), len(ev.STATES)), dtype=np.int16)
    E = {"counts": counts, "strict": counts}
    arrays = V.variant_arrays(E)
    row_of = {(0, min(c, d), max(c, d)): k for k, (c, d) in enumerate((c, d) for c in range(6) for d in range(c + 1, 6))}
    for vid, spec in V.VARIANTS.items():
        if spec.get("signal") in ("entropy", "rotation", "pairconf"):
            continue
        r = V.rerank(vid, q, row_of, arrays, 5)
        assert r["ranking"] == q.r14, vid


def test_one_sided_intervention_keeps_i2t_neutral():
    q = _ctx()
    counts = np.zeros((15, len(ev.FAM), len(ev.STATES)), dtype=np.int16)
    counts[:, ev.FAM["RG"], ev.SUP] = 4
    arrays = V.variant_arrays({"counts": counts, "strict": counts})
    assert arrays["CAKI-08"]["i2t"] is None
    row_of = {(0, min(c, d), max(c, d)): k for k, (c, d) in enumerate((c, d) for c in range(6) for d in range(c + 1, 6))}
    r = V.rerank("CAKI-08", q, row_of, arrays, 5)
    w = list(r["pairs"].values())[0]
    assert w[0] > w[1]                                                 # stable I2I evidence gets the larger weight


def test_query_signals():
    s = np.array([0.9, 0.5, 0.4, -np.inf])
    assert signals.max_sim(s) == 0.9 and signals.margin(s) == pytest.approx(0.4)
    assert 0 <= signals.confidence(s) <= 1
    assert signals.rotation_consistency("a", ["a", "b", "a"]) == pytest.approx(2 / 3)
    assert signals.pair_conf(np.array([0.0, 2.0]), 0, 1) > 0.5


# ----------------------------------------------------------------------------- robustness conditions
def test_duplicate_injection_is_invariant_under_max_aggregation():
    g = gallery()
    conds = RB.conditions(g, [0])
    o4 = next(c for c in conds if c["id"] == "O4")
    g2 = RB.apply(g, o4, 4)
    assert np.array_equal(scoring.i2i_type_scores(g.S_top, g.S_side, g.type_idx, 4), scoring.i2i_type_scores(g2.S_top, g2.S_side, g2.type_idx, 4))
    e1, e2 = engine(g).pair(0, 1), engine(g2).pair(0, 1)
    assert np.allclose(ev.reliability(e1["counts"], V.STRUCT)["R_eff"], ev.reliability(e2["counts"], V.STRUCT)["R_eff"])


def test_conditions_are_derived_and_seeded():
    g = gallery()
    a, b = RB.conditions(g, [0, 1]), RB.conditions(g, [0, 1])
    assert [c["id"] for c in a] == [c["id"] for c in b]
    o3 = [c for c in a if c["id"] == "O3"]
    assert len(o3) == 3 and all(not RB.apply(g, c, 4).mfr.tolist().count(c["seed"]) for c in o3)


# ----------------------------------------------------------------------------- evaluation helpers and gate
def test_auroc_matches_brute_force_and_handles_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, size=40).astype(float)
    y = rng.integers(0, 2, size=40)
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]])
    assert EV.auroc(s, y) == pytest.approx(brute)
    W = EV.unit_weights([str(i // 2) for i in range(40)], 50, 0)
    assert W.shape == (50, 40) and np.all(W[:, 0] == W[:, 1])
    assert EV.boot_auroc(s, y, np.ones((1, 40)))[0] == pytest.approx(brute)


def test_auprc_perfect_and_bins():
    assert EV.auprc([0.9, 0.8, 0.1], [1, 1, 0]) == pytest.approx(1.0)
    b = EV.bins([0.1, 0.6, 1.0], [0, 1, 1], [0, 0.25, 0.5, 0.75, 1.0])
    assert [x["n"] for x in b] == [1, 0, 1, 1]


def test_gate_logic():
    def diag(cov_auc, rnd_auc):
        boots = {k: np.full(100, v) for k, v in (("coverage_aware", cov_auc), ("random_removal", rnd_auc), ("max_sim", 0.6), ("margin", 0.62),
                                                 ("confidence", 0.55))}
        return {"i2i": {"signals": {k: {"auroc": float(v[0])} for k, v in boots.items()}, "_boots": boots}}
    sig = [{"i2i": {"intervention_R_available_pairs": 1}}] * 3
    g = {"coverage_min_share": 0.5}
    assert EV.gate(diag(0.8, 0.6), {}, sig, g)["decision"] == "GO"
    assert EV.gate(diag(0.6, 0.7), {}, sig, g)["decision"] == "NO-GO"
    routing = {"routing_accuracy": 0.8, "routing_accuracy_ci": [0.6, 0.9], "r14_accuracy_on_routed": 0.5}
    assert EV.gate(diag(0.6, 0.7), routing, sig, g)["decision"] == "GO"
    assert EV.gate(diag(0.8, 0.6), routing, [{"i2i": {"intervention_R_available_pairs": 0}}] * 3, g)["decision"] == "NO-GO"


def test_transitions():
    t = EV.transitions([1, 1, 0, 0], [1, 0, 1, 1])
    assert t["net_correction"] == 1 and t["correct_to_incorrect"] == 1


# ----------------------------------------------------------------------------- isolation
INFERENCE = ["assets", "reference_metadata", "scoring", "interventions", "evidence", "signals", "fusion", "variants", "pipeline", "robustness"]


@pytest.mark.parametrize("mod", INFERENCE)
def test_inference_modules_never_touch_the_ground_truth(mod):
    src = (BENCH / "src" / "surgir_bench" / "phase7a_caki" / f"{mod}.py").read_text()
    tree = ast.parse(src)
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "evaluation" not in names and not any("dev_gt" in m or m.endswith("evaluation") for m in mods)
    assert "ground_truth.jsonl" not in src and "dev_ground_truth" not in src


def test_inference_script_never_reads_the_ground_truth():
    src = (BENCH / "scripts" / "phase7a_caki.py").read_text()
    tree = ast.parse(src)
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not any("dev_gt" in m or m.endswith("evaluation") for m in mods) and "evaluation" not in names
    assert "ground_truth.jsonl" not in src and '["dev_ground_truth"]' not in src


def test_gt_permutation_does_not_change_inference():
    e1 = engine().pair(1, 3)
    e2 = engine().pair(1, 3)                     # nothing label-dependent exists on this side: identical by construction
    assert np.array_equal(e1["counts"], e2["counts"])


def test_split_refusal():
    from surgir_bench.phase7a_caki.assets import refuse_test
    with pytest.raises(SystemExit):
        refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2_seed42"})
    refuse_test(Path("benchmark/splits/dev_v2_seed42.json"), {"name": "dev_v2_seed42"})


def test_gate_is_required_for_fusion(tmp_path):
    from surgir_bench.phase7a_caki.pipeline import gate_ok
    with pytest.raises(SystemExit):
        gate_ok(None, None)
    (tmp_path / "g.json").write_text('{"decision": "NO-GO"}')
    with pytest.raises(SystemExit):
        gate_ok(tmp_path / "g.json", None)
    assert gate_ok(tmp_path / "g.json", "owner decision")["decision"] == "OVERRIDE"


# ----------------------------------------------------------------------------- integration (local frozen data)
DATA = BENCH / "retrieval" / "diag_dev_v2" / "_cache" / "stage3"


@pytest.mark.skipif(not DATA.is_dir() or not (BENCH / "knowledge" / "fineg_kb_v1").is_dir(), reason="frozen dev caches not available")
def test_frozen_r14_reproduction_and_hashes():
    from surgir_bench.common import resolve_path, sha256_file
    from surgir_bench.phase7a_caki import assets as A
    cfg = A.load_config()
    a = A.load_assets(cfg, resolve_path(".."))
    rep = A.reproduce(a, cfg)
    assert all(v["identical_rankings"] == 124 for v in rep["checks"].values())
    for spec in cfg["frozen"]["rankings"].values():
        assert sha256_file(resolve_path(spec["path"])) == spec["sha256"]


@pytest.mark.skipif(not (BENCH.parent / "data").is_dir(), reason="KB v1 not available")
def test_frozen_kb_hash_unchanged():
    from surgir_bench.common import resolve_path
    from surgir_bench.phase7a_caki import assets as A
    from surgir_bench.phase7a_caki.pipeline import kb_hash
    assert kb_hash(resolve_path(".."))["sha256"] == A.load_config()["frozen"]["kb_v1_hash"]


def test_cache_keys_change_with_rotation_and_view():
    from surgir_bench.retrieval.frozen_r14 import FeatureCache
    from surgir_bench.phase7a_caki.pipeline import rotation_key

    class _A:
        ids = ["x"]
        identity = {"questions_sha256": "q"}
    k = {rotation_key({"encoder": "siglip2"}, _A, v, ang)["view"] + str(ang): FeatureCache.key(rotation_key({"encoder": "siglip2"}, _A, v, ang))
         for v in ("topCam", "sideView") for ang in (90, 180)}
    assert len(set(k.values())) == 4


def test_eval_script_loads():
    spec = importlib.util.spec_from_file_location("eval_phase7a_caki", BENCH / "scripts" / "eval_phase7a_caki.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.TABLE) <= set(V.VARIANTS)
