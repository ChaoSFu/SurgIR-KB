"""Next Generation phase 3: family priors (3A) and domain-reducing whole-instrument representations (3B), offline."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from surgir_bench.retrieval import domain_repr as dr
from surgir_bench.retrieval import hierarchy as hz

BENCH = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAM = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "c1": "C"}


# ----------------------------------------------------------------------------- 3A
def test_family_texts_follow_the_r13_family_phrase():
    t = hz.family_texts({"thumb_forceps": "Thumb Forceps (dressing / tissue)", "hooks": "Hooks"})
    assert t["thumb_forceps"] == "a photo of a surgical instrument from the Thumb Forceps family."
    assert t["hooks"] == "a photo of a surgical instrument from the Hooks family."


def test_h1_order_aux_and_rrf_keep_the_top_k_set_and_the_tail():
    ranking = ["b1", "a1", "c1", "a2", "b2", "a3", "x9", "x8"]
    top = ranking[:6]
    order = hz.h1_family_order(top, FAM)
    assert order == ["B", "A", "C"]
    aux = hz.aux_ranking(top, FAM, order)
    assert aux == ["b1", "b2", "a1", "a2", "a3", "c1"]
    fused = hz.rrf_rerank(ranking, aux, k=6)
    assert sorted(fused[:6]) == sorted(top) and fused[6:] == ["x9", "x8"]
    assert fused[0] == "b1"                                           # first in both rankings
    assert fused.index("b2") < fused.index("c1")                      # same-family support moves b2 up, nothing is dropped
    with pytest.raises(ValueError):
        hz.rrf_rerank(ranking, ["b1", "a1"], k=6)


def test_score_family_order_and_oracle_is_family_first():
    assert hz.score_family_order({"A": 0.2, "B": 0.5, "C": 0.5}) == ["B", "C", "A"]
    r = ["b1", "a1", "c1", "a2", "b2", "x9"]
    assert hz.oracle_family_first(r, FAM | {"x9": "X"}, "A", k=5) == ["a1", "a2", "b1", "c1", "b2", "x9"]


def test_hierarchy_evaluator_summary_and_dev_guard(tmp_path):
    ev = load_script("eval_ng3_hierarchy")
    s = ev.summary([1, 4, None, 12])
    assert s["R@1"] == 0.25 and s["R@5"] == 0.5 and s["R@20"] == 0.75 and s["MRR"] == round((1 + 0.25 + 0 + 1 / 12) / 4, 6)
    with pytest.raises(SystemExit, match="dev_v2 only"):
        ev.refuse_test(tmp_path / "test_v2_seed42.json", {"name": "test_v2"})
    rk = load_script("ng3_hierarchy")
    with pytest.raises(SystemExit, match="dev_v2 only"):
        rk.refuse_test(tmp_path / "x.json", {"name": "test_v2"})


# ----------------------------------------------------------------------------- 3B representations
def instrument(w=600, h=300, angle=0, scale=1.0) -> Image.Image:
    im = Image.new("RGB", (int(w * scale), int(h * scale)), "white")
    d = ImageDraw.Draw(im)
    s = scale
    d.rectangle([40 * s, 140 * s, 420 * s, 165 * s], fill=(70, 70, 70))
    d.ellipse([420 * s, 60 * s, 540 * s, 150 * s], outline=(70, 70, 70), width=int(16 * s))
    d.ellipse([420 * s, 160 * s, 540 * s, 250 * s], outline=(70, 70, 70), width=int(16 * s))
    return im.rotate(angle, expand=True, fillcolor="white") if angle else im


def test_grayscale_and_edge_map_keep_aspect():
    im = instrument()
    g = dr.grayscale(im)
    a = np.asarray(g)
    assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()
    e = dr.edge_map(im)
    assert max(e.size) == dr.EDGE["long_side"] and abs(e.width / e.height - 2.0) < 0.01
    x = np.asarray(e.convert("L"))
    assert x.mean() > 200 and x.min() < 60                            # mostly white, dark outlines


def test_silhouette_fills_rings_and_descriptors_are_invariant():
    m, st = dr.silhouette(instrument())
    assert st == "ok"
    assert m[105, 480] and m[205, 480]                                # ring interiors filled
    d0 = dr.descriptors(m)
    d1 = dr.descriptors(dr.silhouette(instrument(angle=90, scale=1.5))[0])
    assert abs(d0["aspect"] - d1["aspect"]) < 0.03
    assert abs(d0["solidity"] - d1["solidity"]) < 0.03
    assert np.abs(d0["hu"][:2] - d1["hu"][:2]).max() < 0.1
    metric = dr.ShapeMetric([d0, d1, dr.descriptors(dr.silhouette(instrument(w=300, h=300))[0])])
    assert metric.distance(d0, d0) == 0.0
    flipped = dict(d0, profile=d0["profile"][::-1])
    assert metric.distance(d0, flipped) == pytest.approx(0.0, abs=1e-9)   # profile compared in both directions


def test_empty_image_has_no_silhouette():
    m, st = dr.silhouette(Image.new("RGB", (100, 50), "white"))
    assert st == "no_foreground" and not m.any()


# ----------------------------------------------------------------------------- 3B protocol helpers
def test_domain_script_transform_audit_and_evaluate():
    g = load_script("ng3_domain_match")
    sq = g.transform("G2", instrument())
    assert sq.width == sq.height == dr.EDGE["long_side"]
    assert g.transform("G1", instrument()).size == (600, 600)
    rows = [{"mask_status": "ok", "review_mask": "ok", "modality": "photo"}] * 9 + [{"mask_status": "ok", "review_mask": "fail", "modality": "photo"}]
    assert g.mask_audit(rows)["decision"] == "usable"
    rows2 = rows[:8] + [{"mask_status": "ok", "review_mask": "fail", "modality": "photo"}] * 2
    assert g.mask_audit(rows2)["decision"] == "blocked"                 # 80% < 90%

    class Inv:
        groups = {"q": {"type_id": "t1", "brands": ["k"]}, "r1": {"type_id": "t1", "brands": ["a"]}, "r2": {"type_id": "t2", "brands": ["k"]}}

        def modality(self, i):
            return "photo"

        def family(self, t):
            return "f"

    class Sim:
        S = {("G0", "iq", "i1"): 0.4, ("G0", "iq", "i2"): 0.9, ("G1", "iq", "i1"): 0.8, ("G1", "iq", "i2"): 0.1}

        def get(self, lv, a, b):
            return self.S.get((lv, a, b), 0.0)

    qside = {"q": {"global": ["iq"]}}
    gside = {"r1": {"global": ["i1"]}, "r2": {"global": ["i2"]}, "q": {"global": ["iq"]}}
    out = g.evaluate(Inv(), Sim(), qside, gside, {}, "any", ("G0", "G1"))
    assert out["G0"]["q"]["rank"] == 2 and out["G1"]["q"]["rank"] == 1
    other = g.evaluate(Inv(), Sim(), qside, gside, {}, "other", ("G0",))     # cross-brand: r2 (same brand) is dropped
    assert other["G0"]["q"]["rank"] == 1 and other["G0"]["q"]["n_types"] == 1
    sub = g.evaluate(Inv(), Sim(), qside, gside, {}, "any", ("G0",), keep={"iq", "i2"})
    assert "q" not in sub["G0"]                                        # its type has no reference left in the subset
