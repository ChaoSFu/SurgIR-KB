"""Next Generation phase 2: part ROIs, KB inventory, KB-only matching helpers and the dev-only guard (offline)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from surgir_bench.retrieval import part_roi
from surgir_bench.retrieval.ng2_kb import Inventory, source_key

BENCH = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- ROIs
def catalogue(n_rings: int) -> Image.Image:
    im = Image.new("RGB", (600, 300), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([60, 140, 420, 160], fill=(90, 90, 90))                    # shank and jaws
    for k in range(n_rings):
        y = 60 + 120 * k
        d.ellipse([430, y, 530, y + 90], outline=(80, 80, 80), width=14)    # finger ring
        d.rectangle([400, min(145, y + 45), 440, max(155, y + 45)], fill=(90, 90, 90))
    return im


@pytest.mark.parametrize("n, status", [(2, "ok"), (1, "one_ring"), (0, "no_ring")])
def test_ring_pair(n, status):
    r = part_roi.ring_pair(catalogue(n))
    assert r["status"] == status
    if status == "ok":
        x0, y0, x1, y1 = r["box"]
        assert x0 <= 440 and x1 >= 520 and y0 <= 70 and y1 >= 260         # both rings inside
        assert x0 > 100                                                       # not the working end
    else:
        assert r["box"] is None


def tray(cross: bool) -> Image.Image:
    im = Image.new("RGB", (1000, 1000), (40, 50, 140))                      # blue tray
    d = ImageDraw.Draw(im)
    d.rectangle([300, 100, 360, 900], fill=(40, 220, 240))                  # cyan holder
    x0 = 150 if cross else 330
    d.rectangle([x0, 480, 900, 500], fill=(200, 200, 200))                  # steel instrument
    d.rectangle([860, 470, 900, 510], fill=(210, 210, 210))                 # working end
    if cross:
        d.rectangle([150, 440, 300, 540], fill=(200, 200, 200))
    return im


def test_query_top_rois_working_end_and_handle():
    r = part_roi.query_top_rois(tray(cross=False))
    assert r["working_end"]["status"] == "ok" and r["layout"]["side"] == "right"
    x0, y0, x1, y1 = r["working_end"]["box"]
    assert x0 > 700 and x1 >= 900 and y0 < 480 and y1 > 500                # the far end, not the holder
    assert r["handle"]["status"] == "ok"
    hx0, _, hx1, _ = r["handle"]["box"]
    assert hx0 < 300 and hx1 > 360                                          # the holder band, widened
    r2 = part_roi.query_top_rois(tray(cross=True))
    assert r2["handle"]["status"] == "crosses_holder" and r2["handle"]["box"] is None


def test_query_top_rois_without_holder():
    im = Image.new("RGB", (400, 400), (40, 50, 140))
    r = part_roi.query_top_rois(im)
    assert r["working_end"]["status"] == "no_holder" and r["handle"]["box"] is None


# ----------------------------------------------------------------------------- KB inventory
def write_jsonl(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture()
def kb(tmp_path):
    """Four products of two types: A1 and A2 share a global drawing (one group), B1 / B2 are separate;
    B2's part is a pHash near-duplicate of A1's part; B1's global comes from the same PDF page as A2's part."""
    imgs, g_rows, p_rows = [], [], []

    def img(iid, prods, url, ref, near=()):
        imgs.append({"image_id": iid, "product_id": prods[0], "product_ids": prods, "sha256": iid * 4, "source_url": url,
                     "source_ref_id": ref, "near_duplicate_of": list(near), "local_path": f"data/images/{iid}.png"})

    def row(rows, iid, prods, t, mod="illustration", part=False):
        r = {"image_id": iid, "product_ids": prods, "type_ids": [t], "modality": mod, "local_path": f"data/images/{iid}.png",
             "source_type": "official_pdf_embedded", "near_duplicate_of": []}
        if part:
            r.update(part_names=["jaws"], part_ids=[f"part:{iid}"])
        rows.append(r)

    img("gA", ["k:A1", "k:A2"], "x.pdf#page=3", "src:k:p3:gA")
    img("pA1", ["k:A1"], "x.pdf#page=4", "src:k:p4:pA1")
    img("pA2", ["k:A2"], "x.pdf#page=9", "src:k:p9:pA2")
    img("gB1", ["a:B1"], "x.pdf#page=9", "src:a:p9:gB1")
    img("pB1", ["a:B1"], "https://a/1", "src:a:w1:pB1")
    img("gB2", ["a:B2"], "https://a/2", "src:a:w2:gB2")
    img("pB2", ["a:B2"], "https://a/3", "src:a:w3:pB2", near=["pA1"])
    row(g_rows, "gA", ["k:A1", "k:A2"], "type:a")
    row(g_rows, "gB1", ["a:B1"], "type:b", "photo")
    row(g_rows, "gB2", ["a:B2"], "type:b", "photo")
    row(p_rows, "pA1", ["k:A1"], "type:a", part=True)
    row(p_rows, "pA2", ["k:A2"], "type:a", part=True)
    row(p_rows, "pB1", ["a:B1"], "type:b", "photo", part=True)
    row(p_rows, "pB2", ["a:B2"], "type:b", "photo", part=True)
    write_jsonl(tmp_path / "data/manifests/images.jsonl", imgs)
    write_jsonl(tmp_path / "data/knowledge_cards/part_visual_cards.jsonl", [{"part_id": f"part:{r['image_id']}", "review_status": "x"} for r in p_rows])
    vis = tmp_path / "data/processed/vision"
    write_jsonl(vis / "global_rows.jsonl", g_rows)
    write_jsonl(vis / "part_rows.jsonl", p_rows)
    rng = np.random.default_rng(0)
    np.save(vis / "global_vectors.npy", rng.normal(size=(len(g_rows), 8)).astype(np.float32))
    np.save(vis / "part_vectors.npy", rng.normal(size=(len(p_rows), 8)).astype(np.float32))
    (vis / "meta.json").write_text(json.dumps({"model_id": "m"}))
    types = {"type:a": {"family": "f1"}, "type:b": {"family": "f1"}}
    return Inventory(tmp_path, types)


def test_inventory_groups_and_relations(kb):
    assert set(kb.products) == {"k:A1", "k:A2", "a:B1", "a:B2"}
    groups = {tuple(g["products"]) for g in kb.groups.values()}
    assert ("k:A1", "k:A2") in groups and ("a:B1",) in groups and ("a:B2",) in groups   # shared drawing -> one group
    assert kb.related("pA1", "pB2") == ["phash_near_duplicate"]
    assert kb.related("pA2", "gB1") == ["same_source"]                     # same PDF page
    assert kb.related("gB1", "gB2") == []
    assert source_key({"source_url": "x.pdf#page=9"}) == "pdf:x.pdf#page=9"


# ----------------------------------------------------------------------------- matching helpers
def test_match_helpers_rank_family_and_compare(kb):
    m = load_script("ng2_kb_match")
    order = m.ranking({"type:a": 0.5, "type:b": 0.9})
    assert order == ["type:b", "type:a"]
    rec = m.record(kb, "type:a", order)
    assert rec["rank"] == 2 and rec["family_rank"] == 2 and rec["n_family_types"] == 2
    recs = {"q1": {"rank": 1, "n_types": 2, "family_rank": 1, "n_family_types": 2},
            "q2": {"rank": 3, "n_types": 4, "family_rank": 1, "n_family_types": 1}}
    x = m.metrics(recs)
    assert x["R@1"] == 0.5 and x["R@5"] == 1.0 and x["family_n"] == 1 and x["family_R@1"] == 1.0
    assert m.finite(-np.inf) is None


class StubFeatures:
    """Deterministic features: every image of type a points one way, type b the other; no handles."""

    def __init__(self, inv):
        self.inv = inv

    def handle_boxes(self, iid):
        return []

    def get(self, enc, key):
        t = (self.inv.global_rows.get(key[1]) or self.inv.part_rows.get(key[1]))["type_ids"][0]
        return np.array([1.0, 0.0]) if t == "type:a" else np.array([0.0, 1.0])


def test_evaluate_excludes_related_groups_for_every_level(kb):
    m = load_script("ng2_kb_match")
    review = {i: {"review_view": "whole"} for i in kb.global_rows} | {i: {"review_view": "we"} for i in kb.part_rows}
    qside, gside = m.build_pool(kb, review, ("we",), None, None)
    assert len(qside) == 3
    rel = m.related_groups(kb, sorted(kb.groups))
    gA = next(g for g, v in kb.groups.items() if "k:A1" in v["products"])
    gB2 = next(g for g, v in kb.groups.items() if v["products"] == ["a:B2"])
    assert gB2 in rel[gA]                                                    # pHash link between their parts
    out = m.evaluate(kb, StubFeatures(kb), qside, gside, rel, "any", ("L0", "L1", "L0+L1"), False)
    # group A's only other type-a group does not exist -> not evaluable; B1 and B2 see each other unless related
    assert gA not in out["L0"]
    assert set(out["L0"]) == set(out["L1"]) == set(out["L0+L1"])
    for q in out["L0"]:
        assert out["L0"][q]["rank"] == 1 and out["L1"][q]["rank"] == 1


# ----------------------------------------------------------------------------- dev-only guard
def test_audit_refuses_test_splits(tmp_path):
    a = load_script("ng2_audit")
    with pytest.raises(SystemExit, match="dev_v2 only"):
        a.refuse_test(tmp_path / "test_v2_seed42.json", {"name": "test_v2"})
    a.refuse_test(tmp_path / "dev_v2_seed42.json", {"name": "dev_v2"})
    assert a.roi_decision(9, 10, 10)["decision"] == "usable"
    assert a.roi_decision(89, 100, 100)["decision"] == "blocked"
    assert a.roi_decision(10, 10, 30)["decision"] == "blocked"            # precise but covers too little
