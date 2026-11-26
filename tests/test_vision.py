"""Vision stage without loading the encoder: preprocessing, feature combination, FAISS search, confusable logic."""
import numpy as np
import pytest
from PIL import Image

faiss = pytest.importorskip("faiss")

from surgir_kb.common.core import write_jsonl
from surgir_kb.vision import embed as E
from surgir_kb.vision import index as X


def test_pad_to_square_keeps_whole_instrument_and_background():
    im = Image.new("RGB", (400, 60), (128, 128, 128))          # elongated, studio-grey background
    im.paste((10, 10, 10), (0, 20, 400, 40))                    # thin dark instrument spanning full width
    sq = E.pad_to_square(im)
    assert sq.size == (400, 400)
    a = np.asarray(sq)
    assert tuple(a[0, 0]) == (128, 128, 128)                    # padding uses the border background, not white
    assert (a[190:210, :, 0] < 50).all(axis=0).sum() >= 390     # nothing cropped along the long axis
    assert E.to_tensor_array(im, 448).shape == (3, 448, 448)


def test_combine_is_unit_norm():
    v = E.combine(np.random.rand(5, 768).astype("float32"), np.random.rand(5, 768).astype("float32"))
    assert v.shape == (5, 1536) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_confusables_and_search(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    base = {t: rng.normal(size=64) for t in "ABCD"}
    base["B"] = base["A"] + 0.15 * rng.normal(size=64)          # B looks like A
    rows, vecs = [], []
    for t in "ABCD":
        for i in range(3):
            rows.append({"view_id": f"img:{t}{i}", "image_id": f"img:{t}{i}", "type_ids": [f"type:{t}"], "modality": "photo",
                         "near_duplicate_of": [], "product_ids": [f"p:{t}{i}"], "image_role": "global_photo"})
            vecs.append(base[t] + 0.05 * rng.normal(size=64))
    rows.append({"view_id": "img:AB", "image_id": "img:AB", "type_ids": ["type:A", "type:B"], "modality": "photo",
                 "near_duplicate_of": [], "product_ids": [], "image_role": "global_photo"})   # shared -> excluded
    vecs.append(base["C"])
    vecs = E.l2n(np.array(vecs, dtype="float32"))
    vc = {"out_dir": str(tmp_path), "confusables": {"min_images_per_type": 2, "top_k_per_type": 1, "min_z": 0.5, "min_cosine": 0.5},
          "model_id": "test", "revision": "0", "feature": "cls+meanpatch"}
    monkeypatch.setattr(X, "vision_config", lambda: vc)
    monkeypatch.setattr(E, "vision_config", lambda: vc)
    np.save(tmp_path / "global_vectors.npy", vecs)
    write_jsonl(tmp_path / "global_rows.jsonl", rows)
    X.visual_confusables(None)
    from surgir_kb.common.core import read_jsonl
    pairs = {(r["type_a"], r["type_b"]) for r in read_jsonl(tmp_path / "visual_confusables.jsonl")}
    assert ("type:A", "type:B") in pairs
    X.build_indices(None)
    hits = X.search("global", vecs[0], 3)[0]
    assert hits[0][0] == 0 and abs(hits[0][1] - 1.0) < 1e-4    # a view is its own nearest neighbour


def test_numpy_fallback_matches_faiss(tmp_path, monkeypatch):
    import sys
    vecs = E.l2n(np.random.default_rng(1).normal(size=(30, 16)).astype("float32"))
    vc = {"out_dir": str(tmp_path)}
    monkeypatch.setattr(X, "vision_config", lambda: vc)
    np.save(tmp_path / "global_vectors.npy", vecs)
    X.build_indices(None)
    a = X.search("global", vecs[3], 5)[0]
    monkeypatch.setitem(sys.modules, "torch", object())       # pretend torch is loaded -> NumPy path
    b = X.search("global", vecs[3], 5)[0]
    assert [i for i, _ in a] == [i for i, _ in b]
