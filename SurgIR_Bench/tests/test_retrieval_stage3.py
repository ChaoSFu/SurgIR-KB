"""Stage-3 retrieval diagnostics (offline: tiny random DINOv3, no downloads): DINOv3 token handling and preprocessing,
missing weights are reported (never downloaded), deterministic KB type texts, rank fusion, the alignment audit's name
coverage, ground-truth and test-split isolation."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import BENCH
from PIL import Image

from surgir_bench.retrieval import type_text
from surgir_bench.retrieval.encoders import DINOv3Encoder, SigLIP2Encoder, l2n, make_encoder, pad_to_square


def _script(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dinov3_excludes_register_tokens_and_matches_kb_preprocessing():
    torch = pytest.importorskip("torch")
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    torch.manual_seed(0)
    cfg = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, patch_size=16, image_size=32,
                          num_register_tokens=2)
    enc = DINOv3Encoder.from_model(DINOv3ViTModel(cfg), {"image_size": 32})
    ims = [Image.fromarray(np.random.default_rng(i).integers(0, 255, (20, 40, 3), dtype=np.uint8)) for i in range(3)]
    x = np.stack([enc.preprocess(im) for im in ims])
    assert x.shape == (3, 3, 32, 32)
    cls_, patch = enc.tokens(x)
    assert cls_.shape == (3, 32) and patch.shape == (3, 4, 32)                       # 2 x 2 patches; 2 registers dropped
    with torch.no_grad():
        hs = enc.model(pixel_values=torch.from_numpy(x)).last_hidden_state.numpy()
    assert np.allclose(patch, hs[:, 3:]) and np.allclose(cls_, hs[:, 0])
    f = enc.encode_images(ims)
    want = l2n(np.concatenate([l2n(hs[:, 0]), l2n(hs[:, 3:].mean(axis=1))], axis=1))
    assert f.shape == (3, 64) and np.allclose(f, want, atol=1e-5)
    enc_cls = DINOv3Encoder.from_model(enc.model, {"image_size": 32, "feature_type": "cls"})
    assert np.allclose(enc_cls.encode_images(ims), l2n(hs[:, 0]), atol=1e-5)
    with pytest.raises(ValueError):
        DINOv3Encoder({"image_size": 450})
    kb_src = BENCH.parent / "src"
    if (kb_src / "surgir_kb/vision/embed.py").exists():                              # same padding rule as the KB DINOv2 encoder
        sys.path.insert(0, str(kb_src))
        from surgir_kb.vision.embed import pad_to_square as kb_pad
        assert np.array_equal(np.asarray(pad_to_square(ims[0])), np.asarray(kb_pad(ims[0])))


def test_missing_weights_are_reported_not_downloaded(tmp_path):
    for name in ("dinov3", "siglip2"):
        e = make_encoder(name, {"model_path": str(tmp_path / "missing"), "local_files_only": True})
        with pytest.raises((FileNotFoundError, OSError)):
            e.load()
    assert SigLIP2Encoder({}).identity()["model_id"] == "google/siglip2-base-patch16-384"
    with pytest.raises(ValueError):
        make_encoder("clip", {})


def test_type_texts_are_deterministic_and_visual_only():
    card = {"instrument_type_id": "type:kelly", "canonical_name": "Kelly Hemostatic Forceps", "family_name": "Hemostatic Forceps (ring)",
            "common_attributes": [{"attribute": "jaw_surface", "value": "serrated"}, {"attribute": "pattern_weight", "value": "delicate"},
                                  {"attribute": "handle_design", "value": "ring_handle"}, {"attribute": "overall_length", "value": 140.0}],
            "variable_attributes": [{"attribute": "curvature", "values": {"curved": 11, "straight": 3}},
                                    {"attribute": "tungsten_carbide_inserts", "values": {"True": 2}},
                                    {"attribute": "prong_count", "values": {"1": 4, "2": 2, "3": 2, "6": 1}}]}
    other = {"instrument_type_id": "type:plain", "canonical_name": "Plain Probe", "family_name": "Probes"}
    names = [{"instrument_type_id": "type.kelly", "verified_aliases": ["Kelly Clamp", "kelly hemostatic forceps"]}]
    texts, cov = type_text.build([card, other], names, ["type:kelly", "type:plain", "type:absent"])
    k = [x["text"] for x in texts["type:kelly"]]
    assert k[:3] == ["a photo of a Kelly Hemostatic Forceps, a surgical instrument.", "a photo of a Kelly Clamp, a surgical instrument.",
                     "a photo of a Kelly Hemostatic Forceps, a surgical instrument from the Hemostatic Forceps family."]
    assert "a photo of a Kelly Hemostatic Forceps with jaw surface: serrated." in k
    assert "a photo of a Kelly Hemostatic Forceps with handle design: ring handle." in k
    assert "a photo of a Kelly Hemostatic Forceps with curvature: curved or straight." in k
    assert "a photo of a Kelly Hemostatic Forceps with prong count: 1 or 2 or 3." in k              # at most 3 values, by frequency
    assert not any(w in " ".join(k) for w in ("delicate", "140", "tungsten"))                      # non-visual attributes left out
    assert cov["types_without_card"] == ["type:absent"] and cov["types_name_and_family_only"] == ["type:plain"]
    assert type_text.build([card, other], names, ["type:kelly", "type:plain", "type:absent"]) == (texts, cov)


def test_rrf_alignment_names_and_isolation():
    mod = _script("retrieval_stage3")
    s = mod.rrf(["a", "b", "c"], ["c", "a", "b"], ["a", "b", "c", "d"], 60)
    assert np.allclose(s, [1 / 61 + 1 / 62, 1 / 62 + 1 / 63, 1 / 63 + 1 / 61, 2 / 65])
    with pytest.raises(SystemExit):
        mod.refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2"})
    src = "".join((BENCH / p).read_text() for p in ("scripts/retrieval_stage3.py", "src/surgir_bench/retrieval/encoders.py",
                                                     "src/surgir_bench/retrieval/type_text.py"))
    assert "ground_truth" not in src.replace("ground_truth_read", "") and "evaluated_results" not in src
    audit = _script("kb_alignment_audit")
    assert audit.name_coverage("Kelly Clamp", ["Kelly Hemostatic Forceps", "Kelly Clamp"]) == "name_exact"
    assert audit.name_coverage("Backhaus Clamp", ["Backhaus Towel Clamp"]) == "eponym_equivalent"
    assert audit.name_coverage("Rake Retractor", ["Volkmann Rake Retractor"]) == "generic_to_specific"
    assert audit.name_coverage("Edna Clamp", ["Towel Clamp (perforating / non-perforating)"]) == "name_differs"


def test_siglip2_texts_are_lowercased_before_tokenising():
    torch = pytest.importorskip("torch")
    seen = []

    class Tok:
        def __call__(self, texts, **kw):
            seen.append(list(texts))
            ids = [[1 + (ord(c) % 7) for c in t] for t in texts]
            if kw.get("return_tensors") == "pt":
                return {"input_ids": torch.tensor([(x + [0] * 64)[:64] for x in ids])}
            return {"input_ids": ids}

    class Model:
        def get_text_features(self, input_ids):
            return input_ids.float()[:, :8] + 1.0

    enc = SigLIP2Encoder({})
    enc.model, enc.torch, enc.dev = Model(), torch, "cpu"
    enc.processor = type("P", (), {"tokenizer": Tok()})()
    f = enc.encode_texts(["A photo of a Kelly Clamp.", "a photo of a kelly clamp."])
    assert all(t == t.lower() for batch in seen for t in batch)
    assert np.allclose(f[0], f[1]) and enc.TEXT_PREPROCESS == "lowercase"


def test_dinov3_local_snapshot_records_its_weights(tmp_path):
    pytest.importorskip("torch")
    import hashlib
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    cfg = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, patch_size=16, image_size=32,
                          num_register_tokens=2)
    DINOv3ViTModel(cfg).save_pretrained(tmp_path)
    enc = DINOv3Encoder({"model_path": str(tmp_path), "image_size": 32, "device": "cpu"}).load()
    want = hashlib.sha256((tmp_path / "model.safetensors").read_bytes()).hexdigest()
    assert enc.identity()["weights_sha256"] == want and enc.identity()["num_register_tokens"] == 2
    assert enc.encode_images([Image.new("RGB", (40, 20), (90, 120, 30))]).shape == (1, 64)
