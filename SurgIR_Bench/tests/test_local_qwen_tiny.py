"""LocalQwenClient against a tiny RANDOMLY INITIALISED Qwen3.5 multimodal model built from a config
(no download, CPU, ~1 s). Validates the real code path: AutoModelForImageTextToText -> Qwen3_5ForConditionalGeneration,
two images per message, chat-template thinking switch, greedy determinism, batching, recorded input
resolution, and a full runner pass with backend=local. Outputs are random tokens - not a model result."""
from __future__ import annotations

import json

import pytest
from conftest import make_args, mock_cfg

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("installed transformers has no Qwen3.5 support", allow_module_level=True)

TEMPLATE = ("{%- for message in messages %}<|im_start|>{{ message.role }}\n{%- if message.content is string %}{{ message.content }}"
            "{%- else %}{%- for c in message.content %}{%- if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
            "{%- elif c.type == 'text' %}{{ c.text }}{%- endif %}{%- endfor %}{%- endif %}<|im_end|>\n{%- endfor %}"
            "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined and enable_thinking is false %}"
            "<think>\n\n</think>\n\n{%- else %}<think>\n{%- endif %}{%- endif %}")


@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    out = tmp_path_factory.mktemp("tiny_qwen35")
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                "<|video_pad|>", "<think>", "</think>"]
    words = ["[UNK]", "user", "assistant", "{", "}", '"', ":", ",", "L1", "L2", "L3"] + [f"w{i}" for i in range(60)]
    tk = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": specials})
    ids = {t: tok.convert_tokens_to_ids(t) for t in specials}
    ip = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 32 * 32, "longest_edge": 128 * 128})
    vp = Qwen3VLVideoProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=vp, chat_template=TEMPLATE).save_pretrained(out)
    cfg = Qwen3_5Config(
        text_config=dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, layer_types=["linear_attention", "full_attention"],
                         linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                         eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"]),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                           spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"], vision_end_token_id=ids["<|vision_end|>"], tie_word_embeddings=False)
    torch.manual_seed(0)
    m = Qwen3_5ForConditionalGeneration(cfg).eval()
    m.generation_config.eos_token_id = ids["<|im_end|>"]
    m.generation_config.pad_token_id = ids["<|endoftext|>"]
    m.save_pretrained(out)
    return out


def _client(path, **kw):
    from surgir_bench.models.local_qwen import LocalQwenClient
    mc = {"backend": "local", "name": "tiny-random-qwen3.5", "model_path": str(path), "device": "cpu", "device_map": None,
          "torch_dtype": "float32", "local_files_only": True, "enable_thinking": False, **kw}
    return LocalQwenClient(mc, {"max_new_tokens": 6, "do_sample": False, "seed": 42})


def test_tiny_qwen_client_two_images_greedy_thinking_off(tiny_qwen, built):
    from surgir_bench.common import read_jsonl
    from surgir_bench.models.base import prepare_image
    c = _client(tiny_qwen)
    c.load()
    d = c.describe()
    assert d["runtime"]["model_class"] == "Qwen3_5ForConditionalGeneration"
    assert d["thinking"] == {**d["thinking"], "requested": False, "template_supports_enable_thinking": True, "effective": False}
    json.dumps(d)                                                     # metadata must be JSON-serialisable
    q = read_jsonl(built.benchmark / "questions.jsonl")[0]
    ims = [prepare_image(built.root / im["path"]) for im in q["images"]]
    r1, r2 = c.predict(ims, "Identify."), c.predict(ims, "Identify.")
    assert r1.status == "success" and r1.raw_response == r2.raw_response            # deterministic greedy decoding
    assert len(r1.model_input_resolution) == 2 and r1.input_tokens > 0 and r1.output_tokens >= 1
    assert r1.extra["finish_reason"] == ("length" if r1.output_tokens >= 6 else "stop")        # max_new_tokens=6
    batch = c.predict_batch([(ims, "Identify."), (ims, "Identify the instrument now.")])
    assert [b.status for b in batch] == ["success", "success"]


def test_tiny_qwen_thinking_on_is_recorded(tiny_qwen):
    c = _client(tiny_qwen, enable_thinking=True)
    c.load()
    assert c.thinking["effective"] is True


def test_runner_with_local_backend(tiny_qwen, built, tmp_path):
    from surgir_bench.common import read_json, read_jsonl
    from surgir_bench.runner import Runner
    cfg = mock_cfg(built, tmp_path / "res")
    cfg["model"] = {"backend": "local", "name": "tiny-random-qwen3.5", "model_path": str(tiny_qwen), "device": "cpu",
                    "device_map": None, "torch_dtype": "float32", "local_files_only": True, "enable_thinking": False}
    cfg["generation"] = {"max_new_tokens": 6, "do_sample": False, "batch_size": 2, "seed": 42}
    r = Runner(cfg, make_args(limit=3))
    r.prepare()
    d = r.run()
    recs = read_jsonl(d / "predictions.jsonl")
    assert len(recs) == 3 and all(x["status"] in ("success", "parse_error") for x in recs)
    meta = read_json(d / "experiment_metadata.json")
    assert meta["model"]["runtime"]["model_class"] == "Qwen3_5ForConditionalGeneration" and meta["status"] == "completed"
    assert "/E1/local/tiny-random-qwen3.5/" in d.as_posix()


def test_tiny_qwen_interleaved_parts_fineg_layout(tiny_qwen, built):
    """E3 FineG-RAG layout: text, query top, text, query side, text, reference image, text."""
    from surgir_bench.common import read_jsonl
    from surgir_bench.models.base import prepare_image
    c = _client(tiny_qwen)
    c.load()
    q = read_jsonl(built.benchmark / "questions.jsonl")
    ims = [prepare_image(built.root / im["path"]) for im in q[0]["images"]]
    ref = prepare_image(built.root / q[1]["images"][0]["path"], max_side=24)
    parts = ["Query Image 1: Top view.", ims[0], "Query Image 2: Side view.", ims[1], "Group 1:", ref, "Description 1: x. Return JSON."]
    r = c.predict_parts(parts)
    assert r.status == "success" and len(r.model_input_resolution) == 3
    assert c.predict_parts(parts).raw_response == r.raw_response


def test_missing_torchvision_gives_actionable_error(monkeypatch, tmp_path):
    import importlib.util
    from surgir_bench.models import local_qwen
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torchvision" else real(name, *a))
    with pytest.raises(local_qwen.LocalModelError, match="torchvision is not installed.*pip install"):
        local_qwen.require_torchvision()
    assert "torchvision" in local_qwen.torchvision_install_hint()


def test_fingerprint_records_library_versions(tiny_qwen, monkeypatch):
    from surgir_bench.models import local_qwen
    fp = _client(tiny_qwen).fingerprint()
    assert fp["runtime_versions"]["transformers"] and fp["runtime_versions"]["torch"]
    monkeypatch.setattr(local_qwen, "runtime_versions", lambda: {"transformers": "5.2.0", "torch": "2.10.0", "accelerate": None})
    assert "older than the tested" in local_qwen.version_warning()
    assert _client(tiny_qwen).fingerprint()["runtime_versions"]["transformers"] == "5.2.0"
