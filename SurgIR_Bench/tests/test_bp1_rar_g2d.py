"""Benchmark phase 1, amendment 2: B16 RAR (Adapted) and B17 G2D (Adapted) - memory, k-NN, duplicate types, the frozen
5-type budget, ranking prompt and parsing; full-vocabulary probabilities, entropy, adaptive K, routing, probability
injection, exact / fuzzy / trie projection (a tiny random Qwen3.5 through the real client code path, and the 94 names
under a real Qwen BPE tokenizer when cached); script guards, cache isolation and the evaluator end to end (offline)."""
from __future__ import annotations

import glob
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surgir_bench.bp1 import clip_features as CF
from surgir_bench.common import load_yaml, read_json, sha256_file
from surgir_bench.methods import g2d as G
from surgir_bench.methods import rar as R
from surgir_bench.models.base import PreparedImage, VLMResult

BENCH = Path(__file__).resolve().parents[1]
REAL_TAX = (BENCH / "benchmark/phase1_taxonomy_v1.json").exists()


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tax_of(n: int = 8) -> dict:
    types = [{"type_id": f"t:{i}", "canonical_name": f"Name {i}"} for i in range(n)]
    return {"types": types, "eval_type": {t["type_id"]: t["type_id"] for t in types}}


# ============================================================================== RAR
def test_memory_keeps_ids_types_names_provenance_and_normalised_embeddings():
    tax = tax_of(3)
    reps = [{"image_id": f"img:{i}", "type_id": f"t:{i % 3}", "source_type": "official_web_image", "modality": "photo", "product_ids": ["p"],
             "sha256": "x", "rank_in_type": 0} for i in range(5)]
    mem = R.build_memory(reps, np.arange(15, dtype=float).reshape(5, 3) + 1, tax)
    assert [e["ref_image_id"] for e in mem["entries"]] == [f"img:{i}" for i in range(5)]
    assert mem["entries"][4]["type_id"] == "t:1" and mem["entries"][4]["canonical_name"] == "Name 1"
    assert set(mem["entries"][0]["provenance"]) == {"source_type", "modality", "product_ids", "sha256", "rank_in_type"}
    assert np.allclose(np.linalg.norm(mem["vectors"], axis=1), 1.0)
    with pytest.raises(ValueError):
        R.build_memory(reps, np.ones((4, 3)), tax)
    with pytest.raises(ValueError, match="outside the frozen taxonomy"):
        R.build_memory([{**reps[0], "type_id": "t:other"}], np.ones((1, 3)), tax)


def test_knn_averages_the_two_views_per_reference():
    V = R.l2n(np.eye(3))
    top, side = np.array([1.0, 0.0, 0.9]), np.array([0.0, 1.0, 0.9])      # each view alone prefers reference 0 or 1
    s = R.reference_scores(top, side, V)
    assert int(R.instance_order(s)[0]) == 2                                 # the mean of the two cosines prefers reference 2
    assert s == pytest.approx((V @ R.l2n(top) + V @ R.l2n(side)) / 2)


def test_duplicate_types_first_occurrence_and_official_instance_list():
    ref_types = ["a", "a", "b", "c", "a", "d", "b", "e", "f"]
    order = np.arange(len(ref_types))
    assert R.distinct_types(order, ref_types, 5) == ["a", "b", "c", "d", "e"]          # the adaptation: 5 distinct types
    assert R.official_instance_topk(order, ref_types, 5) == ["a", "a", "b", "c", "a"]  # official: instance labels, duplicates kept
    assert R.distinct_types(order, ref_types) == ["a", "b", "c", "d", "e", "f"]        # full ranking for R@k / MRR
    assert R.distinct_types(np.arange(3), ["a", "a", "b"], 5) == ["a", "b"]           # fewer types than the budget: no padding


def test_candidate_budget_is_frozen_at_five_distinct_types():
    cfg = load_yaml(BENCH / "configs/benchmark_phase1/rar.yaml")
    assert cfg["retrieval"]["candidates"] == 5 and cfg["upstream"]["commit"] == R.UPSTREAM["commit"]
    assert cfg["memory"]["expected_references"] == 373 and cfg["memory"]["expected_types"] == 94


def test_ranking_prompt_is_the_paper_icl_prompt_with_only_the_documented_task_words_changed():
    tpl = load_yaml(BENCH / "prompts/bp1_rar_rank_icl_v1.yaml")
    back = tpl["template"].replace("a surgical instrument classification expert", "a classification expert").replace(
        "the input images (Image 1: top view; Image 2: side view of the same instrument)", "the input image")
    assert back == tpl["paper_text"]
    p = R.build_prompt(tpl["template"], ["Kelly Scissors", "Eye (Lid) Speculum, other designs"])
    assert "categories:['Kelly Scissors', 'Eye (Lid) Speculum, other designs']." in p     # official str(list) formatting
    assert "['category A', 'category B', 'category C', 'category D', 'category E']" in p and "{" not in p


VOC = {"Kelly Scissors": "t:k", "Mayo Scissors": "t:m", "Eye (Lid) Speculum, other designs": "t:e", "Deaver Retractor": "t:d",
       "Iris Forceps": "t:i", "Allis Tissue Forceps": "t:a"}
CANDS = ["t:k", "t:m", "t:e", "t:d", "t:i"]


def test_parse_follows_the_official_rules():
    ok = R.parse_ranking("['Mayo Scissors', 'Kelly Scissors', 'Eye (Lid) Speculum, other designs', 'Deaver Retractor', 'Iris Forceps']", VOC, CANDS)
    assert ok["status"] == "ok" and ok["type_ids"][0] == "t:m" and ok["complete_permutation"]        # quoted names may hold commas
    assert R.decide(ok, "t:k") == ("t:m", "vlm_rank1")
    dup = R.parse_ranking("['Kelly Scissors', 'Kelly Scissors', 'Mayo Scissors']", VOC, CANDS)
    assert dup["status"] == "ok" and dup["duplicates"] == 1 and not dup["complete_permutation"] and dup["n_items"] == 3
    out = R.parse_ranking("Answer: ['Allis Tissue Forceps', 'Kelly Scissors']", VOC, CANDS)
    assert out["status"] == "ok" and out["outside_candidates"] == 1 and out["type_ids"][0] == "t:a"  # official: any vocabulary name
    assert R.parse_ranking("[Kelly Scissors, Mayo Scissors]", VOC, CANDS)["status"] == "ok"          # unquoted, no inner commas


def test_parser_adaptation_only_changes_quoted_names_with_a_comma():
    import random
    rng = random.Random(0)
    words = ["Kelly", "Scissors", "(Lister)", "Mayo-Stille", "/", "Bone", "Hook", "e.g.", "&", "Iris"]
    for _ in range(500):
        names = [" ".join(rng.choices(words, k=rng.randint(1, 4))) for _ in range(rng.randint(1, 6))]
        body = str(names)[1:-1] if rng.random() < 0.7 else ", ".join(names)
        clean = lambda rx: [x.strip("' ").strip() for x in rx.findall(body)]  # noqa: E731
        assert clean(R.ITEM) == clean(R.OFFICIAL_ITEM)
    body = str(["Kelly Scissors", "Eye (Lid) Speculum, other designs"])[1:-1]
    assert [x.strip("' ").strip() for x in R.OFFICIAL_ITEM.findall(body)] == ["Kelly Scissors", "Eye (Lid) Speculum", "other designs"]
    assert [x.strip("' ").strip() for x in R.ITEM.findall(body)] == ["Kelly Scissors", "Eye (Lid) Speculum, other designs"]


@pytest.mark.parametrize("resp,reason", [(None, "empty response"), ("Kelly Scissors", "no [...] list"), ("[]", "empty list"),
                                         ("['kelly scissors']", "not a vocabulary name"),
                                         ("[Eye (Lid) Speculum, other designs, Kelly Scissors]", "not a vocabulary name"),
                                         ('["Kelly Scissors"]', "not a vocabulary name"),
                                         ("[\n'Kelly Scissors'\n]", "no [...] list")])
def test_invalid_rankings_are_format_errors_and_keep_the_retrieval_order(resp, reason):
    p = R.parse_ranking(resp, VOC, CANDS)
    assert p["status"] == "format_error" and p["reason"].startswith(reason)
    assert R.decide(p, "t:k") == ("t:k", "format_error_fallback_retrieval_top1")


# ============================================================================== G2D
def test_dual_view_probabilities_are_a_full_vocabulary_softmax_of_the_mean_logits():
    T = R.l2n(np.eye(4))
    top, side = R.l2n(np.array([1.0, 0.2, 0, 0])), R.l2n(np.array([0.1, 1.0, 0, 0]))
    logits, p = G.dual_view_probs(top, side, T, 100.0)
    assert logits == pytest.approx(100.0 * (top @ T.T + side @ T.T) / 2)
    assert p.sum() == pytest.approx(1.0) and p == pytest.approx(np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum())
    rk = G.ranked(p, ["a", "b", "c", "d"])
    assert [q for _, q in rk] == sorted(p.tolist(), reverse=True) and rk[0][0] == "b"       # mean cosines 0.54 (a) < 0.60 (b)
    _, p1 = G.dual_view_probs(top, side, T, 1.0)
    assert sum(sorted(p1)[-2:]) < 0.99                                        # a shortlist keeps its full-vocabulary probabilities


def test_entropy_and_adaptive_k_follow_the_official_code(monkeypatch):
    assert G.compute_clip_entropy([0.25] * 4) == pytest.approx(math.log(4))
    assert G.compute_clip_entropy([1.0, 1e-12, 0.0]) == 0.0                   # terms with p <= 1e-10 skipped
    one = [1.0] + [0.0] * 93
    assert G.adaptive_k(one) == 3 and G.adaptive_k([1 / 94] * 94) == 10      # H = 0 -> K_min, H = log 94 > 2 -> K_max

    def probs_with_entropy(h):                                                # two-point distributions over a grid: find H ~ h
        for q in np.linspace(0.5, 1, 200001):
            pr = [q] + [(1 - q) / 20] * 20
            if abs(G.compute_clip_entropy(pr) - h) < 1e-4:
                return pr
        raise AssertionError(h)
    for h, k in ((0.5 - 1e-3, 3), (2.0 + 1e-3, 10), (1.2, 6), (0.9, 5), (1.7, 9)):
        pr = probs_with_entropy(h)
        hh = G.compute_clip_entropy(pr)
        want = 3 if hh <= 0.5 else 10 if hh >= 2 else min(10, max(3, round(3 + (hh - 0.5) / 1.5 * 7)))
        assert G.adaptive_k(pr) == want == k
    for h, k in ((0.5, 3), (2.0, 10), (1.25, 6), (1.4, 7)):                   # boundaries inclusive; round(6.5) = 6 (half to even)
        monkeypatch.setattr(G, "compute_clip_entropy", lambda probs, h=h: h)
        assert G.adaptive_k([1.0]) == k


def test_route_threshold_boundary():
    assert G.route(0.70) == G.ROUTE_A and G.route(0.7000001) == G.ROUTE_A and G.route(0.6999999) == G.ROUTE_B
    assert load_yaml(BENCH / "configs/benchmark_phase1/g2d.yaml")["dispatch"]["theta_high"] == 0.70


def test_verifier_prompt_injects_full_space_probabilities_in_clip_order():
    tpl = load_yaml(BENCH / "prompts/bp1_g2d_verifier_v1.yaml")
    p = G.build_prompt(tpl, [("Kelly Scissors", 0.4567), ("Mayo-Stille Scissors", 0.2), ("Iris / Lens Hook (Tyrell, Wiener, Guthrie, Hirschman ...)", 0.01)])
    assert "  1. Kelly Scissors (45.7%)\n  2. Mayo-Stille Scissors (20.0%)\n  3. Iris / Lens Hook (Tyrell, Wiener, Guthrie, Hirschman ...) (1.0%)" in p
    assert "You MUST choose from ONLY these candidate categories:\nKelly Scissors, Mayo-Stille Scissors, Iris" in p
    assert "(surgical instrument type)" in p and "{" not in p
    code = tpl["code_text"].replace("an image (", "an image pair (").replace("Study the image carefully", "Study the images carefully")
    assert tpl["template"].replace(" Image 1 is the top view and Image 2 is the side view of the same instrument.", "") == code


NAMES = ["Kelly Scissors", "Mayo-Stille Scissors", "Iris / Lens Hook (Tyrell, Wiener, Guthrie, Hirschman ...)"]


@pytest.mark.parametrize("raw,label,stage", [("Kelly Scissors", "Kelly Scissors", "exact"), ("kelly scissors.", "Kelly Scissors", "exact"),
                                             ("2. Mayo-Stille Scissors", "Mayo-Stille Scissors", "exact"), ('"Kelly Scissors"', "Kelly Scissors", "exact"),
                                             ("The answer is Mayo-Stille Scissors (20.0%)", "Mayo-Stille Scissors", "fuzzy"),
                                             ("Mayo Stille Scissors", "Mayo-Stille Scissors", "fuzzy"),
                                             ("<think>\n\n</think>\n\nKelly Scissors", "Kelly Scissors", "fuzzy")])
def test_exact_and_fuzzy_projection(raw, label, stage):
    pr = G.project(raw, NAMES, trie_decode=lambda: (_ for _ in ()).throw(AssertionError("trie must not run")))
    assert pr["label"] == label and pr["stage"] == stage


def test_trie_runs_only_when_exact_and_fuzzy_fail_and_the_label_is_a_candidate():
    calls = []

    def trie():
        calls.append(1)
        return "Iris / Lens Hook (Tyrell, Wiener, Guthrie, Hirschman ...)", {"status": "success"}
    pr = G.project("Metzenbaum", NAMES, trie)
    assert calls and pr["stage"] == "trie" and pr["label"] == NAMES[2] and pr["fuzzy_score"] < 0.85 and pr["trie_mapping"] == "exact"
    assert G.project("", NAMES, lambda: ("Kelly Scissors", {}))["stage"] == "trie"            # empty answer: no containment shortcut
    assert G.fuzzy_match("", NAMES)[2] == "sequence_matcher"
    err = G.project("zzz", NAMES, lambda: (None, {"status": "inference_error"}))
    assert err["stage"] == "trie_error" and err["label"] is None                              # counted wrong, never filled in
    for raw in ("x", "Scissors", "Kelly", "!!", "Mayo Hegar"):
        assert G.project(raw, NAMES, lambda: ("Kelly Scissors", {}))["label"] in NAMES


class WordTok:
    """Whitespace tokenizer over a fixed vocabulary (trie tests without model weights)."""

    def __init__(self, words):
        self.v = {w: i + 10 for i, w in enumerate(words)}
        self.inv = {i: w for w, i in self.v.items()}

    def encode(self, s):
        return [self.v[w] for w in s.split()]

    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids if i in self.inv)


def test_trie_allows_only_label_continuations_and_forces_eos_at_a_complete_label():
    tok = WordTok(["Kelly", "Scissors", "Retractor", "Hemostatic", "Forceps", "Deaver"])
    names = ["Kelly Scissors", "Kelly Retractor", "Kelly Hemostatic Forceps", "Deaver Retractor"]
    trie, ids = G.build_trie(names, tok.encode)
    eos, n = 1, 4
    fn = G.prefix_allowed_tokens(trie, n, eos)
    import torch
    pre = torch.tensor([0, 0, 0, 0])
    assert sorted(fn(0, pre)) == sorted({tok.v["Kelly"], tok.v["Deaver"]})                   # shared first token appears once
    assert sorted(fn(0, torch.cat([pre, torch.tensor([tok.v["Kelly"]])]))) == sorted([tok.v["Scissors"], tok.v["Retractor"], tok.v["Hemostatic"]])
    assert fn(0, torch.cat([pre, torch.tensor(ids["Kelly Scissors"])])) == [eos]
    assert fn(0, torch.cat([pre, torch.tensor([tok.v["Scissors"]])])) == [eos]              # off-trie prefix (cannot happen): EOS
    rep = G.trie_report(names, tok.encode, tok.decode, 50)
    assert rep["ok"] and rep["max_tokens"] == 3
    bad = G.trie_report(["Kelly", "Kelly Scissors"], tok.encode, tok.decode, 50)
    assert not bad["ok"] and bad["token_prefix_conflicts"] == [["Kelly", "Kelly Scissors"]]
    from surgir_bench.models.constrained_qwen import check_constraint
    assert check_constraint(trie, ids["Kelly Hemostatic Forceps"] + [eos], eos)
    assert not check_constraint(trie, [tok.v["Scissors"], eos], eos)


QWEN_TOK = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3*/snapshots/*/tokenizer.json")))


@pytest.mark.skipif(not (QWEN_TOK and REAL_TAX), reason="needs a cached Qwen BPE tokenizer and the local taxonomy")
def test_the_94_names_build_a_valid_trie_under_a_qwen_bpe_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Path(QWEN_TOK[-1]).parent))
    names = [t["canonical_name"] for t in read_json(BENCH / "benchmark/phase1_taxonomy_v1.json")["types"]]
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    dec = lambda x: tok.decode(x, skip_special_tokens=True, clean_up_tokenization_spaces=False)  # noqa: E731
    rep = G.trie_report(names, enc, dec, 50)
    assert rep["ok"], rep                       # spaces, hyphens, slashes, brackets, commas, '&', '.', '...' all round-trip
    assert any(set("/(),&.-") & set(n) for n in names)
    trie, ids = G.build_trie(names, enc)
    for n in names:                             # walking the constraint reproduces every name and then only EOS is allowed
        for i in range(len(ids[n])):
            assert ids[n][i] in trie.get_valid_tokens(ids[n][:i])
        assert trie.is_complete(ids[n]) == n


# ---------------------------------------------------------------------------- tiny random Qwen3.5 (real client path)
@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("installed transformers has no Qwen3.5 support")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    sys.path.insert(0, str(BENCH / "tests"))
    from test_local_qwen_tiny import TEMPLATE
    out = tmp_path_factory.mktemp("tiny_qwen35_g2d")
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<think>", "</think>"]
    words = ["[UNK]", "user", "assistant"] + [f"w{i}" for i in range(60)]
    tk = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": specials})
    ids = {t: tok.convert_tokens_to_ids(t) for t in specials}
    ip = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 32 * 32, "longest_edge": 128 * 128})
    vp = Qwen3VLVideoProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=vp, chat_template=TEMPLATE).save_pretrained(out)
    cfg = Qwen3_5Config(
        text_config=dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=16, linear_value_head_dim=16, eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"]),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=64),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"], tie_word_embeddings=False)
    torch.manual_seed(0)
    m = Qwen3_5ForConditionalGeneration(cfg).eval()
    m.generation_config.eos_token_id = ids["<|im_end|>"]
    m.generation_config.pad_token_id = ids["<|endoftext|>"]
    m.save_pretrained(out)
    return out


def _parts():
    return [PreparedImage(image=Image.new("RGB", (64, 64), (i * 60, 20, 9)), original_size=(64, 64), sent_size=(64, 64)) for i in range(2)] + ["w1 w2 w3"]


def test_trie_decoder_on_a_tiny_qwen35_returns_a_candidate_and_leaves_the_client_unchanged(tiny_qwen):
    from surgir_bench.models.constrained_qwen import TrieConstrainedDecoder, check_constraint
    from surgir_bench.models.local_qwen import LocalQwenClient
    c = LocalQwenClient({"backend": "local", "name": "tiny", "model_path": str(tiny_qwen), "device": "cpu", "device_map": None,
                         "torch_dtype": "float32", "local_files_only": True, "enable_thinking": False}, {"max_new_tokens": 30, "do_sample": False, "seed": 42})
    class WordDecoder(TrieConstrainedDecoder):          # the tiny vocabulary is word-level; the reloaded byte-level BPE cannot encode it
        def encode(self, s):
            return self.tokenizer.convert_tokens_to_ids(s.split())

        def decode(self, ids):
            return " ".join(self.tokenizer.convert_ids_to_tokens(ids, skip_special_tokens=True))
    assert TrieConstrainedDecoder(c).generate(_parts(), ["w5 w6"])[1]["error"].startswith("labels without tokens")  # never silently empty
    d = WordDecoder(c, num_beams=5, max_new_tokens=50)
    names = ["w5 w6", "w5 w7 w8", "w9", "w10 w11 w12 w13"]
    before = c.predict_parts(_parts()).raw_response
    for _ in range(2):
        text, info = d.generate(_parts(), names)
        assert info["status"] == "success" and text in names and info["complete_label"] == text and info["ended_with_eos"]
    assert d.describe()["eos_token"] == "<|im_end|>" and c.thinking["effective"] is False
    trie, _ = G.build_trie(names, d.encode)
    assert check_constraint(trie, d.encode(text) + [d.eos_id()], d.eos_id())
    assert c.predict_parts(_parts()).raw_response == before                 # greedy free generation unchanged by the adapter
    assert c._generation_config().num_beams in (None, 1)                     # the client's own config is not modified


# ============================================================================== script: routing, calls, caches, guards
class FakeClient:
    backend = "local"

    def __init__(self, answer):
        self.answer, self.calls, self.gen_cfg = answer, 0, {"max_new_tokens": 30, "do_sample": False}

    def fingerprint(self):
        return {"backend": "fake"}

    def needs_png_bytes(self):
        return False

    def predict_parts_batch(self, batch):
        self.calls += len(batch)
        return [VLMResult(raw_response=self.answer(p[-1]), latency_ms=5.0, input_tokens=10, output_tokens=3, extra={"finish_reason": "stop"}) for p in batch]


class FakeDecoder:
    def __init__(self, client):
        self.client, self.calls = client, 0

    def describe(self):
        return {"adapter": "fake", "num_beams": 5}

    def generate(self, parts, names):
        self.calls += 1
        return names[-1], {"status": "success", "latency_ms": 7.0, "complete_label": names[-1]}


def g2d_setup(monkeypatch, n=6):
    run = load_script("run_bp1_rar_g2d")
    monkeypatch.setattr(run, "query_images", lambda q, root, cfg, png: _parts()[:2])
    ids = [f"s{i}" for i in range(n)]
    type_ids = [f"t:{i}" for i in range(n)]
    names = {t: f"Name {i}" for i, t in enumerate(type_ids)}
    T = np.eye(n)
    tops = [T[0], T[1], R.l2n(T[2] + T[3]), R.l2n(T[3] + T[4]), R.l2n(T[4] + T[5]), R.l2n(T[5] + T[0])]
    feats = {"q_top": np.array(tops), "q_side": np.array(tops), "text_g2d": T, "logit_scale": np.array(100.0)}
    cfg = load_yaml(BENCH / "configs/benchmark_phase1/g2d.yaml")
    tpl = load_yaml(BENCH / "prompts/bp1_g2d_verifier_v1.yaml")
    return run, ids, type_ids, names, feats, cfg, tpl


def test_g2d_routes_high_confidence_to_clip_without_any_vlm_call_and_projects_route_b(monkeypatch, tmp_path):
    from surgir_bench.methods.candidate_rec import InferenceCache
    run, ids, type_ids, names, feats, cfg, tpl = g2d_setup(monkeypatch)
    answers = iter(["Name 3", "the instrument looks like name 4", "Kelly", "Name 0"])     # exact, fuzzy (containment), trie, exact
    client = FakeClient(lambda prompt: next(answers))
    dec = FakeDecoder(client)
    rows = run.run_g2d(ids, {s: {} for s in ids}, feats, type_ids, names, {v: k for k, v in names.items()}, tpl, cfg, client, dec,
                       InferenceCache(tmp_path / "c"), False, tmp_path, {}, {"run_id": "r"})
    assert [r["route"] for r in rows[:2]] == [G.ROUTE_A, G.ROUTE_A] and all(r["vlm_calls"] == 0 and r["verifier"] is None for r in rows[:2])
    assert rows[0]["pred_type"] == "t:0" and rows[0]["clip"]["prob_sum"] == pytest.approx(1.0)
    b = rows[2:]
    assert all(r["route"] == G.ROUTE_B and 3 <= r["clip"]["K"] <= 10 for r in b)
    assert [r["verifier"]["projection"]["stage"] for r in b[:3]] == ["exact", "fuzzy", "trie"] and dec.calls == 1
    for r in b:                                                                  # the prediction is always one of the candidates
        assert r["pred_type"] in [t for t, _ in r["clip"]["candidates"]]
        assert all(p < 0.75 for _, p in r["clip"]["candidates"]) and sum(p for _, p in r["clip"]["candidates"]) <= 1 + 1e-9
    assert b[2]["vlm_calls"] == 2 and client.calls == 4                         # verifier + trie for the third Route-B record


def test_smoke_forces_the_verifier_and_trie_and_a_second_pass_hits_the_cache(monkeypatch, tmp_path):
    from surgir_bench.methods.candidate_rec import InferenceCache
    run, ids, type_ids, names, feats, cfg, tpl = g2d_setup(monkeypatch)
    client = FakeClient(lambda prompt: prompt.split("1. ")[1].split(" (")[0])     # answers its first candidate (exact)
    dec = FakeDecoder(client)
    cache = InferenceCache(tmp_path / "c")
    args = (ids, {s: {} for s in ids}, feats, type_ids, names, {v: k for k, v in names.items()}, tpl, cfg, client, dec, cache, False, tmp_path, {}, {"run_id": "r"})
    rows = run.run_g2d(*args, smoke=True)
    assert all(r["smoke_diagnostics"]["forced_trie_in_candidates"] for r in rows) and dec.calls == len(ids)
    assert rows[0]["vlm_calls"] == 0 and rows[0]["pred_type"] == "t:0"            # the forced verifier never changes Route A
    n_calls, n_dec = client.calls, dec.calls
    again = run.run_g2d(*args, smoke=True)
    assert client.calls == n_calls and dec.calls == n_dec and all(r["vlm_calls"] == 0 for r in again)
    assert [r["pred_type"] for r in again] == [r["pred_type"] for r in rows]


def test_rar_run_ranks_five_distinct_candidates_and_reuses_duplicate_inputs(monkeypatch, tmp_path):
    from surgir_bench.methods.candidate_rec import InferenceCache
    run = load_script("run_bp1_rar_g2d")
    monkeypatch.setattr(run, "query_images", lambda q, root, cfg, png: _parts()[:2])
    tax = tax_of(8)
    reps = [{"image_id": f"img:{i}", "type_id": f"t:{i // 2}"} for i in range(16)]            # two references per type
    V = R.l2n(np.random.default_rng(0).normal(size=(16, 12)))
    mem = R.build_memory(reps, V, tax)
    q = R.l2n(V[[0, 0, 6]] + 0.01)
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    tpl = load_yaml(BENCH / "prompts/bp1_rar_rank_icl_v1.yaml")
    import ast

    def answer(prompt):
        c = ast.literal_eval(prompt.split("categories:")[1].split("]")[0] + "]")
        return str(c[::-1])                                                    # reverses the retrieval order
    client = FakeClient(answer)
    rows = run.run_rar(["a", "b", "c"], {s: {} for s in "abc"}, {"q_top": q, "q_side": q}, mem, names, {v: k for k, v in names.items()}, tpl,
                       client, InferenceCache(tmp_path / "c"), False, tmp_path, {}, {"run_id": "r"})
    for r in rows:
        assert len(set(r["retrieval"]["candidates"])) == 5 and r["retrieval"]["top1"] == r["retrieval"]["candidates"][0]
        assert r["parse"]["complete_permutation"] and r["pred_type"] == r["retrieval"]["candidates"][-1]
        assert len(r["retrieval"]["type_ranking"]) == 8 and len(r["retrieval"]["official_instance_top5"]) == 5
    assert rows[0]["retrieval"]["top1"] == "t:0" and rows[2]["retrieval"]["top1"] == "t:3"
    assert client.calls == 2 and rows[1]["vlm"]["cache"]["hit"] and rows[1]["vlm_calls"] == 0  # the duplicate pair is sent once


def test_smoke_ids_are_the_first_three_unique_pairs():
    run = load_script("run_bp1_rar_g2d")
    q = lambda a, b: {"images": [{"view": "topCam", "sha256": a}, {"view": "sideView", "sha256": b}]}  # noqa: E731
    qs = {"s1": q("x", "y"), "s2": q("x", "y"), "s3": q("x", "z"), "s4": q("w", "y"), "s5": q("v", "v")}
    assert run.smoke_ids(["s1", "s2", "s3", "s4", "s5"], qs) == ["s1", "s3", "s4"]


def test_query_images_are_the_two_views_in_order(built):
    run = load_script("run_bp1_rar_g2d")
    from surgir_bench.common import read_jsonl
    q = read_jsonl(built.benchmark / "questions.jsonl")[0]
    ims = run.query_images(q, built.root, {"max_side": None, "max_pixels": None}, False)
    by = {im["view"]: im["path"] for im in q["images"]}
    with Image.open(built.root / by["topCam"]) as a, Image.open(built.root / by["sideView"]) as b:
        assert ims[0].image.tobytes() == a.convert("RGB").tobytes() and ims[1].image.tobytes() == b.convert("RGB").tobytes()


def test_inference_side_never_reads_ground_truth_and_uses_an_isolated_cache():
    for f in ("scripts/run_bp1_rar_g2d.py", "src/surgir_bench/methods/rar.py", "src/surgir_bench/methods/g2d.py",
              "src/surgir_bench/models/constrained_qwen.py", "src/surgir_bench/bp1/clip_features.py"):
        src = (BENCH / f).read_text()
        assert "ground_truth" not in src and "gtl" not in src, f
    am = load_yaml(BENCH / "configs/benchmark_phase1/amendment_2_rar_g2d.yaml")
    new = am["rar_g2d"]["inference_cache"]
    used = set()
    for p in list((BENCH / "configs").glob("*.yaml")) + list((BENCH / "results").glob("*/*/*/*/experiment_config.json")):
        txt = p.read_text(errors="ignore")
        used |= {w.strip("\"',") for w in txt.split() if "_vlm_input_cache" in w}
    assert new not in used and new.startswith("results/_vlm_input_cache_bp1_rar_g2d")
    assert am["rar_g2d"]["clip_cache"] != am["rar_g2d"]["inference_cache"]


def test_clip_feature_cache_is_shared_and_keyed_by_ids_and_encoder(tmp_path):
    ident = {"model_id": "m", "snapshot_commit": "c", "weights_sha256": "w", "dtype": "float32"}
    k1 = CF.cache_key(ident, ["a", "b"], "q", ["r1"], ["n"])
    assert k1 == CF.cache_key(ident, ["a", "b"], "q", ["r1"], ["n"]) != CF.cache_key(ident, ["a"], "q", ["r1"], ["n"])
    assert k1 != CF.cache_key({**ident, "weights_sha256": "w2"}, ["a", "b"], "q", ["r1"], ["n"])
    built = []

    def build():
        built.append(1)
        return {"q_top": np.ones((2, 3)), "logit_scale": np.array(100.0)}, {"identity": ident}
    a1, m1 = CF.get(tmp_path, k1, build)
    a2, m2 = CF.get(tmp_path, k1, build)
    assert len(built) == 1 and not m1["cache_hit"] and m2["cache_hit"] and np.array_equal(a1["q_top"], a2["q_top"])  # B16 and B17 read the same bytes


def test_upstream_pins_and_method_configs_agree():
    g = load_yaml(BENCH / "configs/benchmark_phase1/g2d.yaml")
    assert g["upstream"]["commit"] == G.UPSTREAM["commit"] and g["discriminator"]["template"] == G.TEMPLATE
    assert (g["adaptive_k"]["k_min"], g["adaptive_k"]["k_max"], g["adaptive_k"]["entropy_low"], g["adaptive_k"]["entropy_high"]) == (3, 10, 0.5, 2.0)
    assert g["projection"]["trie"]["num_beams"] == 5 and g["projection"]["fuzzy"]["threshold"] == G.FUZZY_THRESHOLD == 0.85
    assert g["verifier"]["generation"] == {"do_sample": False, "max_new_tokens": 30, "batch_size": 1}


# ============================================================================== evaluation side
def test_amendment_2_leaves_earlier_files_untouched_and_adds_b16_b17():
    ev = load_script("eval_benchmark_phase1")
    proto, sha, applied = ev.load_protocol(BENCH / "configs/benchmark_phase1/protocol.yaml", ev.AMENDMENTS[:2])   # amendments 1-2
    assert sha == "0e20bdfae8cc24d34838023edc647c2a90a96bdc0e325181f637374f3b235f48"
    assert [a["version"] for a in applied] == ["bp1_amendment_1_retrieval", "bp1_amendment_2_rar_g2d"]
    assert list(proto["methods"])[-2:] == ["B16", "B17"] and len(proto["methods"]) == 17
    assert proto["evaluation"]["primary_amendment_2"] == [["B11", "B16"], ["B11", "B17"]]
    assert proto["evaluation"]["ablation"] == [["B11", "B15"]] and len(proto["evaluation"]["primary"]) == 5
    assert proto["methods"]["B16"]["external_kb"] is True and proto["methods"]["B17"]["external_kb"] is False


def fake_runs(root: Path, mids, psha: str, tsha: str, ids: list[str], types: list[str], seed: int = 0) -> None:
    """Completed retrieval_vlm runs with random but well-formed rows (RAR rows for B16*, G2D rows for B17*)."""
    import random

    from surgir_bench.common import write_json, write_jsonl
    run = load_script("run_bp1_rar_g2d")
    rng = random.Random(seed)
    for mid in mids:
        d = root / f"BP1{mid}" / "test" / "r"
        d.mkdir(parents=True)
        write_json(d / "metadata.json", {"status": "completed", "method": mid, "protocol": {"is_protocol_run": True, "sha256": psha}, "taxonomy_sha256": tsha,
                                         "frozen_files": run.frozen_files(mid), "clip": {"timing": {"query_encode_ms_per_pair": 3.0}}, "timing": {}})
        rows = []
        for s in ids:
            rk = rng.sample(types, len(types))
            if mid.startswith("B16"):
                ok = rng.random() < 0.8
                pr = {"status": "ok", "type_ids": [rk[1]], "complete_permutation": True, "n_items": 5, "duplicates": 0, "outside_candidates": 0} if ok else \
                    {"status": "format_error", "reason": "no [...] list"}
                rows.append({"sample_id": s, "pred_type": rk[1] if ok else rk[0], "pred_source": "vlm_rank1" if ok else "x", "parse": pr, "vlm_calls": 1,
                             "vlm": {"vlm_call": True, "latency_ms": 9.0, "cache": {"hit": False}},
                             "retrieval": {"top1": rk[0], "candidates": rk[:5], "type_ranking": rk, "official_instance_top5": rk[:5], "retrieval_ms": 0.1}})
            else:
                a = rng.random() < 0.3
                k = rng.randint(3, 10)
                c = {"top1": rk[0], "top1_prob": 0.8 if a else 0.3, "entropy": 1.0, "K": k, "K_official_code_top10": k, "candidates": [[t, 0.1] for t in rk[:k]],
                     "ranking": rk, "clip_ms": 0.1}
                v = None if a else {"projection": {"stage": rng.choice(["exact", "fuzzy", "trie"]), "raw_in_candidates": True}, "vlm": {"status": "success", "vlm_call": True, "latency_ms": 4.0}}
                rows.append({"sample_id": s, "route": "A_clip" if a else "B_verifier", "clip": c, "verifier": v, "pred_type": rk[0] if a else rng.choice(rk[:k]),
                             "vlm_calls": 0 if a else 1})
        write_jsonl(d / "predictions.jsonl", rows)


def dev_protocol(tmp_path: Path) -> tuple[Path, str, str, list[str], list[str]]:
    """The frozen protocol with dev_v2 standing in for test (B07 and the P3A SurgIR run only)."""
    import yaml
    p = load_yaml(BENCH / "configs/benchmark_phase1/protocol.yaml")
    dev = p["data"]["dev"]
    p["data"]["test"] = {"sample_list": dev["sample_list"], "sha256": dev["sha256"], "expected_records": 124}
    p["methods"] = {"B07": p["methods"]["B07"], "B11": {"name": "SurgIR", "kind": "generative", "training": "none", "external_kb": True,
                                                         "runs": {"main": "results/P3A/local/Qwen3.5-9B/*"}}}
    p["evaluation"]["primary"] = [["B11", "B07"]]
    proto = tmp_path / "protocol.yaml"
    proto.write_text(yaml.safe_dump(p))
    ids = read_json(BENCH / dev["sample_list"])["sample_ids"]
    types = [t["type_id"] for t in read_json(BENCH / p["taxonomy"]["path"])["types"]]
    return proto, sha256_file(proto), p["taxonomy"]["sha256"], ids, types


LOCAL_RUNS = REAL_TAX and (BENCH / "results/E1/local/Qwen3.5-9B/20261127-085629_627c80eb").exists()


@pytest.mark.skipif(not LOCAL_RUNS, reason="needs local runs")
def test_evaluation_end_to_end_with_b16_b17_on_dev_records(tmp_path, monkeypatch):
    from surgir_bench.common import write_json
    ev = load_script("eval_benchmark_phase1")
    proto, psha, tsha, ids, types = dev_protocol(tmp_path)
    root = tmp_path / "bp1"
    fake_runs(root, ("B16", "B17"), psha, tsha, ids, types)
    out = tmp_path / "reports" / "benchmark_phase1_results"
    monkeypatch.setattr(sys, "argv", ["x", "--protocol", str(proto), "--bp1-root", str(root), "--out", str(out), "--amendments",
                                      "configs/benchmark_phase1/amendment_2_rar_g2d.yaml"])
    assert ev.main() == 0
    r = read_json(out.with_suffix(".json"))
    assert set(r["primary_amendment_2"]) == {"B11 - B16", "B11 - B17"} and all("p_holm" in c for c in r["primary_amendment_2"].values())
    d16, d17 = r["rar_g2d"]["B16"], r["rar_g2d"]["B17"]
    assert d16["knn"]["all"]["eval_type"]["R@1"] == pytest.approx(d16["direct_top1_L2"], abs=1e-6)
    assert d16["parse"]["ok"] + d16["parse"]["format_error"] == 124 and d16["vlm_calls"] == 124
    assert d17["routes"]["A_clip"] + d17["routes"]["B_verifier"] == 124 and sum(d17["projection"][k] for k in ("exact", "fuzzy", "trie")) == d17["routes"]["B_verifier"]
    assert "B11" in r["rar_g2d"] and r["methods"]["B16"]["arms"]["main"]["all"]["L2"]["n"] == 124
    text = out.with_suffix(".md").read_text()
    assert "## Amendment 2: RAR (B16) and G2D (B17)" in text and "| RAR (Adapted) |" in text and "### G2D (B17) details" in text
    # a run made with another prompt is refused
    meta = read_json(root / "BP1B16/test/r/metadata.json")
    meta["frozen_files"]["prompt"]["sha256"] = "0" * 64
    write_json(root / "BP1B16/test/r/metadata.json", meta)
    with pytest.raises(SystemExit, match="committed prompt"):
        ev.main()


# ============================================================================== script main(): stub CLIP + tiny random Qwen3.5
LOCAL_DATA = REAL_TAX and (BENCH / "FGVC12_CVPR2025_Datasets").is_dir() and (BENCH / "knowledge/fineg_kb_v1/representatives.jsonl").exists()


@pytest.mark.skipif(not LOCAL_DATA, reason="needs the local dataset, taxonomy and FineG KB")
@pytest.mark.parametrize("method", ["B16", "B17", "B16S", "B17S"])
def test_main_smoke_end_to_end_with_stub_clip_and_tiny_qwen(method, tiny_qwen, tmp_path, monkeypatch):
    """The whole script path (frozen files, smoke ids, image and reference checks, feature cache, client, decoder, checks,
    metadata) with a stub CLIP and random model outputs: an engineering check only, the outputs are meaningless."""
    import torch
    import yaml

    from surgir_bench.common import read_jsonl
    run = load_script("run_bp1_rar_g2d")
    real = run.resolve_path
    monkeypatch.setattr(run, "resolve_path", lambda p, *a, **k: (tmp_path / str(p)) if str(p).startswith("results") else real(p, *a, **k))

    class StubCLIP:
        scale, bias = 100.0, None

        def __init__(self, cfg):
            self.cfg, self.model, self.dev = cfg, None, "cpu"

        def load(self):
            self.model = torch.nn.Module()
            self.model.logit_scale = torch.nn.Parameter(torch.tensor(math.log(self.scale)))
            if self.bias is not None:
                self.model.logit_bias = torch.nn.Parameter(torch.tensor(self.bias))
            return self

        def encode_images(self, ims):
            return R.l2n(np.random.default_rng(len(ims)).normal(size=(len(ims), 16)))

        def encode_texts(self, texts):
            return R.l2n(np.random.default_rng(7).normal(size=(len(texts), 16)))

        def identity(self):
            return {"encoder": "stub"}
    class StubSigLIP2(StubCLIP):
        scale, bias = 112.846, -16.772
    made = []

    def make_encoder(kind, cfg):
        made.append((kind, cfg))
        return StubSigLIP2(cfg)
    monkeypatch.setattr(run.Z, "CLIPEncoder", StubCLIP)
    monkeypatch.setattr(run.Z, "make_encoder", make_encoder)
    cfg = yaml.safe_load((BENCH / "configs/e4new_qwen35_9b_local.example.yaml").read_text())
    cfg["dataset"]["root"] = "FGVC12_CVPR2025_Datasets"
    cfg["model"].update(model_path=str(tiny_qwen), device="cpu", device_map=None, torch_dtype="float32")
    cfg["generation"]["max_new_tokens"] = 8
    rc = tmp_path / "run.yaml"
    rc.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["x", "--method", method, "--split", "smoke", "--run-config", str(rc)])
    assert run.main() == 0
    d = next((tmp_path / "results/BP1" / f"BP1{method}" / "smoke").iterdir())
    meta, rows = read_json(d / "metadata.json"), read_jsonl(d / "predictions.jsonl")
    variant = method.endswith("S")
    assert meta["status"] == "completed" and len(rows) == 3 and meta["image_check"]["ok"]
    assert meta["clip"]["logit_scale"] == pytest.approx(112.846 if variant else 100.0, rel=1e-5)
    assert meta["frozen_files"]["prompt"]["sha256"] == sha256_file(BENCH / run.PROMPTS[run.BASE[method]]) and meta["protocol"]["is_protocol_run"]
    if variant:                                  # amendment 3: SigLIP2 at R14's pinned revision, its own caches, B06 as reference
        assert made and made[0][0] == "siglip2" and made[0][1]["model_revision"] == "f775b65a79762255128c981547af89addcfe0f88"
        assert made[0][1]["text_max_length"] == 64 and made[0][1]["local_files_only"] is True
        assert meta["clip"]["kind"] == "siglip2" and meta["clip"]["logit_bias"] == pytest.approx(-16.772, rel=1e-5)
        assert meta["base_method"] == run.BASE[method] and meta["frozen_files"]["base_config"]["path"].endswith(("rar.yaml", "g2d.yaml"))
        assert meta["clip"]["b05_agreement"]["status"] == "no BP1B06 run on this machine"
    else:
        assert not made and meta["clip"]["kind"] == "clip" and meta["clip"]["logit_bias"] is None and "base_config" not in meta["frozen_files"]
    assert [r["sample_id"] for r in rows] == ["ufg_major_18fd770d_06", "ufg_major_18fd770d_09", "ufg_major_2648cfab_03"]
    c = meta["smoke_checks"]
    if run.BASE[method] == "B16":
        assert c["memory_373_refs_94_types"] and c["five_distinct_candidates"] and c["predictions_in_vocabulary"] and c["second_pass_all_cache_hits"]
        assert all(r["pred_source"] in ("vlm_rank1", "format_error_fallback_retrieval_top1") for r in rows)
    else:
        assert c["probabilities_sum_to_1"] and c["K_in_range"] and c["route_A_no_vlm_call"]
        assert not c["trie_vocabulary_ok"]          # the tiny tokenizer cannot encode the names: reported, never hidden
    feat, vlm = (("_siglip2_features", "_vlm_input_cache_bp1_siglip2_ablation") if variant else ("_clip_vitb16_features", "_vlm_input_cache_bp1_rar_g2d"))
    assert (tmp_path / "results/BP1" / feat).is_dir() and (tmp_path / "results" / vlm).is_dir()
    assert not (tmp_path / "results/BP1" / ("_clip_vitb16_features" if variant else "_siglip2_features")).exists()


# ============================================================================== amendment 3: SigLIP2 in place of CLIP (exploratory)
# sha256 prefixes recorded by the committed B16 / B17 test runs (protocol section 15): they must never change
FROZEN_AMENDMENT_2 = {"configs/benchmark_phase1/amendment_2_rar_g2d.yaml": "1a89c5ef172a", "configs/benchmark_phase1/rar.yaml": "33b96ea0bb54",
                      "configs/benchmark_phase1/g2d.yaml": "597f20225fc2", "prompts/bp1_rar_rank_icl_v1.yaml": "575ead687c63",
                      "prompts/bp1_g2d_verifier_v1.yaml": "bd3be5e24115", "configs/benchmark_phase1/protocol.yaml": "0e20bdfae8cc"}


def test_amendment_3_adds_b16s_b17s_and_leaves_every_earlier_file_untouched():
    for f, prefix in FROZEN_AMENDMENT_2.items():
        assert sha256_file(BENCH / f).startswith(prefix), f
    ev = load_script("eval_benchmark_phase1")
    proto, _, applied = ev.load_protocol(BENCH / "configs/benchmark_phase1/protocol.yaml", ev.AMENDMENTS)
    assert [a["version"] for a in applied][-1] == "bp1_amendment_3_siglip2_encoder" and len(proto["methods"]) == 19
    assert list(proto["methods"])[-2:] == ["B16S", "B17S"]
    assert proto["evaluation"]["primary_amendment_2"] == [["B11", "B16"], ["B11", "B17"]]       # amendment 2 family unchanged
    assert proto["evaluation"]["exploratory_amendment_3"] == [["B11", "B16S"], ["B11", "B17S"], ["B16S", "B16"], ["B17S", "B17"]]
    enc = proto["encoder_ablation"]["encoder"]
    r14 = load_yaml(BENCH / "configs/retrieval_stage3.yaml")["encoders"]["siglip2"]
    assert (enc["hf_model_id"], enc["revision"], enc["text_max_length"]) == (r14["model_id"], r14["model_revision"], r14["text_max_length"])
    b06 = load_yaml(BENCH / "configs/benchmark_phase1/protocol.yaml")["methods"]["B06"]["weights"]
    assert enc["revision"] == b06["revision"] and enc["agreement_baseline"] == "BP1B06"
    run = load_script("run_bp1_rar_g2d")
    assert set(run.frozen_files("B16")) == {"protocol", "amendment", "method_config", "prompt"}          # B16 / B17 records unchanged
    f16s, f17s = run.frozen_files("B16S"), run.frozen_files("B17S")
    assert f16s["base_config"]["path"] == "configs/benchmark_phase1/rar.yaml" and f17s["base_config"]["path"] == "configs/benchmark_phase1/g2d.yaml"
    assert f16s["prompt"] == run.frozen_files("B16")["prompt"] and f17s["prompt"] == run.frozen_files("B17")["prompt"]
    caches = {proto["encoder_ablation"]["inference_cache"], proto["rar_g2d"]["inference_cache"]}
    assert len(caches) == 2 and proto["encoder_ablation"]["feature_cache"] != proto["rar_g2d"]["clip_cache"]


def test_siglip2_bias_cancels_in_the_g2d_softmax():
    rng = np.random.default_rng(0)
    T = R.l2n(rng.normal(size=(94, 8)))
    top, side = R.l2n(rng.normal(size=8)), R.l2n(rng.normal(size=8))
    logits, p = G.dual_view_probs(top, side, T, 112.846)
    assert G.softmax(logits - 16.772) == pytest.approx(p) and p.sum() == pytest.approx(1.0)
    assert G.adaptive_k(G.softmax(logits - 16.772)) == G.adaptive_k(p)


@pytest.mark.skipif(not LOCAL_RUNS, reason="needs local runs")
def test_evaluation_end_to_end_with_the_siglip2_ablation_on_dev_records(tmp_path, monkeypatch):
    from surgir_bench.common import write_json
    ev = load_script("eval_benchmark_phase1")
    proto, psha, tsha, ids, types = dev_protocol(tmp_path)
    root = tmp_path / "bp1"
    fake_runs(root, ("B16", "B17", "B16S", "B17S"), psha, tsha, ids, types)
    out = tmp_path / "reports" / "benchmark_phase1_results"
    monkeypatch.setattr(sys, "argv", ["x", "--protocol", str(proto), "--bp1-root", str(root), "--out", str(out), "--amendments",
                                      "configs/benchmark_phase1/amendment_2_rar_g2d.yaml", "configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml"])
    assert ev.main() == 0
    r = read_json(out.with_suffix(".json"))
    assert set(r["primary_amendment_2"]) == {"B11 - B16", "B11 - B17"}
    ex = r["exploratory_amendment_3"]
    assert set(ex) == {"B11 - B16S", "B11 - B17S", "B16S - B16", "B17S - B17"} and all("p_holm" in c for c in ex.values())
    b16, b16s = r["methods"]["B16"]["arms"]["main"]["all"]["L2"]["accuracy"], r["methods"]["B16S"]["arms"]["main"]["all"]["L2"]["accuracy"]
    assert ex["B16S - B16"]["diff"] == pytest.approx(b16s - b16, abs=1e-5)                    # first - second (accuracies rounded to 1e-6)
    assert {"B16", "B17", "B16S", "B17S", "B11"} <= set(r["rar_g2d"])
    text = out.with_suffix(".md").read_text()
    assert "## Amendment 3 (exploratory, post hoc): SigLIP2 instead of CLIP in RAR and G2D" in text
    assert "### RAR with SigLIP2 (B16S) details" in text and "### G2D with SigLIP2 (B17S) details" in text and "SigLIP2-kNN all" in text
    meta = read_json(root / "BP1B16S/test/r/metadata.json")                                    # a variant built on another base config is refused
    meta["frozen_files"]["base_config"]["sha256"] = "0" * 64
    write_json(root / "BP1B16S/test/r/metadata.json", meta)
    with pytest.raises(SystemExit, match="committed base_config"):
        ev.main()
    meta["frozen_files"]["base_config"] = run_files = load_script("run_bp1_rar_g2d").frozen_files("B16S")["base_config"]
    meta["frozen_files"]["amendment"] = load_script("run_bp1_rar_g2d").frozen_files("B16")["amendment"]   # claims amendment 2
    write_json(root / "BP1B16S/test/r/metadata.json", meta)
    with pytest.raises(SystemExit, match="committed amendment"):
        ev.main()
    assert run_files["path"] == "configs/benchmark_phase1/rar.yaml"
