"""B17 G2D (Adapted): Generative-to-Discriminative collaborative inference (ACM MM 2026; arXiv 2608.26744v1), the strict
label-free G2D(1theta) protocol, adapted to dual-view surgical-instrument recognition.

Upstream: https://github.com/Harzva/G2D @ 74a6e9a4c6ffa2417723e02be5b942e61a4397bf (MIT). Functions ported from
qwen3vl/v5_adaptive_eval_qwen35.py (compute_clip_entropy, adaptive_k, build_v5_prompt candidate-only fusion branch,
extract_reasoning_and_answer, exact_match, fuzzy_match, TokenTrie, build_trie, trie_fallback's prefix rule) and from
qwen3vl/dclip_topk_gen.py (vanilla text features, 100 * cosine logits, softmax) are marked "official". Every adaptation
and its reason is in docs/benchmark_rar_g2d_method_audit.md.

The four mechanisms, per sample:
1. Discriminative candidate extraction: CLIP ViT-B/16, one template "a photo of a {classname}." over the 94 canonical
   type names (names only). Dual-view adaptation: the two views' raw logits (logit_scale * cosine) are averaged with equal
   weights, then softmax over the full 94-type vocabulary (never inside the shortlist).
2. Confidence-aware dispatch: max probability >= theta_high (0.70) -> Route A, the CLIP top-1; otherwise Route B.
3. Entropy-adaptive K: H(p) = -sum p log p over the FULL distribution (paper Eq. 3; the official code applies the same
   function to its cached top-10 probabilities - that value and its K are recorded as a diagnostic), K by the official
   adaptive_k (K_min 3, K_max 10, tau 0.5 / 2.0, Python round, clamped).
4. Probability-aware verification (Route B only): the candidate-only verifier prompt (prompts/bp1_g2d_verifier_v1.yaml)
   with the top-K names and their full-space CLIP probabilities, direct label, thinking off; the raw answer is projected
   on the candidate set by exact match -> fuzzy match (SequenceMatcher >= 0.85) -> trie-constrained re-generation
   (beam 5, models/constrained_qwen.py). The final label is always one of the candidates.
Inference side only: no ground truth is read here.
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

import numpy as np

UPSTREAM = {"repo": "https://github.com/Harzva/G2D", "commit": "74a6e9a4c6ffa2417723e02be5b942e61a4397bf", "license": "MIT",
            "paper": "arXiv:2608.26744v1 (ACM MM 2026) + paper/G2D_Supplementary.pdf",
            "files": ["qwen3vl/v5_adaptive_eval_qwen35.py", "qwen3vl/dclip_topk_gen.py", "qwen3vl/run_qwen35_9b_correct8_master.sh",
                      "docs/protocol_transparency.md"]}
VERSION = "bp1_g2d_adapted_v1"
TEMPLATE = "a photo of a {classname}."           # official: build_vanilla_text_features / paper Sec. 4.1
ROUTE_A, ROUTE_B = "A_clip", "B_verifier"
FUZZY_THRESHOLD = 0.85                           # official: `if fuzzy_score >= 0.85`


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def dual_view_probs(img_top: np.ndarray, img_side: np.ndarray, text: np.ndarray, logit_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Official per view: logits = logit_scale * normalised image @ normalised text (the code hard-codes 100.0 = the
    ViT-B/16 logit_scale.exp()). Adaptation: the two views' logits are averaged, then softmax over all classes."""
    logits = logit_scale * ((img_top @ text.T) + (img_side @ text.T)) / 2.0
    return logits, softmax(logits)


def compute_clip_entropy(probs) -> float:
    """Official: Shannon entropy in nats, terms with p <= 1e-10 skipped."""
    h = 0.0
    for p in probs:
        if p > 1e-10:
            h -= p * math.log(p)
    return h


def adaptive_k(probs, k_min: int = 3, k_max: int = 10, entropy_low: float = 0.5, entropy_high: float = 2.0) -> int:
    """Official adaptive_k: K_min at or below tau_low, K_max at or above tau_high, linear in between with Python round()
    (half to even), clamped to [K_min, K_max]."""
    h = compute_clip_entropy(probs)
    if h <= entropy_low:
        return k_min
    if h >= entropy_high:
        return k_max
    ratio = (h - entropy_low) / (entropy_high - entropy_low)
    return min(k_max, max(k_min, round(k_min + ratio * (k_max - k_min))))


def route(top1_prob: float, theta_high: float = 0.70) -> str:
    """Official confidence route: top1_prob >= theta_high -> Route A (CLIP), else Route B (verifier)."""
    return ROUTE_A if top1_prob >= theta_high else ROUTE_B


def ranked(probs: np.ndarray, ids: list[str]) -> list[tuple[str, float]]:
    """All classes by descending probability (ties: vocabulary order)."""
    order = np.argsort(-np.asarray(probs), kind="stable")
    return [(ids[int(i)], float(probs[int(i)])) for i in order]


def build_prompt(tpl: dict, candidates_with_prob: list[tuple[str, float]]) -> str:
    """Official build_v5_prompt, fusion mode, show_prob=True, full_class_list=False, label_only: the numbered candidate
    lines "  {i}. {name} ({p*100:.1f}%)" in CLIP order and the comma-joined shortlist."""
    hints = "\n".join(tpl["hint_line"].format(i=i, name=n, prob_pct=p * 100) for i, (n, p) in enumerate(candidates_with_prob, 1))
    shortlist = ", ".join(n for n, _ in candidates_with_prob)
    return tpl["template"].format(domain_hint=tpl["domain_hint"], hints=hints, shortlist=shortlist)


def extract_reasoning_and_answer(raw: str | None) -> tuple[str, str]:
    """Official: strips <think> blocks / takes an 'Answer:' line; for label-only outputs returns the text itself."""
    text = (raw or "").strip()
    if not text:
        return "", ""
    reasoning_parts = []
    think_blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if think_blocks:
        reasoning_parts.extend(b.strip() for b in think_blocks if b.strip())
    m = re.search(r"(?:^|\n)\s*Answer\s*:\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        answer = m.group(1).strip()
        rest = re.sub(r"(?:^|\n)\s*Answer\s*:\s*.+?\s*$", "", text, count=1, flags=re.IGNORECASE | re.DOTALL).strip()
        rest = re.sub(r"</?think>", "", rest, flags=re.IGNORECASE).strip()
        if rest and not reasoning_parts:
            reasoning_parts.append(rest)
        return "\n\n".join(p for p in reasoning_parts if p).strip(), answer
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i, line in enumerate(lines):
        m = re.match(r"^Answer\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if m:
            if not reasoning_parts and i > 0:
                reasoning_parts.append("\n".join(lines[:i]).strip())
            return "\n\n".join(p for p in reasoning_parts if p).strip(), m.group(1).strip()
    return "\n\n".join(p for p in reasoning_parts if p).strip(), text


def exact_match(raw: str, names: list[str]) -> str | None:
    """Official exact_match: lower-case, trailing '.' stripped, a numbered prefix '1. ' or surrounding quotes removed."""
    raw_l = raw.strip().rstrip(".").lower()
    for c in names:
        if c.lower() == raw_l:
            return c
    m = re.match(r"^\d+\.\s*(.+)$", raw_l)
    if m:
        cleaned = m.group(1).strip()
        for c in names:
            if c.lower() == cleaned:
                return c
    unq = raw_l.strip("\"'")
    for c in names:
        if c.lower() == unq:
            return c
    return None


def fuzzy_match(raw: str, names: list[str]) -> tuple[str, float, str]:
    """Official fuzzy_match: a candidate contained in the answer (or the answer in a candidate) scores 0.9, first in list
    order; otherwise the best SequenceMatcher ratio. Returns (name, score, rule).
    Guard (documented deviation): an empty answer never takes the containment rule (in the official code "" is contained
    in every name, so an empty output silently became the first candidate; the paper's SequenceMatcher gives 0)."""
    raw_l = raw.strip().lower().rstrip(".")
    if raw_l:
        for c in names:
            if c.lower() in raw_l or raw_l in c.lower():
                return c, 0.9, "containment"
    scores = [SequenceMatcher(None, raw_l, c.lower()).ratio() for c in names]
    best = max(range(len(scores)), key=lambda i: scores[i])
    return names[best], scores[best], "sequence_matcher"


class TokenTrie:
    """Official TokenTrie: token-id prefix tree of the valid labels; a complete label is marked with a leaf entry."""

    LEAF = "__LEAF__"

    def __init__(self):
        self.root: dict = {}

    def insert(self, token_ids: list[int], label: str) -> None:
        node = self.root
        for tid in token_ids:
            node = node.setdefault(tid, {})
        node[self.LEAF] = label

    def get_valid_tokens(self, prefix: list[int]) -> list[int]:
        node = self.root
        for tid in prefix:
            if tid not in node:
                return []
            node = node[tid]
        return [k for k in node if k != self.LEAF]

    def is_complete(self, prefix: list[int]) -> str | None:
        node = self.root
        for tid in prefix:
            if tid not in node:
                return None
            node = node[tid]
        return node.get(self.LEAF)


def build_trie(names: list[str], encode) -> tuple[TokenTrie, dict[str, list[int]]]:
    """Official build_trie: tokenizer.encode(c, add_special_tokens=False), no leading space (the Qwen answer starts right
    after the assistant header). `encode` maps a string to token ids."""
    trie, ids = TokenTrie(), {}
    for c in names:
        t = list(encode(c))
        if t:
            trie.insert(t, c)
            ids[c] = t
    return trie, ids


def prefix_allowed_tokens(trie: TokenTrie, prompt_len: int, eos_id: int):
    """Official prefix_allowed_tokens_fn: a completed label forces EOS; otherwise only the trie continuations; a prefix
    outside the trie (cannot happen under the constraint) gets EOS."""
    def fn(batch_id, input_ids):
        generated = input_ids[prompt_len:].tolist()
        if trie.is_complete(generated) is not None:
            return [eos_id]
        valid = trie.get_valid_tokens(generated)
        return valid if valid else [eos_id]
    return fn


def trie_report(names: list[str], encode, decode, max_new_tokens: int) -> dict:
    """Checks of the trie under a real tokenizer: decode(encode(name)) == name, no label is a token prefix of another
    (that label could never be generated: a completed label forces EOS), and every label fits max_new_tokens."""
    _, ids = build_trie(names, encode)
    roundtrip = [n for n in names if decode(ids.get(n, [])) != n]
    prefix = [[a, b] for a in names for b in names if a != b and ids.get(a) and ids[b][: len(ids[a])] == ids[a]]
    lengths = {n: len(ids.get(n, [])) for n in names}
    return {"n_labels": len(names), "empty_encodings": [n for n in names if not ids.get(n)], "roundtrip_failures": roundtrip,
            "token_prefix_conflicts": prefix, "max_tokens": max(lengths.values()) if lengths else 0,
            "too_long": [n for n, k in lengths.items() if k + 1 > max_new_tokens],
            "ok": not roundtrip and not prefix and all(lengths.values()) and all(k + 1 <= max_new_tokens for k in lengths.values())}


def project(raw: str | None, names: list[str], trie_decode=None) -> dict:
    """Official three-stage label projection on the candidate names: exact -> fuzzy (>= 0.85) -> trie re-generation, the
    trie output then mapped by exact match, else fuzzy match without threshold (official). trie_decode() -> (text, info)
    runs the constrained re-generation; it is called only when the first two stages fail."""
    reasoning, answer = extract_reasoning_and_answer(raw)
    text = answer or (raw or "")
    out = {"answer_text": answer, "reasoning_trace": reasoning or None, "stage": None, "label": None, "fuzzy_score": None,
           "fuzzy_rule": None, "trie_raw": None, "trie": None, "raw_in_candidates": (raw or "").strip() in names}
    m = exact_match(text, names)
    if m is not None:
        out.update(stage="exact", label=m)
        return out
    c, score, rule = fuzzy_match(text, names)
    out.update(fuzzy_score=round(float(score), 6), fuzzy_rule=rule)
    if score >= FUZZY_THRESHOLD:
        out.update(stage="fuzzy", label=c)
        return out
    if trie_decode is None:
        raise RuntimeError("trie-constrained re-generation needed but no decoder given")
    t_raw, info = trie_decode()
    out.update(stage="trie", trie_raw=t_raw, trie=info)
    if t_raw is None:                                # the re-generation itself failed: no label, counted wrong
        out["stage"] = "trie_error"
        return out
    m = exact_match(t_raw, names)
    if m is None:
        m = fuzzy_match(t_raw, names)[0]
        out["trie_mapping"] = "fuzzy_no_threshold"
    else:
        out["trie_mapping"] = "exact"
    out["label"] = m
    return out
