r"""B16 RAR (Adapted): Retrieving And Ranking augmented MLLMs (Liu et al., IEEE TIP; arXiv 2403.13805v2), the
training-free in-context-learning ranking version, adapted to dual-view surgical-instrument recognition.

Upstream: https://github.com/Liuziyu77/RAR @ cea6dda1e6194ce7d2e779e1c8e867fbd2346ac4 (Apache-2.0). The pieces ported
from Few_shot/build_memory.ipynb (memory + CLIP k-NN) and Few_shot/retrieve_and_rerank.py (ranking prompt, response
parsing, fallback) are marked "official". Every adaptation and its reason is in docs/benchmark_rar_g2d_method_audit.md.

Pipeline (one sample):
1. External memory: the frozen SurgIR-KB v1 visual reference set that R14 uses (the 373 FineG representative images of
   knowledge/fineg_kb_v1, all 94 types), encoded with the official OpenAI CLIP ViT-B/16 image encoder (the B05 weights,
   CLIP's own preprocessing), L2-normalised. Each entry keeps reference image id, embedding, type id, canonical name and
   provenance. No benchmark image, no label, no R14 score, no hierarchy prior, no description.
2. Retrieval (official: faiss inner product over normalised CLIP embeddings = cosine, instance level). Adaptation for the
   two query views: reference score = mean of the top-view and side-view cosines (equal weights). Exact search over the
   373 vectors instead of the HNSW approximation.
3. Candidates: the official code takes the class labels of the first top_k=5 retrieved INSTANCES, duplicates included.
   Adaptation for the fixed 5-type budget: references in score order, types kept at their first occurrence, the first 5
   distinct types. The official instance-level top 5 (with duplicates) is recorded as a diagnostic.
4. Ranking: the VLM sees the two query views and the ICL ranking prompt with the 5 candidate names (prompts/bp1_rar_rank_icl_v1.yaml).
5. Parsing (official): the first [...] of the answer, items by the regex '[^']+'|[^,]+ (adapted: \s*'[^']+'|[^,]+, so a
   quoted name with a comma is kept whole), stripped of quotes and spaces;
   every item must be an exact canonical name of the vocabulary (official: classnames.index over all classes), else the
   whole answer is a format error and the retrieval order is kept (official fallback: labels = pre_class). Fixed before any
   run where the official code is silent or buggy: no bracket -> format error (the official loop would reuse the
   previous sample's list); an empty list -> format error (official: pred[0] raises). Duplicates, incomplete lists and
   vocabulary names outside the candidates are accepted, as in the official code. Final L2 = the first item.
Inference side only: no ground truth is read here.
"""
from __future__ import annotations

import re

import numpy as np

UPSTREAM = {"repo": "https://github.com/Liuziyu77/RAR", "commit": "cea6dda1e6194ce7d2e779e1c8e867fbd2346ac4", "license": "Apache-2.0",
            "paper": "arXiv:2403.13805v2 (IEEE TIP)", "files": ["Few_shot/build_memory.ipynb", "Few_shot/retrieve_and_rerank.py",
                                                                 "CLIP-Cls/eval.py (top-1 = pred[0])"]}
VERSION = "bp1_rar_adapted_v1"
PARSER_VERSION = "rar_official_parse_v1"
BRACKET = re.compile(r"\[(.*?)\]")              # official: re.search(r"\[(.*?)\]", response)  (no DOTALL)
OFFICIAL_ITEM = re.compile(r"'[^']+'|[^,]+")    # official: re.findall(r"'[^']+'|[^,]+", content_inside_brackets)
# Adaptation: a quoted item may follow whitespace. The official pattern reads " 'Eye (Lid) Speculum, other designs'" with
# [^,]+ (the quote is not at the match start) and splits it at the inner comma, so the 3 canonical names that contain a
# comma could never be parsed from the list format the prompt asks for. For every comma-free name both patterns give the
# same items (tested); an unquoted name with a comma is still split (format error), as in the official code.
ITEM = re.compile(r"\s*'[^']+'|[^,]+")


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def build_memory(reps: list[dict], vectors: np.ndarray, tax: dict) -> dict:
    """The external memory: one entry per reference image (FineG representative order), with its CLIP embedding."""
    if len(reps) != len(vectors):
        raise ValueError(f"{len(reps)} references but {len(vectors)} embeddings")
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    entries = []
    for r in reps:
        if r["type_id"] not in names:
            raise ValueError(f"reference {r['image_id']} has type {r['type_id']} outside the frozen taxonomy")
        entries.append({"ref_image_id": r["image_id"], "type_id": r["type_id"], "canonical_name": names[r["type_id"]],
                        "provenance": {k: r.get(k) for k in ("source_type", "modality", "product_ids", "sha256", "rank_in_type")}})
    return {"entries": entries, "vectors": l2n(vectors), "types": [e["type_id"] for e in entries]}


def reference_scores(q_top: np.ndarray, q_side: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Dual-view adaptation: per reference, the mean of the two views' cosine similarities (inputs L2-normalised)."""
    return (vectors @ l2n(q_top) + vectors @ l2n(q_side)) / 2.0


def instance_order(scores: np.ndarray) -> np.ndarray:
    """References by descending score; ties keep the memory order (deterministic)."""
    return np.argsort(-np.asarray(scores), kind="stable")


def distinct_types(order, ref_types: list[str], k: int | None = None) -> list[str]:
    """Types in the order of their first retrieved reference (the adaptation to a budget of k distinct types)."""
    seen, out = set(), []
    for i in order:
        t = ref_types[int(i)]
        if t not in seen:
            seen.add(t)
            out.append(t)
            if k is not None and len(out) == k:
                break
    return out


def official_instance_topk(order, ref_types: list[str], k: int = 5) -> list[str]:
    """The official candidate list: the labels of the first k retrieved instances, duplicates kept (diagnostic only)."""
    return [ref_types[int(i)] for i in list(order)[:k]]


def build_prompt(template: str, names: list[str]) -> str:
    """Official formatting: the Python list of the candidate names, e.g. ['Kelly Scissors', 'Mayo-Stille Scissors']."""
    return template.format(categories=str(list(names)))


def parse_ranking(response: str | None, name_to_type: dict[str, str], candidates: list[str]) -> dict:
    """Official parse of the ranked list (see the module docstring). name_to_type: the 94 canonical names (exact)."""
    out = {"parser_version": PARSER_VERSION, "status": "format_error", "reason": None, "names": [], "type_ids": [],
           "complete_permutation": False, "duplicates": 0, "outside_candidates": 0, "n_items": 0}
    if not response:
        out["reason"] = "empty response"
        return out
    m = BRACKET.search(response)
    if not m:
        out["reason"] = "no [...] list"
        return out
    names = [item.strip("' ").strip() for item in ITEM.findall(m.group(1))]
    out["names"], out["n_items"] = names, len(names)
    if not names:
        out["reason"] = "empty list"
        return out
    missing = [n for n in names if n not in name_to_type]
    if missing:
        out["reason"] = f"not a vocabulary name: {missing[0]!r}" + (f" (+{len(missing) - 1} more)" if len(missing) > 1 else "")
        return out
    ids = [name_to_type[n] for n in names]
    cand = set(candidates)
    out.update(status="ok", type_ids=ids, duplicates=len(ids) - len(set(ids)), outside_candidates=sum(t not in cand for t in ids),
               complete_permutation=sorted(ids) == sorted(candidates))
    return out


def decide(parsed: dict, retrieval_top1: str) -> tuple[str, str]:
    """Final L2: the first ranked item; on a format error the retrieval order is kept (official fallback)."""
    if parsed["status"] == "ok":
        return parsed["type_ids"][0], "vlm_rank1"
    return retrieval_top1, "format_error_fallback_retrieval_top1"
