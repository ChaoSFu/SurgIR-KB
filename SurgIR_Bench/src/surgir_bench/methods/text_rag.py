"""E2 inference method: VLM + Text RAG over the SurgIR-KB Text Knowledge Base.

Two calls per sample, both with the same two anonymised query images (Image 1 = top view, Image 2 = side view):
  1. describe  (prompts/e2_describe_v1.txt): visible features + up to 3 candidate names, as JSON;
  2. answer    (prompts/e2_text_rag_v2.yaml): the top-k text-KB entries retrieved with that description, an instruction
               to use an entry only if it matches the images, and the unchanged E1 three-level task.
Retrieval: surgir_kb.text_kb.retrieval.TextRetriever on the released corpus (BM25 by default; one entry per
instrument type). No filters are applied - nothing derived from ground truth can reach retrieval or the prompt.
The description is never re-requested: an unparseable description falls back to its raw text as the query.
"""
from __future__ import annotations

import json
import re

from ..common import load_yaml
from ..evaluation.normalization import is_unknown
from .zero_shot import ZeroShotMethod

QUERY_MODES = ("description+candidates", "description", "candidates")
DESC_FIELDS = ("overall_shape", "handle", "joint_or_lock", "working_end", "tip", "curvature", "other_features")


def parse_description(text: str | None) -> tuple[dict | None, str]:
    """-> (parsed JSON object or None, cleaned text). No repair, no second request."""
    if text is None:
        return None, ""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    try:
        obj = json.loads(t)
        return (obj if isinstance(obj, dict) else None), t
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if 0 <= i < j:
            try:
                obj = json.loads(t[i:j + 1])
                return (obj if isinstance(obj, dict) else None), t
            except json.JSONDecodeError:
                pass
    return None, t


def build_query(parsed: dict | None, raw: str, mode: str) -> tuple[str, str]:
    """-> (query text, source). Unknown / empty fields are dropped."""
    if parsed is None:
        return raw[:2000], "raw_text"
    parts = []
    if mode in ("description+candidates", "description"):
        for f in DESC_FIELDS:
            v = parsed.get(f)
            if isinstance(v, (list, tuple)):
                v = ", ".join(str(x) for x in v)
            if v and not is_unknown(v):
                parts.append(f"{f.replace('_', ' ')}: {v}.")
    if mode in ("description+candidates", "candidates"):
        c = parsed.get("candidate_names") or []
        c = [str(x) for x in (c if isinstance(c, list) else [c]) if x and not is_unknown(x)][:3]
        if c:
            parts.append("Candidate names: " + ", ".join(c) + ".")
    if not parts:                                   # valid JSON but not the requested fields: use its string values
        vals = []
        for v in parsed.values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, str) and x.strip() and not is_unknown(x):
                    vals.append(x.strip())
        return " ".join(vals)[:2000], "json_values_fallback"
    return " ".join(parts), "description_json"


class TextRAGMethod(ZeroShotMethod):
    method_id = "text_rag"

    def __init__(self, client, prompt_path, prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id,
                 rag_cfg: dict, retriever, describe_text: str, describe_sha256: str, kb_info: dict, type_names: dict[str, dict]):
        if input_mode != "dual_view":
            raise NotImplementedError("E2 text RAG is implemented for dual_view input")
        self.tpl = load_yaml(prompt_path)
        super().__init__(client, "", prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id)
        self.cfg = {"query_mode": "description+candidates", "top_k": 5, "card_types": ["instrument_type", "instrument_variant"],
                    "deduplicate_by": "instrument_type", "backend": "bm25", **(rag_cfg or {})}
        if self.cfg["query_mode"] not in QUERY_MODES:
            raise ValueError(f"text_rag.query_mode must be one of {QUERY_MODES}")
        self.retriever, self.describe_text, self.describe_sha = retriever, describe_text, describe_sha256
        self.kb_info, self.type_names = kb_info, type_names

    def fingerprint_params(self) -> dict:
        return {"text_kb_version": self.kb_info["knowledge_version"], "corpus_sha256": self.kb_info["corpus_sha256"],
                "describe_prompt_sha256": self.describe_sha,
                **{k: self.cfg[k] for k in ("query_mode", "top_k", "card_types", "deduplicate_by", "backend")}}

    # ------------------------------------------------------------------ retrieval + prompt
    def retrieve(self, query: str) -> list[dict]:
        if not query.strip():
            return []
        hits = self.retriever.search(query, int(self.cfg["top_k"]), {"card_type": self.cfg["card_types"]})
        out = []
        for r, h in enumerate(hits, 1):
            tn = self.type_names.get(h.get("instrument_type_id") or "", {})
            out.append({"rank": r, "document_id": h["document_id"], "card_id": h["card_id"], "card_type": h["card_type"],
                        "family_id": h.get("family_id"), "instrument_type_id": h.get("instrument_type_id"), "variant_id": h.get("variant_id"),
                        "score": h["score"], "type_name": tn.get("canonical_name"), "type_aliases": tn.get("aliases", []), "text": h["text"]})
        return out

    def answer_text(self, docs: list[dict]) -> str:
        t = self.tpl
        knowledge = "\n".join(t["entry"].format(i=d["rank"], text=d["text"]) for d in docs) if docs else t["no_knowledge"]
        return f"{t['intro']}\n\n{t['knowledge_intro']}\n{knowledge}\n\n{t['instruction']}\n\n{t['task']}"

    # ------------------------------------------------------------------ inference
    def run_batch(self, qs: list[dict]) -> list[dict]:
        prepared = []
        for q in qs:
            try:
                prepared.append(self.build_images(q))
            except Exception as e:  # noqa: BLE001
                prepared.append(e)
        ok = [i for i, p in enumerate(prepared) if not isinstance(p, Exception)]
        desc = dict(zip(ok, self.client.predict_parts_batch([[*prepared[i], self.describe_text] for i in ok]) if ok else []))
        stage2, info = [], {}
        for i in ok:
            d = desc[i]
            if d.status != "success":
                continue
            parsed, clean = parse_description(d.raw_response)
            query, source = build_query(parsed, clean, self.cfg["query_mode"])
            docs = self.retrieve(query)
            info[i] = {"description": {"raw_response": d.raw_response, "parsed": parsed, "query_source": source,
                                       "latency_ms": d.latency_ms, "input_tokens": d.input_tokens, "output_tokens": d.output_tokens,
                                       "finish_reason": (d.extra or {}).get("finish_reason")},
                       "retrieval": {"query": query, "query_mode": self.cfg["query_mode"], "top_k": int(self.cfg["top_k"]),
                                     "docs": [{k: v for k, v in x.items() if k != "text"} for x in docs]},
                       "text": self.answer_text(docs)}
            stage2.append(i)
        ans = dict(zip(stage2, self.client.predict_parts_batch([[*prepared[i], info[i]["text"]] for i in stage2]) if stage2 else []))
        out = []
        for i, q in enumerate(qs):
            if isinstance(prepared[i], Exception):
                out.append(self._record(q, None, None, error=f"image preparation failed: {prepared[i]}"))
                continue
            if i not in ans:                                   # describe call failed (service error): no second call
                rec = self._record(q, prepared[i], desc[i])
                rec["stage_failed"] = "describe"
                out.append(rec)
                continue
            res = ans[i]
            rec = self._record(q, prepared[i], res)
            d = desc[i]
            rec["description"] = info[i]["description"]
            rec["retrieval"] = info[i]["retrieval"]
            for k in ("input_tokens", "output_tokens"):            # totals over both calls (None if either is unreported)
                rec[k] = (res.to_dict()[k] + getattr(d, k)) if res.to_dict()[k] is not None and getattr(d, k) is not None else None
            if res.latency_ms is not None and d.latency_ms is not None:
                rec["latency_ms"] = res.latency_ms + d.latency_ms
            rec["answer_call"] = {"latency_ms": res.latency_ms, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens}
            out.append(rec)
        return out
