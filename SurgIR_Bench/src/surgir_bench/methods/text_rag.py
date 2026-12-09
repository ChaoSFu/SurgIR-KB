"""E2 inference method: VLM + Text RAG over the SurgIR-KB Text Knowledge Base.

Two calls per sample, both with the same two anonymised query images (Image 1 = top view, Image 2 = side view):
  1. describe  (prompts/e2_describe_v1.txt): visible features + up to 3 candidate names, as JSON;
  2. answer    (prompts/e2_text_rag_v2.yaml): the top-k text-KB entries retrieved with that description, an instruction
               to use an entry only if it matches the images, and the unchanged E1 three-level task.
Retrieval: surgir_kb.text_kb.retrieval.TextRetriever on the released corpus (BM25 by default; one entry per
instrument type). No filters are applied - nothing derived from ground truth can reach retrieval or the prompt.
The description is never re-requested.

Query builder (text_rag.query_builder):
  strict_v2 (default) - only the whitelisted describe fields of the query mode are used: DESC_FIELDS for `description`,
            candidate_names for `candidates`, both for `description+candidates`. Unparseable output is used as raw text
            only in `description+candidates` (it cannot be split into description and names); otherwise the query is
            empty, nothing is retrieved, and `retrieval.empty_reason` says why.
  legacy_v1 - the builder of the first E2 runs, kept to reproduce them: JSON without the requested fields falls back to
            all its string values (so `description` could retrieve with the candidate names and `candidates` with the
            description), and raw text is used in every mode.
"""
from __future__ import annotations

import json
import re

from ..common import load_yaml
from ..evaluation.normalization import is_unknown
from .parsing import strip_thinking
from .zero_shot import ZeroShotMethod

QUERY_MODES = ("description+candidates", "description", "candidates")
QUERY_BUILDERS = ("strict_v2", "legacy_v1")
DESC_FIELDS = ("overall_shape", "handle", "joint_or_lock", "working_end", "tip", "curvature", "other_features")
CANDIDATE_FIELD = "candidate_names"
MAX_QUERY_CHARS = 2000


def parse_description(text: str | None) -> tuple[dict | None, str]:
    """-> (parsed JSON object or None, cleaned text). No repair, no second request."""
    if text is None:
        return None, ""
    t, _ = strip_thinking(text)                     # also an unbalanced "...</think>" (opening tag in the chat template)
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


def _legacy_v1(parsed: dict | None, raw: str, mode: str) -> tuple[str, str]:
    """The query builder of the first E2 runs, unchanged (text_rag.query_builder=legacy_v1)."""
    if parsed is None:
        return raw[:MAX_QUERY_CHARS], "raw_text"
    parts = []
    if mode in ("description+candidates", "description"):
        for f in DESC_FIELDS:
            v = parsed.get(f)
            if isinstance(v, (list, tuple)):
                v = ", ".join(str(x) for x in v)
            if v and not is_unknown(v):
                parts.append(f"{f.replace('_', ' ')}: {v}.")
    if mode in ("description+candidates", "candidates"):
        c = parsed.get(CANDIDATE_FIELD) or []
        c = [str(x) for x in (c if isinstance(c, list) else [c]) if x and not is_unknown(x)][:3]
        if c:
            parts.append("Candidate names: " + ", ".join(c) + ".")
    if not parts:                                   # valid JSON but not the requested fields: use its string values
        vals = []
        for v in parsed.values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, str) and x.strip() and not is_unknown(x):
                    vals.append(x.strip())
        return " ".join(vals)[:MAX_QUERY_CHARS], "json_values_fallback"
    return " ".join(parts), "description_json"


def field_values(v) -> list[str]:
    """Usable values of one describe field: a string / number or a list of them; empty and Unknown items are dropped."""
    out = []
    for x in (v if isinstance(v, (list, tuple)) else [v]):
        if isinstance(x, bool) or not isinstance(x, (str, int, float)):
            continue
        t = str(x).strip()
        if t and not is_unknown(t):
            out.append(t)
    return out


def build_query(parsed: dict | None, raw: str, mode: str, builder: str = "strict_v2") -> dict:
    """-> {query, source, fields, ignored_keys, empty_reason}. `source`: description_json | raw_text | none
    (strict_v2) or json_values_fallback (legacy_v1). `empty_reason` is set whenever the query is empty."""
    if mode not in QUERY_MODES:
        raise ValueError(f"query mode must be one of {QUERY_MODES}")
    if builder == "legacy_v1":
        q, src = _legacy_v1(parsed, raw, mode)
        return {"query": q, "source": src, "fields": None, "ignored_keys": None, "empty_reason": None if q.strip() else "empty_query"}
    if builder != "strict_v2":
        raise ValueError(f"query builder must be one of {QUERY_BUILDERS}")
    use_desc, use_cand = mode != "candidates", mode != "description"

    def res(query="", source="none", fields=(), ignored=None, reason=None):
        return {"query": query, "source": source, "fields": list(fields), "ignored_keys": ignored, "empty_reason": reason}

    if parsed is None:
        if not raw.strip():
            return res(reason="empty_description")
        if use_desc and use_cand:
            return res(raw[:MAX_QUERY_CHARS], "raw_text")
        return res(reason="unparseable_description")     # raw text cannot be split into description and candidate names
    requested = (DESC_FIELDS if use_desc else ()) + ((CANDIDATE_FIELD,) if use_cand else ())
    ignored = sorted(str(k) for k in parsed if k not in requested)
    parts, fields = [], []
    for f in requested:
        vals = field_values(parsed.get(f))
        if f == CANDIDATE_FIELD:
            vals = vals[:3]
            if vals:
                parts.append("Candidate names: " + ", ".join(vals) + ".")
        elif vals:
            parts.append(f"{f.replace('_', ' ')}: {', '.join(vals)}.")
        if vals:
            fields.append(f)
    if not parts:
        reason = "requested_fields_empty_or_unknown" if any(k in parsed for k in requested) else "requested_fields_missing"
        return res(ignored=ignored, reason=reason)
    return res(" ".join(parts)[:MAX_QUERY_CHARS], "description_json", fields, ignored)


class TextRAGMethod(ZeroShotMethod):
    method_id = "text_rag"

    def __init__(self, client, prompt_path, prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id,
                 rag_cfg: dict, retriever, describe_text: str, describe_sha256: str, kb_info: dict, type_names: dict[str, dict]):
        if input_mode not in ("dual_view", "top_only", "single_view"):
            raise NotImplementedError("E2 text RAG is implemented for dual_view and (with single-view prompts) top_only / single_view input")
        self.tpl = load_yaml(prompt_path)
        from .zero_shot import check_single_view_texts
        check_single_view_texts(input_mode, describe_text, *(str(v) for v in self.tpl.values()))
        super().__init__(client, "", prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id)
        self.cfg = {"query_mode": "description+candidates", "query_builder": "strict_v2", "top_k": 5,
                    "card_types": ["instrument_type", "instrument_variant"],
                    "deduplicate_by": "instrument_type", "backend": "bm25", **(rag_cfg or {})}
        if self.cfg["query_mode"] not in QUERY_MODES:
            raise ValueError(f"text_rag.query_mode must be one of {QUERY_MODES}")
        if self.cfg["query_builder"] not in QUERY_BUILDERS:
            raise ValueError(f"text_rag.query_builder must be one of {QUERY_BUILDERS}")
        self.retriever, self.describe_text, self.describe_sha = retriever, describe_text, describe_sha256
        self.kb_info, self.type_names = kb_info, type_names

    def fingerprint_params(self) -> dict:
        p = {"text_kb_version": self.kb_info["knowledge_version"], "corpus_sha256": self.kb_info["corpus_sha256"],
             "describe_prompt_sha256": self.describe_sha,
             **{k: self.cfg[k] for k in ("query_mode", "top_k", "card_types", "deduplicate_by", "backend")}}
        if self.cfg["query_builder"] != "legacy_v1":       # runs made before the strict builder keep their fingerprint
            p["query_builder"] = self.cfg["query_builder"]
        return p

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
            qi = build_query(parsed, clean, self.cfg["query_mode"], self.cfg["query_builder"])
            docs = self.retrieve(qi["query"])
            info[i] = {"description": {"raw_response": d.raw_response, "parsed": parsed, "query_source": qi["source"],
                                       "latency_ms": d.latency_ms, "input_tokens": d.input_tokens, "output_tokens": d.output_tokens,
                                       "finish_reason": (d.extra or {}).get("finish_reason")},
                       "retrieval": {"query": qi["query"], "query_mode": self.cfg["query_mode"], "query_builder": self.cfg["query_builder"],
                                     "query_fields": qi["fields"], "ignored_keys": qi["ignored_keys"], "top_k": int(self.cfg["top_k"]),
                                     "empty_reason": qi["empty_reason"] or (None if docs else "no_hits"),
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
