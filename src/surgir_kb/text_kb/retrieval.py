"""Text retrieval over the released retrieval corpus.

* BM25 (Okapi, k1=1.5, b=0.75): dependency-free, always available.
* Dense (optional): configurable EmbeddingClient - a local pre-trained model loaded with local_files_only (never
  downloaded) or an OpenAI-compatible /embeddings endpoint (key from an environment variable) - FAISS inner-product
  index when faiss is installed, exact NumPy search otherwise.
* hybrid: reciprocal-rank fusion of BM25 and dense.

TextRetriever.search(query, top_k, filters) filters on family_id / instrument_type_id / variant_id / manufacturer /
card_type / review_status (filters must come from model predictions or retrieval results at inference time, never
from evaluation ground truth) and by default searches family / type / variant cards only (product cards are for
provenance) and keeps one document per instrument type, so near-identical SKUs cannot fill the top-k.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ..common.core import read_jsonl, write_json

STOP = {"a", "an", "the", "and", "or", "of", "with", "for", "to", "in", "on", "by", "is", "are", "as", "at", "from", "this", "that"}


def _fold(t: str) -> str:
    """Light plural folding (handles -> handle, blades -> blade, scissors -> scissor, forceps -> forcep)."""
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and not t[-2].isdigit():
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[./][0-9]+)?", text.lower())
    return [_fold(t) for t in toks if t not in STOP]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_ids: list[str] = []
        self.tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.lens: list[int] = []

    def fit(self, docs: list[tuple[str, str]]) -> "BM25Index":
        for did, text in docs:
            toks = tokenize(text)
            c = Counter(toks)
            self.doc_ids.append(did)
            self.tf.append(dict(c))
            self.lens.append(len(toks))
            for t in c:
                self.df[t] = self.df.get(t, 0) + 1
        return self

    def scores(self, query: str) -> np.ndarray:
        n = len(self.doc_ids)
        avg = (sum(self.lens) / n) if n else 0.0
        s = np.zeros(n)
        for t in set(tokenize(query)):
            df = self.df.get(t)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / (avg or 1)))
        return s

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / "bm25.json", {"k1": self.k1, "b": self.b, "doc_ids": self.doc_ids, "tf": self.tf, "df": self.df, "lens": self.lens})

    @classmethod
    def load(cls, d: Path) -> "BM25Index":
        o = json.loads((d / "bm25.json").read_text())
        x = cls(o["k1"], o["b"])
        x.doc_ids, x.tf, x.df, x.lens = o["doc_ids"], o["tf"], o["df"], o["lens"]
        return x


class EmbeddingClient:
    """backend=local: transformers model at model_path (local_files_only, mean pooling); backend=api: OpenAI-compatible."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._model = None

    def describe(self) -> dict:
        return {k: self.cfg.get(k) for k in ("backend", "model_path", "model_name", "base_url", "normalize_embeddings")}

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.cfg.get("backend") == "api":
            v = self._embed_api(texts)
        else:
            v = self._embed_local(texts)
        if self.cfg.get("normalize_embeddings", True):
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return v.astype("float32")

    def _embed_api(self, texts):
        import requests
        key = os.environ.get(self.cfg.get("api_key_env") or "TEXT_EMBEDDING_API_KEY")
        if not key or not self.cfg.get("base_url") or not self.cfg.get("model_name"):
            raise RuntimeError("embedding api: set embedding.base_url, embedding.model_name and the key environment variable")
        out = []
        for i in range(0, len(texts), int(self.cfg.get("batch_size", 32))):
            r = requests.post(self.cfg["base_url"].rstrip("/") + "/embeddings", timeout=120, headers={"Authorization": f"Bearer {key}"},
                              json={"model": self.cfg["model_name"], "input": texts[i:i + int(self.cfg.get("batch_size", 32))]})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return np.asarray(out, dtype="float32")

    def _embed_local(self, texts):
        if not self.cfg.get("model_path"):
            raise RuntimeError("embedding.backend=local needs embedding.model_path (models are never downloaded automatically)")
        import torch
        from transformers import AutoModel, AutoTokenizer
        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(self.cfg["model_path"], local_files_only=True)
            self._model = AutoModel.from_pretrained(self.cfg["model_path"], local_files_only=True).eval()
        out = []
        for i in range(0, len(texts), int(self.cfg.get("batch_size", 32))):
            b = self._tok(texts[i:i + int(self.cfg.get("batch_size", 32))], padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.inference_mode():
                h = self._model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
        return np.concatenate(out)


class DenseIndex:
    def __init__(self, doc_ids: list[str], vectors: np.ndarray, meta: dict):
        self.doc_ids, self.vectors, self.meta = doc_ids, vectors.astype("float32"), meta

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        write_json(d / "meta.json", {"doc_ids": self.doc_ids, **self.meta})
        try:
            import faiss
            idx = faiss.IndexFlatIP(self.vectors.shape[1])
            idx.add(self.vectors)
            faiss.write_index(idx, str(d / "index.faiss"))
        except ImportError:
            pass

    @classmethod
    def load(cls, d: Path) -> "DenseIndex":
        m = json.loads((d / "meta.json").read_text())
        return cls(m.pop("doc_ids"), np.load(d / "vectors.npy"), m)

    def scores(self, qv: np.ndarray) -> np.ndarray:
        return self.vectors @ qv.reshape(-1)


class TextRetriever:
    def __init__(self, corpus: list[dict], bm25: BM25Index | None = None, dense: DenseIndex | None = None,
                 embedder: EmbeddingClient | None = None, backend: str = "bm25", deduplicate_by: str = "instrument_type",
                 default_card_types: list[str] | None = None, product_sources: dict[str, list[dict]] | None = None):
        self.docs = corpus
        self.pos = {d["document_id"]: i for i, d in enumerate(corpus)}
        self.bm25 = bm25 or BM25Index().fit([(d["document_id"], d["text"]) for d in corpus])
        self.dense, self.embedder, self.backend = dense, embedder, backend
        self.dedup = deduplicate_by
        self.default_card_types = default_card_types or ["family", "instrument_type", "instrument_variant"]
        self.product_sources = product_sources or {}

    @classmethod
    def from_release(cls, root: Path, index_root: Path, cfg: dict) -> "TextRetriever":
        corpus = read_jsonl(root / "retrieval_corpus.jsonl")
        bm25 = BM25Index.load(index_root / "bm25") if (index_root / "bm25/bm25.json").exists() else None
        rcfg, ecfg = cfg.get("retrieval") or {}, cfg.get("embedding") or {}
        dense = DenseIndex.load(index_root / "dense") if (index_root / "dense/meta.json").exists() else None
        emb = EmbeddingClient(ecfg) if ecfg.get("enabled") and dense is not None else None
        sources = {}
        pc = root / "product_cards.jsonl"
        if pc.exists():
            sources = {c["product_id"]: c["source_refs"] for c in read_jsonl(pc)}
        return cls(corpus, bm25, dense, emb, rcfg.get("backend", "bm25"), rcfg.get("deduplicate_by", "instrument_type"),
                   rcfg.get("default_card_types"), sources)

    def _scores(self, query: str) -> np.ndarray:
        b = self.bm25.scores(query)
        if self.backend == "bm25" or self.dense is None or self.embedder is None:
            return b
        d = self.dense.scores(self.embedder.embed([query])[0])
        if self.backend == "dense":
            return d
        rb, rd = np.argsort(np.argsort(-b)), np.argsort(np.argsort(-d))       # hybrid: reciprocal-rank fusion
        return 1.0 / (60 + rb) + 1.0 / (60 + rd)

    def _keep(self, d: dict, filters: dict) -> bool:
        types = filters.get("card_type", self.default_card_types)
        types = [types] if isinstance(types, str) else types
        if d["card_type"] not in types:
            return False
        for k in ("family_id", "instrument_type_id", "variant_id", "review_status"):
            if filters.get(k) is not None:
                want = filters[k] if isinstance(filters[k], (list, tuple, set)) else [filters[k]]
                if d.get(k) not in want:
                    return False
        if filters.get("manufacturer") and filters["manufacturer"] not in d.get("manufacturers", []):
            return False
        return True

    def search(self, query: str, top_k: int = 5, filters: dict | None = None) -> list[dict]:
        filters = dict(filters or {})
        s = self._scores(query)
        order = np.argsort(-s, kind="stable")
        out, seen = [], set()
        for i in order:
            if s[i] <= 0 and self.backend == "bm25":
                break
            d = self.docs[i]
            if not self._keep(d, filters):
                continue
            key = (d.get("instrument_type_id") or d["card_id"]) if self.dedup == "instrument_type" else \
                  (d.get("variant_id") or d["card_id"]) if self.dedup == "variant" else d["document_id"]
            if key in seen:
                continue
            seen.add(key)
            refs = []
            for p in d["product_ids"][:5]:
                refs += self.product_sources.get(p, [])[:2]
            out.append({"document_id": d["document_id"], "card_id": d["card_id"], "card_type": d["card_type"], "score": round(float(s[i]), 6),
                        "text": d["text"], "family_id": d.get("family_id"), "instrument_type_id": d.get("instrument_type_id"),
                        "variant_id": d.get("variant_id"), "product_ids": d["product_ids"], "reference_image_ids": d.get("reference_image_ids", []),
                        "source_refs": refs[:10]})
            if len(out) >= top_k:
                break
        return out
