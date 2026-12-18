"""Text encoders and the three semantic matching scores of Phase 12 (V2K); every rule is frozen in configs/phase12v2k.yaml.

S01  query text <-> candidate knowledge text (cosine).
S02  part by part (overall / working_end / joint / shank / handle), equal-weight mean over the comparable parts: parts the
     query describes and at least two candidates have knowledge for. A candidate is scored on the comparable parts it has
     knowledge for; a candidate with none gets the median of the scored candidates (no deletion, no penalty). Fewer than two
     scored candidates -> no semantic signal (keep the first-stage order).
S03  candidate-difference-aware structured support. For every (part, attribute) the query observed definitively (no conflict):
     d = share of candidate pairs with disjoint documented value sets among the candidates documented for it (>= 2 needed);
     support(c) = level weight of c's documented value equal to the observation (type 1, variant 0.5), else 0 (never
     negative: typical / variant knowledge supports, it never excludes). S03(c) = sum of d * support(c).
"""
from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

from . import vocab as V

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tsha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TextEncoder:
    """Cached text embeddings. kind: siglip2 (frozen R13 text tower, lower-cased, 64 tokens) | bge (BAAI/bge-base-en-v1.5, CLS,
    L2-normalised, 512 tokens; queries carry the bge retrieval prefix) | mock (deterministic hashing, tests only)."""

    def __init__(self, kind: str, cfg: dict, cache_dir: Path | None = None):
        self.kind, self.cfg, self.cache = kind, cfg, {}
        self.cache_file = Path(cache_dir) / f"text_emb_{kind}.npz" if cache_dir else None
        if self.cache_file and self.cache_file.exists():
            z = np.load(self.cache_file, allow_pickle=False)
            self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))
        self._model = None

    def identity(self) -> dict:
        return {"kind": self.kind, **{k: v for k, v in self.cfg.items() if k not in ("device", "model_path")}}

    def _load(self):
        if self._model is not None or self.kind == "mock":
            return
        if self.kind == "siglip2":
            from ..retrieval.encoders import make_encoder
            self._model = make_encoder("siglip2", self.cfg).load()
        elif self.kind == "bge":
            import torch
            from transformers import AutoModel, AutoTokenizer
            p = self.cfg["model_path"]
            self._tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
            self._model = AutoModel.from_pretrained(p, local_files_only=True).eval()
            self._torch = torch
        else:
            raise ValueError(self.kind)

    def _raw(self, texts: list[str]) -> np.ndarray:
        if self.kind == "mock":
            out = []
            for t in texts:
                h = np.frombuffer(hashlib.sha256(t.encode()).digest() * 8, dtype=np.uint8)[:64].astype(np.float32) - 127.5
                words = set(t.lower().replace(";", " ").replace(":", " ").split())
                v = np.zeros(64, dtype=np.float32)
                for w in words:
                    v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
                v = v + 0.01 * h / 128
                out.append(v / (np.linalg.norm(v) or 1))
            return np.stack(out)
        self._load()
        if self.kind == "siglip2":
            return np.asarray(self._model.encode_texts([t.lower() for t in texts]), dtype=np.float32)
        vs = []
        for i in range(0, len(texts), 32):
            b = self._tok(texts[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt")
            with self._torch.no_grad():
                h = self._model(**b).last_hidden_state[:, 0]
            h = self._torch.nn.functional.normalize(h, dim=-1)
            vs.append(h.numpy().astype(np.float32))
        return np.concatenate(vs)

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        tx = [(BGE_QUERY_PREFIX + t if (query and self.kind == "bge") else t) for t in texts]
        keys = [tsha(t) for t in tx]
        miss = sorted({k: t for k, t in zip(keys, tx) if k not in self.cache}.items())
        if miss:
            vecs = self._raw([t for _, t in miss])
            for (k, _), v in zip(miss, vecs):
                self.cache[k] = v
        return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 1), dtype=np.float32)

    def save(self) -> None:
        if self.cache_file and self.cache:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            ks = sorted(self.cache)
            np.savez(self.cache_file, keys=np.array(ks), vecs=np.stack([self.cache[k] for k in ks]))


def cos(enc: TextEncoder, q: str, docs: list[str]) -> list[float | None]:
    if not q:
        return [None] * len(docs)
    qv = enc.encode([q], query=True)[0]
    idx = [i for i, d in enumerate(docs) if d]
    out: list[float | None] = [None] * len(docs)
    if idx:
        dv = enc.encode([docs[i] for i in idx])
        for i, s in zip(idx, (dv @ qv).tolist()):
            out[i] = float(s)
    return out


def s01(enc: TextEncoder, qtext: str, cand_texts: list[str]) -> dict:
    sc = cos(enc, qtext, cand_texts)
    return {"scores": sc, "signal": sum(s is not None for s in sc) >= 2}


def s02(enc: TextEncoder, qparts: dict, cand_parts: list[dict]) -> dict:
    comparable = [p for p in V.PARTS if qparts.get(p) and sum(bool(c.get(p)) for c in cand_parts) >= 2]
    per = {p: cos(enc, qparts[p], [c.get(p, "") for c in cand_parts]) for p in comparable}
    raw = []
    for i in range(len(cand_parts)):
        v = [per[p][i] for p in comparable if per[p][i] is not None]
        raw.append(float(np.mean(v)) if v else None)
    scored = [s for s in raw if s is not None]
    signal = len(scored) >= 2
    fill = float(np.median(scored)) if scored else None
    return {"scores": [s if s is not None else fill for s in raw], "raw": raw, "per_part": per, "comparable_parts": comparable, "signal": signal}


def s03(observed: dict, cand_struct: list[dict]) -> dict:
    """observed: {(part, attr): value}; cand_struct: per candidate {(part, attr): {value: weight}}."""
    scores = [0.0] * len(cand_struct)
    used = []
    for key, val in sorted(observed.items()):
        doc = [i for i, c in enumerate(cand_struct) if c.get(key)]
        if len(doc) < 2:
            continue
        pairs = list(combinations(doc, 2))
        d = sum(not (set(cand_struct[i][key]) & set(cand_struct[j][key])) for i, j in pairs) / len(pairs)
        if d <= 0:
            continue
        sup = [cand_struct[i].get(key, {}).get(val, 0.0) for i in range(len(cand_struct))]
        for i, s in enumerate(sup):
            scores[i] += d * s
        used.append({"attribute": f"{key[0]}.{key[1]}", "observed": val, "discriminability": round(d, 4),
                     "support": [round(s, 2) for s in sup], "documented": len(doc)})
    return {"scores": scores, "evidence": used, "signal": any(u["discriminability"] > 0 for u in used)}
