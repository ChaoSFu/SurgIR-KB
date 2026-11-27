"""FineG-RAG fine-grained knowledge retrieval (Sec. III-C, Eq. 1): image-to-image cosine similarity between
the query views and the representative images of the FineG-RAG knowledge database.

* encoder: the frozen SurgIR-KB DINOv2 encoder with the KB's own preprocessing (surgir_kb.vision.embed),
  so query and reference vectors live in the same space (checked against the KB manifest);
* dual-view queries: s_k = fuse(sim(E(top), E(x_k)), sim(E(side), E(x_k))), fuse = mean (default) | max |
  top_only | side_only (the paper has a single query image);
* inference-side only: reads questions.jsonl (image paths) - never ground truth; query vectors and
  retrieval results are written to the retrieval folder, never into SurgIR-KB.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common import read_json, read_jsonl, sha256_file, sha256_text, utc_now, write_json, write_jsonl

FUSIONS = ("mean", "max", "top_only", "side_only")
RETRIEVER_VERSION = "fineg_retriever_v1"


@dataclass
class FineGKB:
    root: Path
    manifest: dict
    reps: list[dict]
    vectors: np.ndarray
    descriptions: dict[str, dict]


def load_fineg_kb(root: Path) -> FineGKB:
    m = read_json(root / "fineg_kb_manifest.json")
    for n, h in m["files"].items():
        if sha256_file(root / n) != h:
            raise RuntimeError(f"FineG knowledge database file {n} does not match its manifest - rebuild or re-copy it")
    reps = read_jsonl(root / "representatives.jsonl")
    vecs = np.load(root / "vectors.npy").astype(np.float32)
    descs = {d["type_id"]: d for d in read_jsonl(root / "descriptions.jsonl")}
    return FineGKB(root, m, reps, vecs, descs)


def kb_encoder(kb_root: Path, expected: dict, device: str | None = None):
    """The SurgIR-KB DINOv2 encoder (torch imported lazily). Refuses an encoder that differs from the one
    the knowledge database vectors were computed with."""
    src = str(kb_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from surgir_kb.vision.embed import Encoder, combine, vision_config
    vcfg = dict(vision_config())
    for k in ("model_id", "revision", "image_size", "preprocess_version", "feature"):
        if expected.get(k) is not None and vcfg.get(k) != expected[k]:
            raise RuntimeError(f"encoder mismatch for {k}: KB vision.yaml {vcfg.get(k)!r} != FineG KB {expected[k]!r}")
    if device:
        vcfg["device"] = device
    return Encoder(vcfg), combine, vcfg


def encode_queries(questions: list[dict], dataset_root: Path, encoder, combine, batch: int = 16) -> dict[str, np.ndarray]:
    from PIL import Image
    out = {}
    for view in ("topCam", "sideView"):
        vecs = []
        for i in range(0, len(questions), batch):
            ims = []
            for q in questions[i:i + batch]:
                path = dataset_root / next(im["path"] for im in q["images"] if im["view"] == view)
                with Image.open(path) as im:
                    im.load()
                    ims.append(im.copy())
            cls, patch = encoder.encode(ims)
            vecs.append(combine(cls, patch))
            print(f"  encoded {view} {min(i + batch, len(questions))}/{len(questions)}", flush=True)
        out[view] = np.concatenate(vecs).astype(np.float32)
    return out


def fuse(s_top: np.ndarray, s_side: np.ndarray, fusion: str) -> np.ndarray:
    if fusion == "mean":
        return (s_top + s_side) / 2.0
    if fusion == "max":
        return np.maximum(s_top, s_side)
    if fusion == "top_only":
        return s_top
    if fusion == "side_only":
        return s_side
    raise ValueError(f"fusion must be one of {FUSIONS}")


def retrieve(qv: dict[str, np.ndarray], kb: FineGKB, fusion: str, top_n: int = 20) -> list[dict]:
    S_top, S_side = qv["topCam"] @ kb.vectors.T, qv["sideView"] @ kb.vectors.T
    S = fuse(S_top, S_side, fusion)
    out = []
    for i in range(S.shape[0]):
        order = np.argsort(-S[i], kind="stable")
        imgs = [{"rank": r + 1, "image_id": kb.reps[j]["image_id"], "type_id": kb.reps[j]["type_id"], "score": round(float(S[i, j]), 6),
                 "score_top": round(float(S_top[i, j]), 6), "score_side": round(float(S_side[i, j]), 6)} for r, j in enumerate(order[:top_n])]
        best = {}
        for j in order:                                         # type score = best representative image of that type
            t = kb.reps[j]["type_id"]
            if t not in best:
                best[t] = float(S[i, j])
        types = [{"rank": r + 1, "type_id": t, "score": round(s, 6)} for r, (t, s) in enumerate(list(best.items())[:10])]
        out.append({"images": imgs, "types": types})
    return out


def run_retrieval(questions: list[dict], manifest_bench: dict, dataset_root: Path, kb: FineGKB, kb_root: Path, out: Path,
                  fusion: str = "mean", top_n: int = 20, device: str | None = None, batch: int = 16,
                  query_vectors_from: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if query_vectors_from is not None and not (out / "query_vectors.npz").exists():
        import shutil
        shutil.copy2(query_vectors_from, out / "query_vectors.npz")      # validated below exactly like an own cache
    qhash = manifest_bench["files"]["questions.jsonl"]["sha256"]
    ids = [q["sample_id"] for q in questions]
    cache = out / "query_vectors.npz"
    qv = None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["questions_sha256"]) == qhash and str(z["encoder"]) == json.dumps(kb.manifest["encoder"], sort_keys=True) \
                and list(z["sample_ids"]) == ids:
            qv = {"topCam": z["topCam"], "sideView": z["sideView"]}
            print("query vectors: reused cache")
    if qv is None:
        encoder, combine, _ = kb_encoder(kb_root, kb.manifest["encoder"], device)
        qv = encode_queries(questions, dataset_root, encoder, combine, batch)
        np.savez(cache, topCam=qv["topCam"], sideView=qv["sideView"], sample_ids=np.array(ids),
                 questions_sha256=np.array(qhash), encoder=np.array(json.dumps(kb.manifest["encoder"], sort_keys=True)))
    return write_retrieval(out, ids, retrieve(qv, kb, fusion, top_n), kb, manifest_bench, fusion, top_n)


def write_retrieval(out: Path, ids: list[str], res: list[dict], kb: FineGKB, manifest_bench: dict, fusion: str, top_n: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    qhash = manifest_bench["files"]["questions.jsonl"]["sha256"]
    rows = [{"sample_id": sid, "fusion": fusion, **r} for sid, r in zip(ids, res)]
    write_jsonl(out / "retrieval.jsonl", rows)
    import platform
    from ..common import package_versions
    m = {"retrieval_id": out.name, "retriever_version": RETRIEVER_VERSION, "created_at": utc_now(),
         "method": "FineG-RAG image-to-image retrieval (Eq. 1), dual-view fusion", "fusion": fusion, "top_n_stored": top_n,
         "fineg_kb": {"fineg_kb_id": kb.manifest["fineg_kb_id"], "content_hash": kb.manifest["content_hash"],
                      "visual_hash": visual_hash(kb)},
         "encoder": kb.manifest["encoder"], "benchmark": {"benchmark_version": manifest_bench["benchmark_version"],
                                                          "questions_sha256": qhash, "content_hash": manifest_bench["content_hash"]},
         "n_samples": len(rows), "runtime": {"python": platform.python_version(), **package_versions(["torch", "transformers"])},
         "files": {"retrieval.jsonl": sha256_file(out / "retrieval.jsonl")}}
    m["content_hash"] = sha256_text(m["files"]["retrieval.jsonl"] + kb.manifest["content_hash"])
    write_json(out / "retrieval_manifest.json", m)
    return m


def visual_hash(kb: FineGKB) -> str:
    """Hash of what retrieval depends on (representative images + vectors) - descriptions do not change retrieval."""
    return kb.manifest.get("visual_hash") or sha256_text(kb.manifest["files"]["representatives.jsonl"] + kb.manifest["files"]["vectors.npy"])


def load_retrieval(root: Path, fineg_kb: FineGKB, questions_sha256: str) -> tuple[dict, dict[str, dict]]:
    m = read_json(root / "retrieval_manifest.json")
    if sha256_file(root / "retrieval.jsonl") != m["files"]["retrieval.jsonl"]:
        raise RuntimeError("retrieval.jsonl does not match its manifest")
    same_kb = m["fineg_kb"]["content_hash"] == fineg_kb.manifest["content_hash"]
    same_visual = m["fineg_kb"].get("visual_hash") is not None and m["fineg_kb"]["visual_hash"] == visual_hash(fineg_kb)
    if not (same_kb or same_visual):
        raise RuntimeError("retrieval results were computed against a different FineG knowledge database (different representative images)")
    if m["benchmark"]["questions_sha256"] != questions_sha256:
        raise RuntimeError("retrieval results were computed for a different benchmark version")
    return m, {r["sample_id"]: r for r in read_jsonl(root / "retrieval.jsonl")}
