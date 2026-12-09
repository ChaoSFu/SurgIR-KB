"""HOSPI phase 3 inputs: label-free single-image question set of HOSPI G1, the matched UFG-SIC TopCam subset, frozen
candidate files for SurgIR-V (B11) and single-view FineG retrieval files for FineG-RAG (B10).

Ground-truth isolation:
* the HOSPI question set (questions.jsonl) holds only a label-free sample id and an alias path `<sample_id>.jpg`; the
  alias directory holds symbolic links to the original files, so no class name reaches a model, prompt or cache key;
* the alias map (sample id -> original relative path, sha256) is read only by the alias builder;
* evaluation-side files (G1 manifest, ground truth) are read only to define the frozen sample lists, never by inference.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..common import read_json, read_jsonl, sha256_file, sha256_text, utc_now, write_json, write_jsonl
from ..dataset.benchmark import images_digest

VERSION = "hospi_phase3_v1"
HOSPI_VIEW = "image"
BENCHMARK_ID = "hospi_g1_single_view"
QUESTION = "What surgical instrument is shown in the image? Identify its instrument family, instrument type, and specific variant."


def g1_rows(manifest_dir: Path, amendment: Path) -> list[dict]:
    """HOSPI G1 single-instrument images (the frozen primary set): G1 manifest minus amendment-1 exclusions."""
    drop = {x["sample_id"] for x in read_json(amendment)["excluded"]}
    return sorted((r for r in read_jsonl(Path(manifest_dir) / "hospi_g1.jsonl") if r["sample_id"] not in drop), key=lambda r: r["sample_id"])


def alias_name(sample_id: str) -> str:
    return f"{sample_id}.jpg"


def build_question_set(rows: list[dict], out_dir: Path, source: dict) -> dict:
    """questions.jsonl + benchmark_manifest.json + alias_map.jsonl of a single-image benchmark (label-free questions)."""
    out_dir = Path(out_dir)
    qs = [{"sample_id": r["sample_id"], "images": [{"view": HOSPI_VIEW, "path": alias_name(r["sample_id"]), "sha256": r["image_sha256"]}],
           "question": QUESTION} for r in rows]
    write_jsonl(out_dir / "questions.jsonl", qs)
    write_jsonl(out_dir / "alias_map.jsonl", [{"sample_id": r["sample_id"], "alias": alias_name(r["sample_id"]), "source_path": r["image_path"],
                                               "sha256": r["image_sha256"]} for r in rows])
    qsha = sha256_file(out_dir / "questions.jsonl")
    man = {"benchmark_id": BENCHMARK_ID, "benchmark_version": "1.0", "status": "frozen", "created_at": utc_now(), "builder": VERSION,
           "dataset": "HOSPI-Tools Dataset - DSLR (Zenodo 5895068), G1 single-instrument images", "views": [HOSPI_VIEW],
           "image_order": "one image per sample", "label_free": True,
           "dataset_root": "alias directory: <sample_id>.jpg -> original file (scripts/hospi_phase3_prepare.py aliases)",
           "images_digest": images_digest(qs), "n_images": len(qs),
           "ground_truth_version": {"label_free": True, "note": "no ground truth in this question set; scoring reads the frozen HOSPI manifests",
                                    "hospi_freeze_sha256": source.get("freeze_sha256")},
           "source": source, "files": {"questions.jsonl": {"sha256": qsha, "records": len(qs)},
                                       "alias_map.jsonl": {"sha256": sha256_file(out_dir / "alias_map.jsonl"), "records": len(qs)}},
           "content_hash": sha256_text(qsha + VERSION)}
    write_json(out_dir / "benchmark_manifest.json", man)
    return man


def make_aliases(alias_map: Path, dataset_root: Path, alias_dir: Path, check_sha: bool = True) -> dict:
    """Symbolic links <sample_id>.jpg -> the original image (idempotent); every target is checked against its sha256."""
    alias_dir = Path(alias_dir)
    alias_dir.mkdir(parents=True, exist_ok=True)
    made, bad = 0, []
    for r in read_jsonl(alias_map):
        src = Path(dataset_root).resolve() / r["source_path"]
        if check_sha and (not src.is_file() or sha256_file(src) != r["sha256"]):
            bad.append(r["sample_id"])
            continue
        link = alias_dir / r["alias"]
        if link.is_symlink() or link.exists():
            if link.resolve() == src.resolve():
                continue
            link.unlink()
        os.symlink(src, link)
        made += 1
    if bad:
        raise SystemExit(f"{len(bad)} HOSPI images missing or changed under {dataset_root} (e.g. {bad[:3]})")
    return {"links_created": made, "alias_dir": str(alias_dir)}


def sample_list(path: Path, name: str, ids: list[str], **extra) -> dict:
    d = {"name": name, "created_at": utc_now(), "n": len(ids), "sample_ids": list(ids), **extra}
    write_json(Path(path), d)
    return d


def write_candidates(out_root: Path, generator: str, name: str, rule: str, rankings: dict[str, list[str]], ids: list[str],
                     sample_list_info: dict, protocol: dict, source: dict) -> dict:
    """Frozen candidate file in the format CandidateRecMethod reads (full ranking; the method uses the first top_k)."""
    out_root = Path(out_root)
    rows = [{"sample_id": s, "generator": generator, "ranking": rankings[s], "top_k": rankings[s][:20]} for s in ids]
    write_jsonl(out_root / generator / "candidates.jsonl", rows)
    man = {"created_at": utc_now(), "what": "frozen candidate generator outputs (full 94-type rankings, reused unchanged)", "builder": VERSION,
           "sample_list": sample_list_info, "protocol": protocol, "ground_truth_read": False,
           "shared": {"what": "phase-3 single-view candidates (no class name or ground truth in this file)"},
           "generators": {generator: {"name": name, "rule": rule, "source": source, "exploratory": False,
                                      "origin": f"frozen ranking reused unchanged ({source['path']})",
                                      "output": {"path": f"{generator}/candidates.jsonl", "sha256": sha256_file(out_root / generator / "candidates.jsonl")}}}}
    write_json(out_root / "manifest.json", man)
    return man


def single_view_fineg(vectors: np.ndarray, ids: list[str], kb, top_n: int = 20) -> list[dict]:
    """FineG-RAG retrieval (retrieval/visual.py rule) for one query view: the 'top_only' fusion on that view."""
    from ..retrieval.visual import retrieve
    return retrieve({"topCam": vectors, "sideView": vectors}, kb, "top_only", top_n)


def write_fineg(out: Path, ids: list[str], res: list[dict], kb, bench_manifest: dict, source: dict, protocol: dict | None) -> dict:
    from ..retrieval.visual import write_retrieval
    m = write_retrieval(Path(out), ids, res, kb, bench_manifest, "top_only", len(res[0]["images"]) if res else 20)
    m.update(method="FineG-RAG image-to-image retrieval (Eq. 1), one query view (fusion top_only)", query_source=source,
             protocol=protocol, phase3_builder=VERSION, sample_list={"name": source.get("sample_list"), "n": len(ids)})
    write_json(Path(out) / "retrieval_manifest.json", m)
    return m
