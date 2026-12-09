"""Inference-side benchmark access: questions.jsonl + benchmark_manifest.json ONLY.

This module must never read ground_truth.jsonl or ufg_sic_dual_view_qa.jsonl (they contain answers).
Image paths are used solely to load pixels locally; they are never passed to a model.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from ..common import read_json, read_jsonl, sha256_file

FORBIDDEN_FILES = ("ground_truth.jsonl", "ufg_sic_dual_view_qa.jsonl")


class BenchmarkIntegrityError(RuntimeError):
    pass


def load_questions(benchmark_root: Path) -> tuple[list[dict], dict]:
    """Load questions + manifest and check the questions file against the frozen manifest hash."""
    mpath, qpath = benchmark_root / "benchmark_manifest.json", benchmark_root / "questions.jsonl"
    for p in (mpath, qpath):
        if not p.exists():
            raise FileNotFoundError(f"benchmark file missing: {p} (build it with scripts/prepare_dataset.py "
                                    f"or copy the frozen benchmark/ directory to this machine)")
    manifest = read_json(mpath)
    got = sha256_file(qpath)
    want = manifest["files"]["questions.jsonl"]["sha256"]
    if got != want:
        raise BenchmarkIntegrityError(f"questions.jsonl sha256 {got[:12]} != manifest {want[:12]} - the benchmark "
                                      f"was modified or belongs to another version; refusing to run")
    qs = read_jsonl(qpath)
    ids = [q["sample_id"] for q in qs]
    if len(ids) != len(set(ids)):
        raise BenchmarkIntegrityError("duplicate sample_id in questions.jsonl")
    return qs, manifest


def verify_images(questions: list[dict], dataset_root: Path, views: tuple[str, ...] = ("topCam", "sideView")) -> dict:
    """Existence + SHA-256 of every image the selected questions reference; every question must list exactly the
    benchmark's views in order (UFG-SIC: topCam, sideView; a single-view benchmark declares its one view)."""
    missing, mismatched = [], []
    for q in questions:
        for im in q["images"]:
            p = dataset_root / im["path"]
            if not p.is_file():
                missing.append(im["path"])
            elif im.get("sha256") and sha256_file(p) != im["sha256"]:
                mismatched.append(im["path"])
    views_ok = all([im["view"] for im in q["images"]] == list(views) for q in questions)
    return {"checked_images": sum(len(q["images"]) for q in questions), "missing": missing, "hash_mismatch": mismatched,
            "view_order_ok": views_ok, "ok": not missing and not mismatched and views_ok}


def class_folder(q: dict) -> tuple[str, str]:
    """(tray_dir, class folder) from the image path - used only for sample filtering, never for prompting."""
    parts = q["images"][0]["path"].split("/")
    return parts[0], parts[1]


def tray_of(q: dict) -> str:
    return q["sample_id"].split("_")[1]


def select(questions: list[dict], sample_ids: list[str] | None = None, trays: list[str] | None = None,
           class_names: list[str] | None = None, limit: int | None = None, seed: int = 42) -> list[dict]:
    """Deterministic selection. With --limit, samples are drawn by seeded round-robin across trays and
    class folders (one sample per class folder before any second one), so a 30-sample subset spans
    the trays and many instrument classes, and every model gets exactly the same subset. Limited
    subsets never contain two samples with byte-identical image pairs (major/minor copies)."""
    qs = sorted(questions, key=lambda q: q["sample_id"])
    if sample_ids:
        want = set(sample_ids)
        unknown = want - {q["sample_id"] for q in qs}
        if unknown:
            raise KeyError(f"unknown sample_id(s): {sorted(unknown)[:10]}")
        qs = [q for q in qs if q["sample_id"] in want]
    if trays:
        qs = [q for q in qs if tray_of(q) in set(trays)]
    if class_names:
        names = {c.casefold() for c in class_names}
        qs = [q for q in qs if class_folder(q)[1].casefold() in names]
    if limit is None:
        return qs
    seen, uniq = set(), []
    for q in qs:                                   # limited subsets skip byte-identical duplicate pairs
        key = tuple(im.get("sha256") or im["path"] for im in q["images"])
        if key not in seen:
            seen.add(key)
            uniq.append(q)
    qs = uniq
    if limit >= len(qs):
        return qs
    rng = random.Random(seed)
    by_tray: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for q in qs:
        by_tray[tray_of(q)][class_folder(q)[1]].append(q)
    queues = {}
    for t in sorted(by_tray):
        folders = sorted(by_tray[t])
        rng.shuffle(folders)
        for f in folders:
            rng.shuffle(by_tray[t][f])
        # interleave folders: round r takes the r-th sample of every folder
        depth = max(len(v) for v in by_tray[t].values())
        queues[t] = [by_tray[t][f][r] for r in range(depth) for f in folders if r < len(by_tray[t][f])]
    out, i = [], 0
    trays_order = sorted(queues)
    while len(out) < limit:
        t = trays_order[i % len(trays_order)]
        if queues[t]:
            out.append(queues[t].pop(0))
        i += 1
        if all(not v for v in queues.values()):
            break
    return sorted(out, key=lambda q: q["sample_id"])
