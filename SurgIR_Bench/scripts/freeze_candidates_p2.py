#!/usr/bin/env python3
"""Multimodal retrieval study, phase 2: freeze the three candidate generators on the DEV split (no GT, no encoding).

  python scripts/freeze_candidates_p2.py            # -> retrieval/candidates_p2_dev_v2/{B0,B1,B2}/candidates.jsonl + manifest.json

  B0  R14            RRF(k=60) of R12b (SigLIP2 image, rotation) and R13 (SigLIP2 text, both views)     stage 3
  B1  R14-TopText    RRF(k=60) of R12b and the top-view channel of R13                                  phase 1 (exploratory)
  B2  R14-Name       RRF(k=60) of R12b and T1 (names, verified aliases, family only)                    phase 1 (exploratory)

Existing rankings are reused, never recomputed with an encoder. Each fused ranking is re-derived here from its two
source rankings with the R14 rule and must match the stored file; a mismatch stops the freeze. The manifest records,
from the stored run configurations (read-only): model and revision, text rules, image preprocessing, rotation, RRF
parameters, the KB v1 hash, input and output hashes and the commits that produced the inputs. B1 and B2 were kept after
looking at dev results: they are exploratory generators.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 utc_now, write_json, write_jsonl)

GENERATORS = {
    "B0": {"name": "R14", "visual": ("stage3", "R12b"), "text": ("stage3", "R13", None), "stored": ("stage3", "R14"),
           "origin": "stage 3 (pre-specified R14 condition)", "exploratory": False},
    "B1": {"name": "R14-TopText", "visual": ("stage3", "R12b"), "text": ("stage3", "R13", "top_text"), "stored": ("mg", "F-R13-top_text"),
           "origin": "phase 1, kept after dev results", "exploratory": True},
    "B2": {"name": "R14-Name", "visual": ("stage3", "R12b"), "text": ("mg", "T1", None), "stored": ("mg", "F-T1"),
           "origin": "phase 1, kept after dev results", "exploratory": True},
}


def _stage3():
    spec = importlib.util.spec_from_file_location("retrieval_stage3", Path(__file__).resolve().parent / "retrieval_stage3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage3-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--mg-dir", default="retrieval/mg_dev_v2")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root (KB v1 hash only)")
    ap.add_argument("--top-k", type=int, default=20, help="candidates kept per sample in addition to the full ranking")
    ap.add_argument("--out", default="retrieval/candidates_p2_dev_v2")
    a = ap.parse_args()
    dirs = {"stage3": resolve_path(a.stage3_dir), "mg": resolve_path(a.mg_dir)}
    rrf = _stage3().rrf
    out = resolve_path(a.out)
    kb_root = resolve_path(a.kb_root)
    if str(kb_root / "src") not in sys.path:
        sys.path.insert(0, str(kb_root / "src"))
    try:
        from surgir_kb.kb_v2.registry import kb_v1_hash
        kb1 = kb_v1_hash(kb_root / "data")
    except Exception as e:  # noqa: BLE001 - recorded, the freeze does not need the KB itself
        kb1 = {"error": f"{type(e).__name__}: {e}"}

    def load(where, variant):
        d = dirs[where] / variant
        return {r["sample_id"]: r for r in read_jsonl(d / "rankings.jsonl")}, read_json(d / "config.json"), d

    r12b, c12b, d12b = load("stage3", "R12b")
    r13cfg = read_json(dirs["stage3"] / "R13" / "config.json")
    split = c12b["inputs"]["sample_list"]
    if not str(split.get("name", "")).startswith("dev"):
        raise SystemExit(f"the source rankings belong to {split.get('name')!r}: only dev splits are frozen")
    ids = sorted(r12b)
    manifest = {"what": "phase-2 candidate generators (frozen; full 94-type rankings)", "created_at": utc_now(),
                "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "sample_list": split, "n_samples": len(ids),
                "ground_truth_read": False, "encoders_run": False, "kb_v1_hash": kb1, "top_k_kept": a.top_k,
                "shared": {"model": {k: c12b["encoder"].get(k) for k in ("encoder", "model_id", "model_revision", "model_path", "dtype", "dim")},
                           "image_preprocessing": c12b["encoder"].get("preprocess"), "image_size": c12b["encoder"].get("image_size"),
                           "rotation": {"angles": c12b["settings"]["rotation"]["angles"], "applied_to": "references, top-view channel only",
                                        "rotation_version": (c12b.get("reference_features") or {}).get("rotation_version")},
                           "visual_view_fusion": c12b["settings"]["fusion"],
                           "text_preprocess": r13cfg["encoder"].get("text_preprocess"), "text_max_length": r13cfg["encoder"].get("text_max_length"),
                           "text_aggregation": r13cfg["settings"]["text"]["aggregation"],
                           "type_text_version": r13cfg["text_knowledge"]["coverage"]["version"],
                           "fineg_kb": c12b["inputs"]["fineg_kb"], "type_space": c12b.get("type_space")},
                "generators": {}}
    for g, spec in GENERATORS.items():
        tr, tcfg, tdir = load(spec["text"][0], spec["text"][1])
        sr, scfg, sdir = load(*spec["stored"])
        ch = spec["text"][2]
        k = int((scfg.get("settings") or {}).get("r14", {}).get("k") or scfg["settings"]["fusion"]["k"])
        types = sorted(set(r12b[ids[0]]["ranking"]))
        mism = []
        rows = []
        for s in ids:
            text_rank = tr[s]["channels"][ch] if ch else tr[s]["ranking"]
            text_rank = text_rank[: tr[s].get("n_scored", len(text_rank))] if not ch else text_rank
            sc = rrf(r12b[s]["ranking"], text_rank, types, k)
            order = [t for _, t in sorted(zip(-sc, types))]
            if order != sr[s]["ranking"]:
                mism.append(s)
            rows.append({"sample_id": s, "generator": g, "ranking": sr[s]["ranking"], "scores": sr[s]["scores"], "top_k": sr[s]["ranking"][: a.top_k]})
        if mism:
            raise SystemExit(f"{g}: the stored ranking differs from RRF(R12b, {spec['text'][1]}{'/' + ch if ch else ''}) for {len(mism)} samples")
        d = out / g
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / "candidates.jsonl", rows)
        manifest["generators"][g] = {
            "name": spec["name"], "origin": spec["origin"], "exploratory": spec["exploratory"],
            "rule": f"RRF k={k}: R12b + {spec['text'][1]}" + (f" ({ch} channel)" if ch else ""),
            "text_rule": tcfg.get("spec") if spec["text"][0] == "mg" else {"variant": "R13", "templates": "type_text_v1", "views": ch or "topCam + sideView mean"},
            "inputs": {"visual": {"path": rel_to_bench(d12b / "rankings.jsonl"), "sha256": sha256_file(d12b / "rankings.jsonl"),
                                  "commit": (c12b.get("git") or {}).get("commit_sha")},
                       "text": {"path": rel_to_bench(tdir / "rankings.jsonl"), "sha256": sha256_file(tdir / "rankings.jsonl"),
                                "channel": ch, "commit": (tcfg.get("git") or {}).get("commit_sha")},
                       "stored_fusion": {"path": rel_to_bench(sdir / "rankings.jsonl"), "sha256": sha256_file(sdir / "rankings.jsonl"),
                                         "commit": (scfg.get("git") or {}).get("commit_sha")}},
            "rrf_k": k, "rederived_and_matched": True, "output": {"path": rel_to_bench(d / "candidates.jsonl"), "sha256": sha256_file(d / "candidates.jsonl")}}
        print(f"{g} {spec['name']}: {len(rows)} samples, RRF re-derived and matched -> {rel_to_bench(d / 'candidates.jsonl')}")
    write_json(out / "manifest.json", manifest)
    print(f"written: {rel_to_bench(out / 'manifest.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
