#!/usr/bin/env python3
"""Phase 10B.6 step 3 preparation (GT-free; no Qwen call): the grounding manifest of all 373 FineG KB v1 references, in KB
order with opaque ids F000..F372 (paths and sha256 only), and which of them already have a cached amendment-1 response.

  python scripts/phase10b6_reference_manifest.py
  -> retrieval/phase10b6_dev_v2/grounding_refs/{reference_manifest.json, reference_index.json}

Step 3 runs only because the frozen reference gate (protocol section 1.6) passed in step 2. The server runs the unchanged
run_phase10b4_grounding.py with this manifest and the 10B.4 shared call cache (resumable); the cache key is the same as in
the runner (sent-image id, prompt sha256, model fingerprint, decoding; non-square images are letterboxed to 1000 x 1000).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402

OUT = "retrieval/phase10b6_dev_v2/grounding_refs"


def entries(reps: list[dict], root: Path) -> list[dict]:
    """Manifest rows in KB order (opaque ids; root 'fineg' as in the 10B.4 pilot manifest)."""
    out = []
    for n, r in enumerate(reps):
        p = root / r["file"]
        with Image.open(p) as im:
            W, H = im.size
        out.append({"id": f"F{n:03d}", "kind": "reference", "root": "fineg", "rel_path": r["file"], "sha256": sha256_file(p), "size": [W, H]})
    return out


def sent_id(e: dict) -> str:
    """Sent-image id of run_phase10b4_grounding.py: the file sha256 for 1000 x 1000 images, else the letterboxed id."""
    return e["sha256"] if e["size"] == [GR.NORM_SIDE, GR.NORM_SIDE] else GR.sha(f"{e['sha256']}|{GR.NORM_ID}")


def main() -> int:
    from surgir_bench.retrieval import frozen_r14 as F
    RG = __import__("run_phase10b4_grounding")
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    rows = entries(fkb.reps, fkb.root)
    fp = read_json(resolve_path("retrieval/phase10b6_dev_v2/grounding/pilot.json"))["fingerprint"]   # the step-2 run (= 10B.4 A1 fingerprint)
    cdir = resolve_path(RG.SHARED_CACHE)
    pilot = {e["sha256"]: e["id"] for e in read_json(resolve_path("retrieval/phase10b4_dev_v2/pilot/manifest.json"))["images"] if e["kind"] == "reference"}
    idx = []
    for e in rows:
        key = GR.cache_key(sent_id(e), GR.GENERIC_PROMPT, fp, RG.FROZEN_GEN)
        idx.append({**e, "pilot_id": pilot.get(e["sha256"]), "cached_a1_response": (cdir / key[:2] / f"{key}.json").exists()})
    d = resolve_path(OUT)
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "reference_manifest.json", {"created_at": utc_now(), "sample": "all 373 FineG KB v1 references (opaque ids F000..F372, KB order)",
                                               "images": rows, "ground_truth_read": False})
    write_json(d / "reference_index.json", {"images": idx})
    cached = sum(x["cached_a1_response"] for x in idx)
    print({"references": len(rows), "cached": cached, "to_infer": len(rows) - cached,
           "pilot_references_cached": sum(1 for x in idx if x["pilot_id"] and x["cached_a1_response"]),
           "square_1000": sum(e["size"] == [1000, 1000] for e in rows), "manifest_sha256": sha256_file(d / "reference_manifest.json")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
