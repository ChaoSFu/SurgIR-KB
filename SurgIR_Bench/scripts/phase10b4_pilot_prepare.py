#!/usr/bin/env python3
"""Phase 10B.4 pilot preparation on the Mac (GT-free; no Qwen): the 60-image pilot manifest (the Phase 10B.3 review sample,
seed 0: 30 TopCam queries + 30 references) and the historical localizations G00 (R03 + PCA) and G01 (fgp_v2 + PCA).

  python scripts/phase10b4_pilot_prepare.py     # -> retrieval/phase10b4_dev_v2/pilot/{manifest.json, historical.json}

Boxes of G00 / G01: instrument = bounding box of the foreground mask; END_A / CENTER / END_B = bounding box of the mask pixels
inside the fixed PCA intervals; working end / handle from the Phase 10B.3 two-template SigLIP2 roles (ambiguous -> no box).
Image ids are opaque (Q01..Q30, R01..R30); no class, candidate or recognition result is stored.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import read_json, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import parts as PT  # noqa: E402
from surgir_bench.local_visual_matching import foreground_patches as FP  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching.localization import generic_foreground as GF  # noqa: E402

RUN = __import__("run_phase10b3")


def sample() -> tuple[list[int], list[int]]:
    """Exactly the Phase 10B.3 review sample (phase10b3_html.review): one generator, queries first."""
    rng = np.random.default_rng(0)
    qs = sorted(rng.choice(94, 30, replace=False).tolist())
    rs = sorted(rng.choice(373, 30, replace=False).tolist())
    return qs, rs


def boxes_from_mask(mask, sx: float, sy: float, pc: dict) -> dict:
    ax = PT.pca_axis(mask, sx, sy, int(pc["min_mask_pixels"]), float(pc["max_minor_major_eigen_ratio"]))
    out = {"axis": ax, "instrument": None, "END_A": None, "CENTER": None, "END_B": None}
    if mask is None or not mask.any():
        return out
    P = PT.mask_points(mask, sx, sy)
    out["instrument"] = [round(float(P[:, 0].min()), 2), round(float(P[:, 1].min()), 2), round(float(P[:, 0].max()), 2), round(float(P[:, 1].max()), 2)]
    if ax["status"] != "OK":
        return out
    t = (P - np.array(ax["c"])) @ np.array(ax["u"])
    L = ax["t_max"] - ax["t_min"]
    for r, (a, b) in pc["intervals"].items():
        if r == "FULL":
            continue
        sel = P[(t >= ax["t_min"] + a * L) & (t <= ax["t_min"] + b * L)]
        if len(sel):
            out[r] = [round(float(sel[:, 0].min()), 2), round(float(sel[:, 1].min()), 2), round(float(sel[:, 0].max()), 2), round(float(sel[:, 1].max()), 2)]
    return out


def main() -> int:
    class A:
        benchmark_root = os.environ.get("SURGIR_BENCHMARK_ROOT", "benchmark")
        dataset_root = os.environ.get("SURGIR_DATASET_ROOT", "FGVC12_CVPR2025_Datasets")
        kb_root = os.environ.get("SURGIR_KB_ROOT", "..")
    c = RUN.Ctx(A)
    pc = c.cfg["parts"]
    gcfg = RUN.load_yaml(RUN.resolve_path(c.cfg["localization_config"]))["localization"]["R03"]
    e, pe = c.encoder()
    tl = {k: e.encode_texts([v["working_end"], v["handle"]]) for k, v in pc["roles"].items()}
    templates = {k: (v[0], v[1]) for k, v in tl.items()}
    fkb = c.assets["fkb"]
    qs, rs = sample()
    images, hist = [], {}
    q10b3 = read_json(c.out / "parts" / "query_parts.json")

    def describe(im, mask, sx, sy, status_note=None) -> dict:
        b = boxes_from_mask(mask, sx, sy, pc)
        role = {"status": "NO_AXIS", "working_end": None}
        if b["axis"]["status"] == "OK":
            prop = RUN.propose(im, mask, sx, sy, pc)
            cr = RUN.crops_of(im, prop, "axial", ("END_A", "END_B"))
            f = pe.encode([cr["END_A"], cr["END_B"]])["pooled"]
            role = PT.roles(f[0], f[1], templates)
            b["axial_regions"], b["fill"] = prop["axial_regions"], prop["fill"]
        we = role.get("working_end")
        b.update(role=role, working_end=b.get(we) if we else None, handle=b.get("END_B" if we == "END_A" else "END_A") if we else None,
                 joint=b.get("CENTER"), note=status_note)
        b["axis"] = {k: v for k, v in b["axis"].items() if k in ("status", "reason", "eig_ratio", "c", "u", "t_min", "t_max")}
        return b

    for n, j in enumerate(qs, 1):
        meta = c.timgs[j]
        im = IN.load_query_image(c.data_root, meta)
        iid = f"Q{n:02d}"
        images.append({"id": iid, "kind": "query", "root": "dataset", "rel_path": meta["path"], "sha256": meta["sha256"], "size": list(im.size)})
        r03, m0, sx, sy = RUN.r03_mask(im, gcfg)
        g00 = describe(im, m0, sx, sy, None if m0 is not None else r03["status"])
        g00["regression_role_equals_10B3"] = g00["role"].get("working_end") == q10b3[j]["role"].get("working_end")
        m1 = FP.query_mask(im, "topCam")
        g01 = describe(im, m1 if m1.any() else None, 1.0, 1.0, None if m1.any() else "empty_mask")
        hist[iid] = {"G00": g00, "G01": g01}
    for n, i in enumerate(rs, 1):
        r = c.reps[i]
        im = IN.load_reference(fkb, r).convert("RGB")
        iid = f"R{n:02d}"
        p = fkb.root / r["file"]
        images.append({"id": iid, "kind": "reference", "root": "fineg", "rel_path": r["file"], "sha256": sha256_file(p), "size": list(im.size),
                       "modality": r.get("modality")})
        rgb, sx, sy = GF.work_image(im, gcfg["work_max_side"])
        m0, _ = GF.foreground_mask(rgb, gcfg)
        g00 = describe(im, m0 if m0.any() else None, sx, sy, None if m0.any() else "empty_mask")
        m1 = FP.reference_mask(im, r.get("modality"))
        g01 = describe(im, m1 if m1.any() else None, 1.0, 1.0, None if m1.any() else "empty_mask")
        hist[iid] = {"G00": g00, "G01": g01}
    d = c.out.parent / "phase10b4_dev_v2" / "pilot"
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "manifest.json", {"created_at": utc_now(), "sample": "Phase 10B.3 review sample, numpy default_rng(0): 30 of 94 TopCam, 30 of 373 references",
                                     "query_indices": qs, "reference_indices": rs, "images": images, "ground_truth_read": False})
    write_json(d / "historical.json", {"created_at": utc_now(), "methods": {"G00": "R03 + PCA", "G01": "fgp_v2 + PCA"}, "images": hist,
                                       "ground_truth_read": False})
    reg = [h["G00"]["regression_role_equals_10B3"] for k, h in hist.items() if k.startswith("Q")]
    print(d, len(images), "images; G00 query roles equal to 10B.3:", sum(reg), "/", len(reg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
