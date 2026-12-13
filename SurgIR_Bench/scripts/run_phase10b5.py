#!/usr/bin/env python3
"""Phase 10B.5 Stage 1 inference side (docs/phase10b5_protocol.md). Never reads class GT; no Qwen call; no SideView pixel.

  python scripts/run_phase10b5.py boxes     # per pilot image and arm: the box in original pixels (or why there is none)
  python scripts/run_phase10b5.py encode    # crops -> frozen SigLIP2 pooled features; per query x Top-10 type: type scores per arm
  python scripts/run_phase10b5.py locdiag   # localization quality diagnosis against the human-reviewed boxes (no class GT)

Reference grouping uses KB metadata only (the KB type a reference image belongs to), as in Phase 10B.3.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402

CONFIG = "configs/phase10b5.yaml"
BOX_ARMS = ("V00", "V01", "V02", "V03", "V04", "V05")
COMBOS = {"V06": ("V01", "V03"), "V07": ("V01", "V05")}
ARMS = BOX_ARMS + tuple(COMBOS)
PARTS = ("instrument", "working_end", "handle")


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def clean_box(b, W: int, H: int) -> tuple[list[int] | None, str | None]:
    """Round outwards to integer pixels, clip to the image; None if missing or empty after clipping."""
    if b is None:
        return None, "missing"
    if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
        return None, "malformed"
    x0, y0 = max(0, math.floor(b[0])), max(0, math.floor(b[1]))
    x1, y1 = min(W, math.ceil(b[2])), min(H, math.ceil(b[3]))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None, "empty_after_clip"
    return [int(x0), int(y0), int(x1), int(y1)], None


def type_score(q: np.ndarray | None, R: np.ndarray | None) -> float | None:
    """Max cosine of one L2-normalised query vector over the reference vectors (all eligible references x angles)."""
    if q is None or R is None or len(R) == 0:
        return None
    return float((R @ q).max())


def combine(a: float | None, b: float | None) -> float | None:
    """Frozen equal-weight combination of two raw cosine type scores (no normalisation, no weight search)."""
    return None if a is None or b is None else 0.5 * a + 0.5 * b


def area(b) -> float:
    return 0.0 if b is None else max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b) -> float:
    if a is None or b is None:
        return 0.0
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def region_metrics(pred, human) -> dict:
    """Coverage |P n H| / |H| (missing prediction -> 0), precision |P n H| / |P| and area ratio |P| / |H| (missing -> None)."""
    if human is None:
        return {"iou": None, "coverage": None, "precision": None, "area_ratio": None, "missing": None}
    i = inter(pred, human)
    return {"iou": GR.iou(pred, human), "coverage": i / area(human) if area(human) else None,
            "precision": (i / area(pred)) if pred is not None and area(pred) else None,
            "area_ratio": (area(pred) / area(human)) if pred is not None and area(human) else None, "missing": pred is None}


# ---------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.cfg = load_yaml(resolve_path(CONFIG))
        if self.cfg["view"] != "topCam":
            raise SystemExit("Phase 10B.5 is TopCam-only")
        for k, v in self.cfg["inputs"].items():
            if not sha256_file(resolve_path(v["path"])).startswith(v["sha256"]):
                raise SystemExit(f"frozen input {k} changed: {v['path']}")
        self.out = resolve_path(self.cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.man = read_json(resolve_path(self.cfg["inputs"]["pilot_manifest"]["path"]))
        self.a = a
        self._r3 = None

    def r3(self):
        """Phase 10B.3 context: dev_v2 TopCam rows, FineG references, encoder (no GT)."""
        if self._r3 is None:
            R3 = __import__("run_phase10b3")
            self._r3 = (R3, R3.Ctx(self.a))
        return self._r3

    def ranking(self) -> dict[str, list[str]]:
        f = resolve_path(self.cfg["inputs"]["f_t02_ranking"]["path"])
        return {r["sample_id"]: r["ranking"] for r in read_jsonl(f)}


def pilot_images(c: Ctx) -> list[dict]:
    """Pilot images with their source metadata (query TopCam row / FineG reference), sha-checked against the pilot manifest."""
    _, c3 = c.r3()
    qs, rs = c.man["query_indices"], c.man["reference_indices"]
    out = []
    for e in c.man["images"]:
        n = int(e["id"][1:]) - 1
        if e["kind"] == "query":
            meta = c3.timgs[qs[n]]
            if meta["sha256"] != e["sha256"]:
                raise SystemExit(f"{e['id']}: TopCam row does not match the pilot manifest")
            recs = [c3.ids[i] for i in np.flatnonzero(c3.rec2t == qs[n])]
            out.append({**e, "topcam_index": qs[n], "records": recs, "first_record": recs[0],
                        "r03_id": meta["image_id"] if "image_id" in meta else f"topCam:{meta['sha256'][:16]}"})
        else:
            r = c3.reps[rs[n]]
            if sha256_file(c3.assets["fkb"].root / r["file"]) != e["sha256"]:
                raise SystemExit(f"{e['id']}: reference file does not match the pilot manifest")
            out.append({**e, "ref_index": rs[n], "image_id": r["image_id"], "type_id": r["type_id"]})
    return out


def load_image(c: Ctx, e: dict):
    from surgir_bench.local_visual_matching import inputs as IN
    _, c3 = c.r3()
    if e["kind"] == "query":
        return IN.load_query_image(c3.data_root, c3.timgs[e["topcam_index"]])
    return IN.load_reference(c3.assets["fkb"], c3.reps[e["ref_index"]]).convert("RGB")


# ---------------------------------------------------------------------------------------------------- boxes
def boxes(a) -> int:
    c = Ctx(a)
    I = c.cfg["inputs"]
    hist = read_json(resolve_path(I["historical"]["path"]))["images"]
    p2 = {r["id"]: r["parsed_p2"]["regions"] for r in read_json(resolve_path(I["grounding_p2"]["path"]))["rows"]}
    ann = read_json(resolve_path(I["annotations"]["path"]))["images"]
    rq = {r["image_id"]: r for r in read_json(resolve_path(I["r03_queries"]["path"]))["results"]}
    rr = {r["image_id"]: r for r in read_json(resolve_path(I["r03_references"]["path"]))["results"]}
    rows = []
    for e in pilot_images(c):
        W, H = e["size"]
        r03 = rq.get(e["r03_id"]) if e["kind"] == "query" else rr.get(e["image_id"])
        src = {"V00": [0, 0, W, H], "V01": None if r03 is None else r03["bbox_xyxy"],
               "V02": (p2[e["id"]].get("instrument") or {}).get("bbox"), "V03": (p2[e["id"]].get("working_end") or {}).get("bbox"),
               "V04": ann[e["id"]]["boxes"].get("instrument"), "V05": ann[e["id"]]["boxes"].get("working_end")}
        bx, why = {}, {}
        for arm, b in src.items():
            bx[arm], why[arm] = clean_box(b, W, H)
        a_ = ann[e["id"]]
        rows.append({k: e[k] for k in ("id", "kind", "size", "sha256") if k in e}
                    | ({"topcam_index": e["topcam_index"], "records": e["records"], "first_record": e["first_record"]} if e["kind"] == "query"
                       else {"ref_index": e["ref_index"], "image_id": e["image_id"], "type_id": e["type_id"], "modality": e.get("modality")})
                    | {"boxes": bx, "missing_reason": {k: v for k, v in why.items() if v}, "r03_status": None if r03 is None else r03["status"],
                       "joint": "not_applicable" if (a_.get("not_applicable") or {}).get("joint") else "present",
                       "key_structure_visible": a_.get("key_structure_visible"), "human_completeness": a_.get("completeness"),
                       "g00_valid": hist[e["id"]]["G00"]["instrument"] is not None})
    out = {"stage": "p10b5_boxes", "created_at": utc_now(), "ground_truth_read": False, "qwen_called": False, "arms": c.cfg["arms"],
           "crop": c.cfg["crop"], "inputs": {k: sha256_file(resolve_path(v["path"])) for k, v in I.items()}, "images": rows}
    write_json(c.out / "boxes.json", out)
    miss = {arm: sum(r["boxes"][arm] is None for r in rows) for arm in BOX_ARMS}
    print(len(rows), "images; boxes missing per arm:", miss)
    return 0


# ---------------------------------------------------------------------------------------------------- encode
def encode(a) -> int:
    import torch
    c = Ctx(a)
    R3, c3 = c.r3()
    h0 = c3.kb_hash()
    B = read_json(c.out / "boxes.json")
    if B["inputs"] != {k: sha256_file(resolve_path(v["path"])) for k, v in c.cfg["inputs"].items()}:
        raise SystemExit("boxes.json was made from other inputs")
    e, pe = c3.encoder()
    angles = [int(x) for x in c.cfg["reference_angles"]]
    keys, feats = [], []
    imgs = {x["id"]: x for x in B["images"]}
    for x in B["images"]:
        im = load_image(c, {**x, "kind": x["kind"]})
        if list(im.size) != x["size"]:
            raise SystemExit(f"{x['id']}: image size changed")
        crops, ks = [], []
        for arm in BOX_ARMS:
            b = x["boxes"][arm]
            if b is None:
                continue
            cr = im.crop(tuple(b))
            for ang in (angles if x["kind"] == "reference" else [0]):
                crops.append(cr.rotate(ang, expand=True) if ang else cr)
                ks.append(f"{x['id']}|{arm}|{ang}")
        f = pe.encode(crops)["pooled"]
        keys += ks
        feats += [v.astype(np.float32) for v in f]
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    F = np.stack(feats)
    pos = {k: i for i, k in enumerate(keys)}
    np.savez(c.out / "features.npz", keys=np.array(keys), feats=F)
    # ---- type scores per query x Top-10 type x arm (common-eligible and own-eligible references)
    rk = c.ranking()
    k = int(c.cfg["candidates"]["top_k"])
    refs = [x for x in B["images"] if x["kind"] == "reference"]
    by_type = defaultdict(list)
    for x in refs:
        by_type[x["type_id"]].append(x)
    common_ref = lambda x: all(x["boxes"][arm] is not None for arm in BOX_ARMS)  # noqa: E731

    def R_of(t: str, arm: str, common: bool):
        rows = [pos[f"{x['id']}|{arm}|{ang}"] for x in by_type.get(t, []) if (common_ref(x) if common else x["boxes"][arm] is not None)
                for ang in angles]
        return F[rows] if rows else None

    S = []
    for q in (x for x in B["images"] if x["kind"] == "query"):
        head = rk[q["first_record"]][:k]
        same = all(rk[s][:k] == head for s in q["records"])
        qcommon = all(q["boxes"][arm] is not None for arm in BOX_ARMS)
        rec = {"id": q["id"], "first_record": q["first_record"], "head": head, "ranking_identical_across_records": same,
               "query_common_eligible": qcommon, "types": {}}
        for t in head:
            n_all = len(by_type.get(t, []))
            n_common = sum(common_ref(x) for x in by_type.get(t, []))
            sc = {"n_pilot_refs": n_all, "n_common_refs": n_common, "common": {}, "own": {}}
            for arm in BOX_ARMS:
                qv = F[pos[f"{q['id']}|{arm}|0"]] if q["boxes"][arm] is not None else None
                sc["common"][arm] = type_score(qv, R_of(t, arm, True)) if qcommon else None
                sc["own"][arm] = type_score(qv, R_of(t, arm, False))
            for m, (x_, y_) in COMBOS.items():
                for scope in ("common", "own"):
                    sc[scope][m] = combine(sc[scope][x_], sc[scope][y_])
            rec["types"][t] = sc
        S.append(rec)
    h1 = c3.kb_hash()
    write_json(c.out / "scores.json", {"stage": "p10b5_scores", "created_at": utc_now(), "ground_truth_read": False, "qwen_called": False,
                                       "encoder": pe.identity(), "angles": angles, "combine": c.cfg["combine"], "type_score": c.cfg["type_score"],
                                       "n_crops": len(keys), "features_sha256": sha256_file(c.out / "features.npz"),
                                       "boxes_sha256": sha256_file(c.out / "boxes.json"),
                                       "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "queries": S})
    print(len(keys), "crops encoded;", len(S), "queries scored; KB unchanged:", h0 == h1)
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- localization diagnosis
def locdiag(a) -> int:
    c = Ctx(a)
    I = c.cfg["inputs"]
    hist = read_json(resolve_path(I["historical"]["path"]))["images"]
    p2 = {r["id"]: r["parsed_p2"]["regions"] for r in read_json(resolve_path(I["grounding_p2"]["path"]))["rows"]}
    p0 = {r["id"]: r["parsed"]["regions"] for r in read_json(resolve_path(I["grounding_p0"]["path"]))["rows"]}
    ann = read_json(resolve_path(I["annotations"]["path"]))["images"]

    def pred(i, m, p):
        if m in ("G00", "G01"):
            return hist[i][m].get(p)
        reg = p2[i] if m.endswith("P2") else p0[i]
        if m.startswith("G02") and p != "instrument":
            return None
        return (reg.get(p) or {}).get("bbox")

    methods = ("G00", "G01", "G02-P2", "G03-P2", "G03-P0")
    rows = []
    for i in sorted(ann):
        a_ = ann[i]
        H = a_["boxes"]
        row = {"id": i, "kind": "query" if i[0] == "Q" else "reference",
               "joint": "not_applicable" if (a_.get("not_applicable") or {}).get("joint") else "present",
               "key_structure_visible": a_.get("key_structure_visible"), "metrics": {}}
        for m in methods:
            row["metrics"][m] = {}
            for p in PARTS:
                if m.startswith("G02") and p != "instrument":
                    continue
                row["metrics"][m][p] = region_metrics(pred(i, m, p), H.get(p))
            if not m.startswith("G02"):
                pw, gw, gh = pred(i, m, "working_end"), H.get("working_end"), H.get("handle")
                row["metrics"][m]["confusion"] = (GR.iou(pw, gh) > GR.iou(pw, gw)) if pw is not None and gw is not None and gh is not None else None
                row["metrics"][m]["completeness_ge90"] = (GR.inter_over(gw, pw) >= 0.9) if pw is not None and gw is not None else None
        rows.append(row)

    def summ(sel: list[dict]) -> dict:
        out = {"n": len(sel)}
        for m in methods:
            out[m] = {}
            for p in PARTS:
                v = [r["metrics"][m].get(p) for r in sel if r["metrics"][m].get(p) and r["metrics"][m][p]["iou"] is not None]
                if not v:
                    continue
                med = lambda k: None if not [x[k] for x in v if x[k] is not None] else round(float(np.median([x[k] for x in v if x[k] is not None])), 4)  # noqa: E731
                q = lambda k, pct: None if not [x[k] for x in v if x[k] is not None] else round(float(np.percentile([x[k] for x in v if x[k] is not None], pct)), 4)  # noqa: E731
                out[m][p] = {"n": len(v), "missing": sum(x["missing"] for x in v), "iou_mean": round(float(np.mean([x["iou"] for x in v])), 4),
                             "success_iou50": round(float(np.mean([x["iou"] >= 0.5 for x in v])), 4),
                             "coverage_mean": round(float(np.mean([x["coverage"] for x in v])), 4), "coverage_median": med("coverage"),
                             "precision_median": med("precision"), "area_ratio_median": med("area_ratio"),
                             "area_ratio_q25": q("area_ratio", 25), "area_ratio_q75": q("area_ratio", 75)}
            if not m.startswith("G02"):
                cf = [r["metrics"][m]["confusion"] for r in sel if r["metrics"][m]["confusion"] is not None]
                cp = [r["metrics"][m]["completeness_ge90"] for r in sel if r["metrics"][m]["completeness_ge90"] is not None]
                out[m]["confusion"] = {"rate": round(float(np.mean(cf)), 4) if cf else None, "n": len(cf)}
                out[m]["completeness_ge90"] = {"rate": round(float(np.mean(cp)), 4) if cp else None, "n": len(cp)}
        return out

    res = {"stage": "p10b5_localization_diagnosis", "created_at": utc_now(), "ground_truth_read": False,
           "reference_boxes": "AI pre-annotation + human review (not independent expert GT); instrument / fixture boxes kept from the AI draft",
           "annotation_sha256": sha256_file(resolve_path(I["annotations"]["path"])), "subsets": {}, "rows": rows}
    subsets = {"all": lambda r: True, "joint_present": lambda r: r["joint"] == "present", "joint_not_applicable": lambda r: r["joint"] == "not_applicable",
               "key_structure_visible": lambda r: r["key_structure_visible"] is True, "key_structure_not_visible": lambda r: r["key_structure_visible"] is False}
    for kind in ("query", "reference"):
        res["subsets"][kind] = {n: summ([r for r in rows if r["kind"] == kind and f(r)]) for n, f in subsets.items()}
    write_json(resolve_path("reports/phase10b5_localization_diagnosis.json"), res)
    g = res["subsets"]["query"]["all"]["G03-P2"]["working_end"]
    print("query G03-P2 working end:", g)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["boxes", "encode", "locdiag"])
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"boxes": boxes, "encode": encode, "locdiag": locdiag}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
