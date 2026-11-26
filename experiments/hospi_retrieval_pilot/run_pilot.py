"""HOSPI-Tools retrieval pilot: answer the instrument name of a query photo by retrieving similar official
reference views from SurgIR-KB (frozen DINOv2 + FAISS, kNN vote over canonical types).

EVALUATION ONLY - isolation rules:
  * query images are read from SurgIR_Bench/ and are NEVER written into the KB (data/ is not modified;
    the FAISS indices are opened read-only); query vectors and results stay in this folder;
  * ground truth = HOSPI folder name mapped to a canonical type with the audit-only label rules
    (configs/audit/label_rules.yaml, rule-based and unreviewed);
  * results must not be used to tune the KB.

usage: python experiments/hospi_retrieval_pilot/run_pilot.py [--n 50] [--seed 2027] [--k 20]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from surgir_kb.audit.coverage import _rules, parse_label  # noqa: E402
from surgir_kb.common.core import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from surgir_kb.normalization.names import taxonomy, type_info  # noqa: E402
from surgir_kb.vision.embed import vision_config  # noqa: E402  (torch is only imported in the embed sub-process)
from surgir_kb.vision.index import load_rows, search  # noqa: E402

DATA = ROOT / "SurgIR_Bench" / "Hospitools_Dataset_DSLR" / "General_Surgery" / "General_Major"
OUT_ROOT = Path(__file__).resolve().parent / "results"


def crop_instrument(im):
    """Training-free query preprocessing (query side only): segment the instrument from the cloth background,
    drop ruler-like solid strips, keep the largest instrument, paste it on white (reference style)."""
    from PIL import Image
    from scipy import ndimage
    rgb = np.asarray(im.convert("RGB")).astype(np.float32)
    g = rgb.mean(axis=2)
    H, W = g.shape
    bg = float(np.median(np.concatenate([g[-1, :], g[:, 0], g[:, -1]])))     # top edge often holds the ruler
    mask = np.abs(g - bg) > 30
    mask = ndimage.binary_opening(mask, iterations=1)
    lab, n = ndimage.label(mask)
    best, best_area = None, 0
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        area = int((lab[sl] == i).sum())
        fill = area / max(h * w, 1)
        if (w > 0.85 * W or h > 0.85 * H) and fill > 0.45:      # ruler / scale bar: long solid strip
            continue
        if area < 0.002 * H * W:
            continue
        if area > best_area:
            best, best_area = (i, sl), area
    if best is None:
        return im, False
    i, sl = best
    m = ndimage.binary_dilation(lab == i, iterations=4)
    m = ndimage.binary_fill_holes(m)
    y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
    my, mx = int(0.04 * (y1 - y0)) + 4, int(0.04 * (x1 - x0)) + 4
    y0, y1, x0, x1 = max(0, y0 - my), min(H, y1 + my), max(0, x0 - mx), min(W, x1 + mx)
    out = np.full_like(rgb, 255.0)
    out[m] = rgb[m]
    return Image.fromarray(out[y0:y1, x0:x1].astype("uint8")), True


def class_table() -> list[dict]:
    rules = _rules()
    kb_types = {t["instrument_type_id"] for t in read_jsonl(ROOT / "data/knowledge_cards/instrument_type_cards.jsonl")}
    rows = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        pl = parse_label({"dataset": "HOSPI-Tools", "label": d.name, "groups": []}, rules)
        m = pl.get("mapping") or {}
        t = m.get("canonical_type_id")
        rows.append({"label": d.name, "gt_type": t, "gt_family": m.get("family"), "status_hint": pl["status_hint"],
                     "in_kb": bool(t and t in kb_types), "images": sorted(str(p) for p in d.glob("*.jpg"))})
    return rows


def sample(classes: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    usable = [c for c in classes if c["in_kb"] and c["images"]]
    picks = []
    for c in usable:                                    # one image per class first (coverage of classes)
        picks.append((c, rng.choice(c["images"])))
    extra = rng.sample(usable, k=min(max(n - len(picks), 0), len(usable)))
    for c in extra:                                     # then a second image from randomly chosen classes
        rest = [p for p in c["images"] if p not in {q for cc, q in picks if cc is c}]
        if rest:
            picks.append((c, rng.choice(rest)))
    rng.shuffle(picks)
    return [{"query_id": f"q{i:03d}", "label": c["label"], "gt_type": c["gt_type"], "gt_family": c["gt_family"],
             "path": str(Path(p).relative_to(ROOT))} for i, (c, p) in enumerate(picks[:n])]


def vote(hits: list[tuple[int, float]], rows: list[dict], modality: str | None, k: int) -> tuple[list[tuple[str, float]], list[dict]]:
    scores, used = defaultdict(float), []
    for i, s in hits:
        r = rows[i]
        if modality and r["modality"] != modality:
            continue
        if not r["type_ids"]:
            continue
        for t in r["type_ids"]:
            scores[t] += s / len(r["type_ids"])
        used.append({"view_id": r["view_id"], "sim": round(s, 4), "type_ids": r["type_ids"], "product_ids": r["product_ids"][:3],
                     "modality": r["modality"], "source_type": r["source_type"]})
        if len(used) >= k:
            break
    return sorted(scores.items(), key=lambda kv: -kv[1]), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--phase", choices=["all", "embed"], default="all")
    ap.add_argument("--query-prep", choices=["pad", "crop_white"], default="pad")
    a = ap.parse_args()
    OUT = OUT_ROOT / a.query_prep
    OUT.mkdir(parents=True, exist_ok=True)
    classes = class_table()
    queries = sample(classes, a.n, a.seed)
    vcfg = vision_config()
    if a.phase == "embed":                                # sub-process: torch only, no faiss
        from PIL import Image
        from surgir_kb.vision.embed import Encoder, combine
        enc = Encoder(vcfg)
        imgs = [Image.open(ROOT / q["path"]) for q in queries]
        if a.query_prep == "crop_white":
            crops = [crop_instrument(im) for im in imgs]
            for q, (c, ok) in zip(queries, crops):
                q["crop_ok"] = ok
                c.save(OUT / f"{q['query_id']}_crop.png")
            imgs = [c for c, _ in crops]
        cls, patch = enc.encode(imgs)
        np.save(OUT / "query_vectors.npy", combine(cls, patch))     # experiment-local; never added to the KB
        write_jsonl(OUT / "queries.jsonl", queries)
        return
    import subprocess
    subprocess.run([sys.executable, __file__, "--phase", "embed", "--n", str(a.n), "--seed", str(a.seed),
                    "--query-prep", a.query_prep], check=True)
    qv = np.load(OUT / "query_vectors.npy")
    rows = load_rows("global")
    products = {p["product_id"]: p for p in read_jsonl(ROOT / "data/knowledge_cards/product_cards.jsonl")}
    fam = lambda t: (type_info(t) or {}).get("family")   # noqa: E731
    settings = {"all_references": None, "photo_references": "photo", "illustration_references": "illustration"}
    results = []
    all_hits = search("global", qv, 400)                   # wide list, then filtered per setting
    for q, hits in zip(queries, all_hits):
        rec = dict(q)
        for name, mod in settings.items():
            ranked, used = vote(hits, rows, mod, a.k)
            top = [t for t, _ in ranked[:5]]
            pred = top[0] if top else None
            nn1 = used[0]["type_ids"][0] if used else None
            rec[name] = {"pred_type": pred, "pred_name": (type_info(pred) or {}).get("name") if pred else None,
                         "top5_types": top, "nn1_type": nn1,
                         "type_correct@1": pred == q["gt_type"], "type_correct@5": q["gt_type"] in top,
                         "nn1_correct": nn1 == q["gt_type"], "family_correct@1": bool(pred) and fam(pred) == q["gt_family"],
                         "evidence": [dict(u, products=[f"{products[p]['manufacturer']} {products[p]['sku']} {products[p]['original_name'][:60]}"
                                                        for p in u["product_ids"] if p in products]) for u in used[:5]]}
        results.append(rec)
    summary = {"created_at": utc_now(), "n_queries": len(results), "seed": a.seed, "k": a.k, "query_prep": a.query_prep,
               "encoder": f"{vcfg['model_id']}@{str(vcfg.get('revision'))[:8]}", "index": "global (whole-instrument views)",
               "classes_total": len(classes), "classes_with_type_in_kb": sum(c["in_kb"] for c in classes),
               "classes_not_answerable": [c["label"] for c in classes if not c["in_kb"]],
               "gt_note": "GT = HOSPI folder name mapped by audit-only rules (unreviewed); type-level (no size/variant)"}
    for name in settings:
        rs = [r[name] for r in results]
        summary[name] = {m: round(sum(x[m] for x in rs) / len(rs), 3)
                         for m in ("type_correct@1", "type_correct@5", "nn1_correct", "family_correct@1")}
    conf = Counter((r["gt_type"], r["all_references"]["pred_type"]) for r in results if not r["all_references"]["type_correct@1"])
    summary["most_common_confusions"] = [{"gt": g, "pred": p, "n": n} for (g, p), n in conf.most_common(10)]
    per_class = defaultdict(lambda: [0, 0])
    for r in results:
        per_class[r["label"]][0] += r["all_references"]["type_correct@1"]
        per_class[r["label"]][1] += 1
    summary["per_class_all_references"] = {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())}
    write_jsonl(OUT / "predictions.jsonl", results)
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_class_all_references", "classes_not_answerable")}, indent=1))


if __name__ == "__main__":
    main()
