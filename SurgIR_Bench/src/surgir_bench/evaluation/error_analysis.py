"""Confusion pairs and error cases (automatic; used to understand zero-shot VLM bottlenecks)."""
from __future__ import annotations

from collections import Counter, defaultdict

from .scoring import ERROR_LABELS


def confusion_pairs(rows: list[dict], classes: dict[str, dict], top: int = 200) -> list[dict]:
    out = []
    support = {"L1": Counter(r["gt"]["L1"] for r in rows), "L2": Counter(r["gt"]["L2"] for r in rows),
               "class": Counter(r["class_id"] for r in rows)}
    c1, c2, cc = Counter(), Counter(), Counter()
    for r in rows:
        if not r["valid"]:
            continue
        if not r["L1"]["correct"] and not (r["L1"]["unknown"] or r["L1"]["missing"]):
            c1[(r["gt"]["L1"], r["L1"]["pred_family"] or f"[unmapped] {r['prediction'].get('L1')}")] += 1
        if not r["L2"]["correct"] and not (r["L2"]["unknown"] or r["L2"]["missing"]):
            pred = r["L2"]["pred_vocab"] or f"[not a GT type] {r['L2']['pred_canonical']}"
            c2[(r["gt"]["L2"], pred)] += 1
        if r["L2"]["correct"] and r["L3"]["evaluated"] and not r["L3"]["strict"]:
            pc = r["pred_class"]
            if pc != r["class_id"]:
                pred = classes[pc]["label"] if pc in classes else f"{r['gt']['L2']} | {pc}"
                cc[(classes[r["class_id"]]["label"], pred)] += 1
    for level, cnt, sup_key in (("L1", c1, "L1"), ("L2", c2, "L2"), ("variant (L2 correct)", cc, None)):
        for (g, p), n in cnt.most_common(top):
            s = support[sup_key][g] if sup_key else None
            if sup_key is None:
                cid = next((k for k, v in classes.items() if v["label"] == g), None)
                s = support["class"].get(cid)
            out.append({"level": level, "gt": g, "pred": p, "count": n, "gt_support": s,
                        "rate": round(n / s, 4) if s else None, "symmetric_pair": " <-> ".join(sorted([str(g), str(p)]))})
    return out


def symmetric_confusions(pairs: list[dict], level: str = "L2", top: int = 15) -> list[dict]:
    agg = defaultdict(int)
    for p in pairs:
        if p["level"] == level and not str(p["pred"]).startswith("["):
            agg[p["symmetric_pair"]] += p["count"]
    return [{"pair": k, "count": v} for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:top]]


def error_cases(rows: list[dict], predictions: dict[str, dict], paths: dict[str, list[dict]]) -> list[dict]:
    out = []
    for r in rows:
        if r["error_type"] == "correct":
            continue
        rec = predictions.get(r["sample_id"]) or {}
        raw = rec.get("raw_response")
        out.append({"sample_id": r["sample_id"], "error_type": r["error_type"], "error_label": ERROR_LABELS[r["error_type"]],
                    "error_flags": r["error_flags"], "tray": r["tray"], "class_id": r["class_id"], "original_label": r["original_label"],
                    "gt": r["gt"], "prediction": r["prediction"], "pred_family": r["L1"]["pred_family"],
                    "pred_l2_vocab": r["L2"]["pred_vocab"], "l3_per_attribute": r["L3"]["per_attribute"],
                    "status": r["status"], "error": rec.get("error"), "raw_response": raw[:2000] if isinstance(raw, str) else raw,
                    "images": paths.get(r["sample_id"])})
    return out
