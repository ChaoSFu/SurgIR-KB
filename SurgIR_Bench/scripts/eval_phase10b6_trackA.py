#!/usr/bin/env python3
"""Phase 10B.6 Track A evaluation side (the only Track-A code that reads class GT; docs/phase10b6_protocol.md section 1.4).
Runs only in step 2, after run_phase10b6_trackA.py qwen; refuses earlier so that no Track-A GT is read in step 1. After step 3
(run_phase10b6_trackA.py references) it adds A04 / A07 and the step-3 comparisons A04 - A03 and A07 - A06 (protocol section 3).

  python scripts/eval_phase10b6_trackA.py    # -> reports/phase10b6_trackA_eval.json (local)

Metrics per method: L1 / L2 accuracy, L2 macro-F1, MRR, R@5 / 10 / 20 (124 records) and unique-image L2 (94 TopCam images).
Comparisons: cluster bootstrap over the 94 unique images (records of an image resampled together), 10,000 resamples, seed 0;
Holm over the four primary comparisons; corrected / corrupted records and images; reference-expansion gate G1 / G2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

CONFIG = "configs/phase10b6.yaml"
METHODS = ("K00", "T02", "A00", "A01", "A02", "A03", "A05", "A05r", "A06", "F-T02", "F-R03", "F-Qwen", "F-Qwen-S00", "T10-R03", "T10-Qwen")


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def cluster_bootstrap(a: dict, b: dict, clusters: dict, n_res: int, seed: int) -> dict:
    """a / b: record -> value (correct 0/1 or reciprocal rank); clusters: image -> [records]. Difference of the record means,
    images resampled with replacement (records kept together)."""
    keys = sorted(clusters)
    sa = np.array([sum(a[r] for r in clusters[k]) for k in keys], dtype=float)
    sb = np.array([sum(b[r] for r in clusters[k]) for k in keys], dtype=float)
    n = np.array([len(clusters[k]) for k in keys], dtype=float)
    diff = (sa.sum() - sb.sum()) / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_res, len(keys)))
    bs = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    p = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1.0 / n_res)
    return {"diff": round(float(diff), 6), "ci95": [round(float(np.percentile(bs, 2.5)), 6), round(float(np.percentile(bs, 97.5)), 6)], "p": p}


def corr_counts(new: dict, old: dict, ids: list[str]) -> dict:
    return {"corrected": sum(bool(new[s]) and not old[s] for s in ids), "corrupted": sum(bool(old[s]) and not new[s] for s in ids)}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, prev = {}, 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = round(prev, 6)
    return out


def verdict(c: dict, holm_p: float | None) -> str:
    if c["diff"] > 0 and c["ci95"][0] > 0 and holm_p is not None and holm_p < 0.05:
        return "positive (exploratory, established)"
    if c["diff"] > 0:
        return "positive trend (not established)"
    return "no positive result"


def reference_gate(dl2_unique: float, dmrr: float, g2_share: float, cfg: dict) -> dict:
    g1 = dl2_unique >= float(cfg["G1"]["min_unique_image_dL2"]) and dmrr >= float(cfg["G1"]["min_dMRR"])
    g2 = g2_share >= float(cfg["G2"]["min_share"])
    return {"G1": g1, "G2": g2, "pass": g1 and g2, "dL2_unique": dl2_unique, "dMRR": dmrr, "G2_share": g2_share}


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default="benchmark")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(CONFIG))
    A = cfg["track_a"]
    d = resolve_path(cfg["out_dir"]) / "trackA"
    mq, mb = d / "qwen_manifest.json", d / "baselines_manifest.json"
    if not mq.exists() or not mb.exists():
        raise SystemExit("Track A evaluation runs only in step 2 (after run_phase10b6_trackA.py baselines and qwen)")
    man = {**read_json(mb)["rankings"], **read_json(mq)["rankings"]}
    mr = d / "references_manifest.json"                 # step 3 (only after the frozen reference gate passed)
    step3 = mr.exists()
    if step3:
        man.update(read_json(mr)["rankings"])
    methods = METHODS + (("A04", "A07") if step3 else ())
    for n, h in man.items():
        if sha256_file(d / "rankings" / f"{n}.jsonl") != h:
            raise SystemExit(f"ranking {n} changed after inference")
    if not all(read_json(mb)["checks"].values()):
        raise SystemExit("baseline regression checks failed")
    bench = resolve_path(a.benchmark_root)
    sl = resolve_path(cfg["sample_list"])
    ids, _ = IN.dev_ids(sl)
    gman = read_json(bench / "dev_v2_ground_truth.manifest.json")
    p = bench / "dev_v2_ground_truth.jsonl"
    if sha256_file(p) != gman["sha256"] or gman["sample_list_sha256"] != sha256_file(sl):
        raise SystemExit("dev GT does not match its manifest")
    gt = {r["sample_id"]: r for r in read_jsonl(p)}
    tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    qidx = IN.query_index(bench / "questions.jsonl", ids)
    top = qidx["top_rows"]
    clusters: dict = {}
    for i, s in enumerate(ids):
        clusters.setdefault(top[i], []).append(s)
    unique = [v[0] for v in clusters.values()]
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / f"{n}.jsonl")} for n in methods}
    PS = {n: EV.per_sample(rk[n], ids, gtl, tax) for n in methods}
    res = {"created_at": utc_now(), "exploratory": True, "n_records": len(ids), "n_unique_images": len(unique), "methods": {}}
    for n in methods:
        sm = EV.summarize(PS[n], ids, gtl, gt, bp1tax.unit_of)
        sm["unique_image_L2_acc"] = round(float(np.mean([PS[n][s]["correct"] for s in unique])), 6)
        res["methods"][n] = sm
    nres, seed = int(A["evaluation"]["n_resamples"]), int(A["evaluation"]["seed"])
    prim = {}
    for c in A["evaluation"]["primary"]:
        x, y = c.split("-vs-")
        L = cluster_bootstrap({s: float(PS[x][s]["correct"]) for s in ids}, {s: float(PS[y][s]["correct"]) for s in ids}, clusters, nres, seed)
        M = cluster_bootstrap({s: PS[x][s]["rr"] for s in ids}, {s: PS[y][s]["rr"] for s in ids}, clusters, nres, seed)
        prim[c] = {"dL2": L, "dMRR": M, "records": corr_counts({s: PS[x][s]["correct"] for s in ids}, {s: PS[y][s]["correct"] for s in ids}, ids),
                   "unique_images": corr_counts({s: PS[x][s]["correct"] for s in unique}, {s: PS[y][s]["correct"] for s in unique}, unique),
                   "dL2_unique": round(res["methods"][x]["unique_image_L2_acc"] - res["methods"][y]["unique_image_L2_acc"], 6)}
    hp = holm({k: v["dL2"]["p"] for k, v in prim.items()})
    for k in prim:
        prim[k]["holm_p"] = hp[k]
        prim[k]["verdict"] = verdict(prim[k]["dL2"], hp[k])
    res["primary"] = prim
    res["secondary"] = {c: cluster_bootstrap({s: float(PS[c.split("-vs-")[0]][s]["correct"]) for s in ids}, {s: float(PS[c.split("-vs-")[1]][s]["correct"]) for s in ids},
                                             clusters, nres, seed) for c in ("A03-vs-A00", "A06-vs-A03", "A01-vs-A00", "F-R03-vs-F-T02", "T10-Qwen-vs-F-T02", "T10-R03-vs-F-T02")}
    audit = read_json(resolve_path("reports/phase10b6_cache_audit.json"))
    g = prim["A03-vs-A01"]
    res["reference_gate"] = reference_gate(g["dL2_unique"], g["dMRR"]["diff"], audit["reference_instrument_area_share"]["share_below_0.90"], A["reference_gate"])
    res["grounding"] = {k: read_json(mq)[k] for k in ("fallback_rate", "grounding_coverage", "fallback", "latency")}
    # per unique image (first record): GT rank under each method, for the local case page (added after the step-2 run; output only)
    res["per_image"] = {s: {"topcam_row": int(top[ids.index(s)]), "gt": gtl[s]["type"], "records": len(clusters[top[ids.index(s)]]),
                            "rank": {n: PS[n][s]["rank"] for n in methods}} for s in unique}
    if step3:                                           # protocol section 3, questions 2 / 3: A04 - A03 and A07 - A06
        s3 = {}
        for c in ("A04-vs-A03", "A07-vs-A06"):
            x, y = c.split("-vs-")
            s3[c] = {"dL2": cluster_bootstrap({s: float(PS[x][s]["correct"]) for s in ids}, {s: float(PS[y][s]["correct"]) for s in ids}, clusters, nres, seed),
                     "dMRR": cluster_bootstrap({s: PS[x][s]["rr"] for s in ids}, {s: PS[y][s]["rr"] for s in ids}, clusters, nres, seed),
                     "records": corr_counts({s: PS[x][s]["correct"] for s in ids}, {s: PS[y][s]["correct"] for s in ids}, ids),
                     "unique_images": corr_counts({s: PS[x][s]["correct"] for s in unique}, {s: PS[y][s]["correct"] for s in unique}, unique),
                     "dL2_unique": round(res["methods"][x]["unique_image_L2_acc"] - res["methods"][y]["unique_image_L2_acc"], 6)}
        h3 = holm({k: v["dL2"]["p"] for k, v in s3.items()})
        for k in s3:
            s3[k]["holm_p_over_2"] = h3[k]
            s3[k]["verdict"] = verdict(s3[k]["dL2"], h3[k])
        extra = any(v["verdict"].startswith("positive (") for v in s3.values())
        trend = any(v["dL2"]["diff"] > 0 for v in s3.values())
        res["step3"] = {"comparisons": s3, "reference_grounding": read_json(mr)["box_area_share"] | {"fallback_rate": read_json(mr)["fallback_rate"]},
                        "q3_reference_grounding_extra_value": "positive (exploratory, established)" if extra else ("positive trend (not established)" if trend else "no extra value"),
                        "q2_query_only_sufficient": not extra}
    write_json(resolve_path("reports/phase10b6_trackA_eval.json"), res)
    print({n: (res["methods"][n]["L2_acc"], res["methods"][n]["MRR"]) for n in methods})
    if step3:
        print("step 3:", {k: (v["dL2"]["diff"], v["dL2"]["ci95"], v["verdict"]) for k, v in res["step3"]["comparisons"].items()})
    print({k: (v["dL2"]["diff"], v["dL2"]["ci95"], v["holm_p"], v["verdict"]) for k, v in prim.items()}, "| gate", res["reference_gate"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
