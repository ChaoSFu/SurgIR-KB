#!/usr/bin/env python3
"""Phase 10B.9 Stage B: reference-level matching diagnosis from cached SigLIP2 features (no inference, no KB change).

  python scripts/phase10b9_matching.py --split dev|test [--annotations reference_annotations.json]
  -> reports/phase10b9_matching_{split}.json (local)

Branches A00 (raw query vs raw references) and A04 (Qwen query box vs Qwen reference boxes) of Phase 10B.7: a type score is the
max over the 4 reference rotations and the type's references. Unit: unique (TopCam image, GT evaluation type) pairs (records of one
image share the score row); record counts are also given. Before the human review the "detail reference" proxy is the KB image-role
heuristic (provisional); with --annotations it is image_scope != whole_instrument.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, read_jsonl, resolve_path, sha256_file, utc_now  # noqa: E402

RUN6 = __import__("run_phase10b6_trackA")
SAVED = {"A00": "C02", "A04": "C05"}          # the 10B.7 rankings of the two branches


def ref_scores(Q: np.ndarray, Rrot: np.ndarray, n_ang: int) -> tuple[np.ndarray, np.ndarray]:
    """[n, refs] max over rotations, and the arg-max rotation index."""
    S = (Q @ Rrot.T).reshape(Q.shape[0], -1, n_ang)
    return S.max(axis=2), S.argmax(axis=2)


def type_winners(Sref: np.ndarray, ref_types: list[str], types: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Type score (max over the type's references) and the winning reference index, [n, types]."""
    rt = np.array(ref_types)
    sc = np.full((Sref.shape[0], len(types)), -np.inf)
    win = np.full((Sref.shape[0], len(types)), -1, dtype=int)
    for j, t in enumerate(types):
        idx = np.flatnonzero(rt == t)
        if len(idx):
            k = Sref[:, idx].argmax(axis=1)
            win[:, j] = idx[k]
            sc[:, j] = Sref[np.arange(Sref.shape[0]), idx[k]]
    return sc, win


def second_best(Sref: np.ndarray, ref_types: list[str], t: str, i: int, w: int) -> float:
    idx = [k for k, x in enumerate(ref_types) if x == t and k != w]
    return float(Sref[i, idx].max()) if idx else float("-inf")


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return round(float(spearmanr(a, b).statistic), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--annotations", default=None, help="exported Stage A annotations (optional; replaces the provisional proxy)")
    a0 = ap.parse_args()
    c = K.cfg()
    RUN7 = __import__("run_phase10b7")
    ctx = RUN7.Ctx(K.args_ns(), a0.split)
    fz = c["inputs"]["frozen_10b7"][a0.split]
    d = resolve_path(fz["dir"])
    for f, k in (("query_features.npz", "query_features"), ("type_scores.npz", "type_scores"), ("features_manifest.json", "features_manifest")):
        if not sha256_file(d / f).startswith(fz[k]):
            raise SystemExit(f"10B.7 {f} changed")
    Z, TS = np.load(d / "query_features.npz"), np.load(d / "type_scores.npz")
    types, ref_types, n_ang = ctx.types, ctx.ref_types, ctx.n_ang
    if list(TS["types"]) != types or not np.array_equal(Z["r2u"], ctx.r2u):
        raise SystemExit("10B.7 layout differs")
    Rraw = np.asarray(ctx.assets["R"])
    qr = c["inputs"]["reference_qwen_features"]
    RQ = np.load(K.checked(qr))[qr["key"]]
    refs = read_json(resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    if [r["type_id"] for r in refs] != list(ref_types):
        raise SystemExit("reference order differs")
    tax = K.taxonomy()
    ev = tax["eval_type"]
    P8 = read_json(K.checked(c["inputs"]["phase10b8"][a0.split]))["per_record"]
    gt_rec = [P8[s]["gt"] for s in ctx.ids]
    # detail-reference proxy
    if a0.annotations:
        ann = read_json(Path(a0.annotations))["references"]
        detail = {r["rid"]: (ann.get(r["rid"], {}).get("image_scope") not in (None, "whole_instrument")) for r in refs}
        detail_source = "human image_scope != whole_instrument"
        undecided = sum(1 for r in refs if ann.get(r["rid"], {}).get("image_scope") is None)
    else:
        roles = set(c["stage_b"]["provisional_detail_roles"])
        detail = {r["rid"]: r["kb_image_role"] in roles for r in refs}
        detail_source = "PROVISIONAL: KB image-role heuristic (unreviewed for most images)"
        undecided = None
    rid = [r["rid"] for r in refs]
    nref = collections.Counter(ref_types)
    # units: unique (image, GT eval type)
    units = {}
    for i, s in enumerate(ctx.ids):
        units.setdefault((int(ctx.r2u[i]), gt_rec[i]), []).append(s)
    ukeys = list(units)
    out = {"stage": "p10b9_matching", "split": a0.split, "created_at": utc_now(), "retrospective": a0.split == "test",
           "n_records": len(ctx.ids), "n_units": len(ukeys), "n_images": int(len(set(ctx.r2u))), "detail_source": detail_source,
           "detail_undecided": undecided, "branches": {}}
    for br, spec in c["stage_b"]["branches"].items():
        Q = Z["raw"] if spec["query"] == "raw" else Z["qwen"]
        R = Rraw if spec["refs"] == "raw" else RQ
        Sref, Sang = ref_scores(Q, R, n_ang)
        sc, win = type_winners(Sref, ref_types, types)
        recomputed = RUN6.rot_type_max(Q @ R.T, n_ang, ref_types, types)
        diff_saved = float(np.abs(recomputed - TS[br]).max())
        diff_win = float(np.abs(recomputed - sc).max())
        order = np.lexsort((np.array(types)[None, :].repeat(sc.shape[0], 0), -sc))   # (-score, type id), as diag.rankings
        top1 = [types[order[u, 0]] for u in range(sc.shape[0])]
        saved = {x["sample_id"]: x["ranking"][0] for x in read_jsonl(d / "rankings" / f"{SAVED[br]}.jsonl")}
        top1_matches_saved = all(saved[s] == top1[int(ctx.r2u[i])] for i, s in enumerate(ctx.ids))
        rows, err_w, ok_w = [], collections.Counter(), collections.Counter()
        single_dep = {"all": 0, "errors": 0, "correct": 0, "n_all": 0, "n_errors": 0, "n_correct": 0}
        for (u, g) in ukeys:
            t1 = top1[u]
            j1 = types.index(t1)
            w = int(win[u, j1])
            correct = ev.get(t1, t1) == g
            gtypes = [t for t in types if ev.get(t, t) == g]
            gw = int(win[u, types.index(max(gtypes, key=lambda t: sc[u, types.index(t)]))]) if gtypes else None
            runner = float(sc[u, order[u, 1]])
            sb = second_best(Sref, ref_types, t1, u, w)
            dep = nref[t1] >= 2 and sb < runner          # removing the winning reference alone would change the top-1 type
            key = "correct" if correct else "errors"
            single_dep["n_all"] += 1
            single_dep[f"n_{key}"] += 1
            if dep:
                single_dep["all"] += 1
                single_dep[key] += 1
            (ok_w if correct else err_w)[rid[w]] += 1
            rows.append({"image": u, "gt": g, "records": len(units[(u, g)]), "top1": t1, "correct": correct, "winner": rid[w],
                         "winner_angle": int(ctx.angles[int(Sang[u, w])]), "winner_detail": detail[rid[w]], "gt_winner": rid[gw] if gw is not None else None,
                         "best_minus_second_ref": None if nref[t1] < 2 else round(float(sc[u, j1] - sb), 5), "single_ref_dependent": bool(dep)})
        # dominance of one reference inside a type (over all units)
        dom = {}
        for j, t in enumerate(types):
            if nref[t] < c["stage_b"]["min_refs_for_dominance"]:
                continue
            cnt = collections.Counter(int(win[u, j]) for (u, _g) in ukeys)
            p = np.array(list(cnt.values()), dtype=float) / len(ukeys)
            ent = float(-(p * np.log(p)).sum() / np.log(nref[t]))
            cnt1 = collections.Counter(int(win[u, j]) for (u, _g) in ukeys if top1[u] == t)
            dom[t] = {"n_refs": nref[t], "max_share": round(float(p.max()), 4), "dominant": rid[max(cnt, key=cnt.get)],
                      "norm_entropy": round(ent, 4), "top1_units": sum(cnt1.values()),
                      "top1_max_share": round(max(cnt1.values()) / sum(cnt1.values()), 4) if cnt1 else None}
        thr = c["stage_b"]["dominance_share"]
        # reference count vs score (non-GT types)
        nonGT = collections.defaultdict(list)
        wrong_top1 = collections.Counter()
        for (u, g) in ukeys:
            for j, t in enumerate(types):
                if ev.get(t, t) != g:
                    nonGT[t].append(float(sc[u, j]))
            if ev.get(top1[u], top1[u]) != g:
                wrong_top1[top1[u]] += 1
        tl = list(nonGT)
        mean_nonGT = [float(np.mean(nonGT[t])) for t in tl]
        nr = [nref[t] for t in tl]
        by_n = {}
        for n in sorted(set(nr)):
            ts_ = [t for t in tl if nref[t] == n]
            by_n[str(n)] = {"types": len(ts_), "mean_nonGT_score": round(float(np.mean([np.mean(nonGT[t]) for t in ts_])), 4),
                            "wrong_top1_per_type": round(sum(wrong_top1[t] for t in ts_) / len(ts_), 3)}
        err_rows = [r for r in rows if not r["correct"]]
        top_err = []
        meta = {r["rid"]: r for r in refs}
        for k, v in err_w.most_common(c["stage_b"]["top_error_refs"]):
            m = meta[k]
            top_err.append({"rid": k, "type_id": m["type_id"], "error_wins": v, "correct_wins": ok_w.get(k, 0), "n_refs_type": nref[m["type_id"]],
                            "source_type": m["source_type"], "kb_image_role": m["kb_image_role"], "aspect": m["aspect"], "size": m["size"],
                            "detail_proxy": detail[k], "flags": m["flags"]})
        pool_detail = float(np.mean([detail[x] for x in rid]))
        out["branches"][br] = {
            "stage0": {"recomputed_vs_saved_max_abs_diff": diff_saved, "winner_scores_vs_recomputed_max_abs_diff": diff_win,
                       "top1_matches_saved_ranking": top1_matches_saved,
                       "consistent": diff_saved < 1e-5 and diff_win < 1e-9 and top1_matches_saved},
            "top1_correct_units": sum(r["correct"] for r in rows), "error_units": len(err_rows),
            "error_refs_top": top_err,
            "distinct_error_winners": len(err_w), "distinct_correct_winners": len(ok_w),
            "error_share_top10_refs": round(sum(v for _, v in err_w.most_common(10)) / max(1, len(err_rows)), 4),
            "single_ref_dependent_top1": {k: v for k, v in single_dep.items()},
            "best_minus_second_ref": {"all": K.summary([r["best_minus_second_ref"] for r in rows]),
                                      "errors": K.summary([r["best_minus_second_ref"] for r in err_rows])},
            "dominance": {"types": len(dom), f"types_max_share_ge_{thr}": sum(v["max_share"] >= thr for v in dom.values()),
                          "max_share": K.summary([v["max_share"] for v in dom.values()]), "norm_entropy": K.summary([v["norm_entropy"] for v in dom.values()]),
                          "per_type": dom},
            "detail_refs": {"pool_share": round(pool_detail, 4),
                            "top1_winner_share": round(float(np.mean([r["winner_detail"] for r in rows])), 4),
                            "error_winner_share": round(float(np.mean([r["winner_detail"] for r in err_rows])), 4) if err_rows else None,
                            "correct_winner_share": round(float(np.mean([r["winner_detail"] for r in rows if r["correct"]])), 4)},
            "winner_aspect": {"pool": K.summary([meta[x]["aspect"] for x in rid]), "top1": K.summary([meta[r["winner"]]["aspect"] for r in rows]),
                              "errors": K.summary([meta[r["winner"]]["aspect"] for r in err_rows])},
            "winner_angle": dict(collections.Counter(r["winner_angle"] for r in rows)),
            "ref_count_vs_score": {"spearman_nrefs_mean_nonGT_score": spearman(nr, mean_nonGT),
                                   "spearman_nrefs_wrong_top1": spearman(nr, [wrong_top1[t] for t in tl]), "by_n_refs": by_n},
            "units": rows}
        print(a0.split, br, "consistent", out["branches"][br]["stage0"]["consistent"], "errors", len(err_rows), "/", len(rows),
              "top10 error share", out["branches"][br]["error_share_top10_refs"], "single-ref dependent", single_dep)
    K.write(resolve_path(f"reports/phase10b9_matching_{a0.split}.json"), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
