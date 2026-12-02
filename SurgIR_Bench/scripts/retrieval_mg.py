#!/usr/bin/env python3
"""Multimodal retrieval study, phase 1, ranking side: multi-granular and view-aware text retrieval on the DEV split.

  python scripts/retrieval_mg.py --sample-list benchmark/splits/dev_v2_seed42.json
  python scripts/eval_retrieval_mg.py                                         # evaluation side (reads GT)

Frozen SigLIP2 of stage 3 (configs/retrieval_stage3.yaml: model, revision, preprocessing, text length unchanged), the
R13 knowledge inventory of KB v1 (retrieval/multigranular.py), the 94 gallery types, settings in configs/retrieval_mg.yaml.

  T0       R13 reused (its rankings are copied); recomputed here only as the fallback channel, and checked to match R13
  T1       identity texts only: canonical name, verified aliases, family (one mean embedding per type)
  T2       name-free morphology texts only (one mean embedding per type); types without any morphology knowledge are
           not scored and follow the scored types in type-id order, so the ranking still spans all 94 types
  T3       one embedding per semantic group, z-scored group channels fused with equal weights, a missing group takes
           the T0 channel; both views against all four groups
  T3-best  diagnostic: as T3, but a group scores its best single text (variant alternatives as separate texts)
  T4       view-aware: top view against identity, global morphology and handle groups, side view against the working
           end; missing groups take the T0 channel of that view
  F-X      equal-weight RRF (k=60) of R12b and text ranking X (X = R13-top_text, T0, T1..T4); F-T0 must equal R14
  T3-neutral / T4-neutral  post-hoc diagnostics (added after the first run): a missing group scores 0 (the channel
           mean) instead of the T0 channel; never fused, never picked as the best method
T3 rankings also hold every group channel per view ("groups"), for the per-group diagnostics of the evaluator.

Query features and the R13 text embeddings are read from the stage-3 cache (--stage3-dir, read-only); new text
embeddings are cached under <out>/_cache. Never opens the ground truth; refuses test splits; local weights only.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, type_text  # noqa: E402
from surgir_bench.retrieval import multigranular as mg  # noqa: E402
from surgir_bench.retrieval.encoders import l2n, make_encoder  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

TEXT_VARIANTS = ("T1", "T2", "T3", "T3-best", "T4", "T3-neutral", "T4-neutral")
CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"


def refuse_test(sl_path: Path, sl) -> None:
    name = str(sl.get("name", "")) if isinstance(sl, dict) else ""
    if name.startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit(f"{rel_to_bench(sl_path)} is a test split: this study runs on the dev split only")


class Cache:
    """Feature cache keyed like the stage-3 cache; looks in read-only directories first, writes only to its own."""

    def __init__(self, own: Path, readonly: list[Path]):
        self.dir = own
        self.dir.mkdir(parents=True, exist_ok=True)
        self.readonly = [d for d in readonly if d.is_dir()]

    def get(self, name: str, key_obj, build):
        key = stable_hash(key_obj)[:16]
        for d in [self.dir, *self.readonly]:
            if (d / f"{name}_{key}.npz").exists():
                return np.load(d / f"{name}_{key}.npz")["V"], {**read_json(d / f"{name}_{key}.json"), "cache_hit": rel_to_bench(d)}
        t0 = time.perf_counter()
        V, meta = build()
        meta = {**meta, "encode_s": round(time.perf_counter() - t0, 2), "index_bytes": int(V.nbytes), "shape": list(V.shape)}
        np.savez(self.dir / f"{name}_{key}.npz", V=V)
        write_json(self.dir / f"{name}_{key}.json", meta)
        return V, meta


def rrf(rank_a: list[str], rank_b: list[str], types: list[str], k: int) -> np.ndarray:
    """Same rule as R14 (scripts/retrieval_stage3.py): a type missing from a ranking gets rank len(types) + 1."""
    pa = {t: i + 1 for i, t in enumerate(rank_a)}
    pb = {t: i + 1 for i, t in enumerate(rank_b)}
    big = len(types) + 1
    return np.array([1.0 / (k + pa.get(t, big)) + 1.0 / (k + pb.get(t, big)) for t in types])


def check_settings(s: dict) -> None:
    """Only the fixed rules are implemented; refuse a config that asks for anything else."""
    want = {("text", "within_group"): "mean", ("text", "within_group_diagnostic"): "best", ("text", "across_groups"): "zmean_t0_fallback",
            ("text", "across_views"): "mean", ("fusion", "rule"): "rrf", ("fusion", "visual"): "R12b"}
    for (a, b), v in want.items():
        if s[a][b] != v:
            raise SystemExit(f"configs: {a}.{b} must be {v!r} (fixed for this study), got {s[a][b]!r}")
    if {k: tuple(v) for k, v in s["view_aware"].items()} != mg.VIEW_GROUPS:
        raise SystemExit(f"configs: view_aware must be {mg.VIEW_GROUPS} (fixed for this study)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True, help="the DEV split (test splits are refused)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]), help="only needed when query features are not cached")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root (KB v1)")
    ap.add_argument("--config", default="configs/retrieval_mg.yaml")
    ap.add_argument("--siglip2-path", help="local SigLIP2 snapshot (overrides the stage-3 config)")
    ap.add_argument("--stage3-dir", default="retrieval/diag_dev_v2", help="R12b / R13 / R14 rankings and the stage-3 feature cache (read-only)")
    ap.add_argument("--out", default="retrieval/mg_dev_v2")
    a = ap.parse_args()

    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    bench = resolve_path(a.benchmark_root)
    bm = read_json(bench / "benchmark_manifest.json")
    s3 = resolve_path(a.stage3_dir)
    mg_cfg_path = resolve_path(a.config)
    settings = load_yaml(mg_cfg_path)
    check_settings(settings)
    enc_cfg_path = resolve_path(settings["encoder_settings"])
    enc_settings = load_yaml(enc_cfg_path)
    cfg_sig = enc_settings["encoders"]["siglip2"]
    if a.siglip2_path:
        cfg_sig["model_path"] = a.siglip2_path
    k_rrf = int(settings["fusion"]["k"])
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    types = sorted({r["type_id"] for r in fkb.reps})
    kb = resolve_path(a.kb_root)
    out = resolve_path(a.out)
    cache = Cache(out / "_cache", [s3 / "_cache" / "stage3"])
    git = {k: v for k, v in git_info().items() if k != "dirty_files"}
    inputs = {"sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name") if isinstance(sl, dict) else None, "n": len(ids),
                              "sha256": sha256_file(sl_path)},
              "questions_sha256": bm["files"]["questions.jsonl"]["sha256"],
              "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"], "n_types": len(types)},
              "settings_file": {"path": rel_to_bench(mg_cfg_path), "sha256": sha256_file(mg_cfg_path)},
              "encoder_settings_file": {"path": rel_to_bench(enc_cfg_path), "sha256": sha256_file(enc_cfg_path)},
              "type_cards_sha256": sha256_file(kb / CARDS), "name_dictionary_sha256": sha256_file(kb / NAMES)}
    base = {"stage": "retrieval_mg_phase1", "created_at": utc_now(), "git": git, "inputs": inputs, "settings": settings,
            "ground_truth_read": False, "vlm_calls": 0, "type_space": len(types)}

    e = make_encoder("siglip2", cfg_sig)
    try:
        e.load()
    except (FileNotFoundError, OSError, ValueError) as ex:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "blocked.json", {**base, "status": "blocked", "blocked_reason": f"{type(ex).__name__}: {ex}"[:500]})
        raise SystemExit(f"SigLIP2 weights not available locally: {ex}")
    enc_key = {"encoder": "siglip2", "cfg": cfg_sig, **({"weights_sha256": e.weights_sha256} if getattr(e, "weights_sha256", None) else {})}

    # ---- query features (stage-3 cache keys)
    def images(view):
        from PIL import Image
        if not a.dataset_root:
            raise SystemExit("query features are not cached: --dataset-root is needed to encode the query images")
        root = resolve_path(a.dataset_root)
        allq = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}       # questions only, never the ground truth
        ims = []
        for sid in ids:
            meta = next(i for i in allq[sid]["images"] if i["view"] == view)
            if meta.get("sha256") and sha256_file(root / meta["path"]) != meta["sha256"]:
                raise SystemExit(f"image does not match the benchmark: {meta['path']}")
            with Image.open(root / meta["path"]) as im:
                im.load()
                ims.append(im.convert("RGB"))
        return ims

    Q, qinfo = {}, {}
    for view in ("topCam", "sideView"):
        Q[view], qinfo[view] = cache.get(f"siglip2_q_{view}", {**enc_key, "ids": ids, "q": inputs["questions_sha256"], "view": view},
                                         lambda: (e.encode_images(images(view)), {"what": f"query {view}", "n": len(ids)}))

    # ---- T0 = R13: same texts, same cache key, same scoring (recomputed for the fallback channel and checked)
    cards, names = read_jsonl(kb / CARDS), read_jsonl(kb / NAMES)
    r13_texts, _ = type_text.build(cards, names, types)
    flat = [(t, x["text"]) for t in types for x in r13_texts.get(t, [])]
    t0_sha = sha256_text("\n".join(f"{t}\t{s}" for t, s in flat))
    E0, e0info = cache.get("siglip2_texts", {**enc_key, "texts": t0_sha, "v": type_text.TEXT_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                           lambda: (e.encode_texts([s for _, s in flat]), {"what": "type texts", "n": len(flat)}))
    t_rank = time.perf_counter()
    T0 = np.stack([l2n(E0[[k for k, (tt, _) in enumerate(flat) if tt == t]].mean(axis=0)) for t in types])
    S0 = {v: Q[v] @ T0.T for v in Q}
    t0_scores = (S0["topCam"] + S0["sideView"]) / 2.0
    t0_ms = 1000 * (time.perf_counter() - t_rank) / len(ids)
    r13_rows = read_jsonl(s3 / "R13" / "rankings.jsonl")
    r13 = {r["sample_id"]: r for r in r13_rows}
    t0_rows = diag.rankings(t0_scores, types, ids)
    mism = [r["sample_id"] for r in t0_rows if r["ranking"] != r13[r["sample_id"]]["ranking"]]
    max_dev = max(abs(x - y) for r in t0_rows for x, y in zip(r["scores"], r13[r["sample_id"]]["scores"]))
    reproduction = {"t0_matches_r13_rankings": not mism, "samples_with_another_order": len(mism), "max_score_difference": round(max_dev, 8)}

    # ---- multi-granular texts: encode every distinct (lower-cased) text once
    texts, cov = mg.build(cards, names, types)
    uniq = sorted({s.lower() for xs in texts.values() for x in xs for s in [x["text"], *x.get("alternatives", [])]})
    n_trunc0 = e.truncated
    EM, eminfo = cache.get("siglip2_mgtexts", {**enc_key, "texts": sha256_text("\n".join(uniq)), "v": mg.MG_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                           lambda: (e.encode_texts(uniq), {"what": "multi-granular texts (distinct, lower-cased)", "n": len(uniq),
                                                           "texts_truncated": e.truncated - n_trunc0}))
    E = dict(zip(uniq, EM))
    truncated_new = eminfo.get("texts_truncated")

    # ---- channels
    timing = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        r = fn()
        timing[name] = round(1000 * (time.perf_counter() - t0) / len(ids), 3)
        return r

    group_vec = {g: mg.mean_vectors(E, mg.channel_texts(texts, g), types) for g in mg.GROUPS}
    has = {g: ~np.isnan(group_vec[g][:, 0]) for g in mg.GROUPS}

    def mean_variant(channel):
        V = mg.mean_vectors(E, mg.channel_texts(texts, channel), types)
        top, side = mg.cosine(Q["topCam"], V), mg.cosine(Q["sideView"], V)
        return (top + side) / 2.0, {"topCam": top, "sideView": side}

    def grouped(best: bool, view_groups: dict, neutral: bool = False):
        per_view = {}
        n_fb = {}
        for view, gs in view_groups.items():
            if best:
                chans = [mg.best_text(E, Q[view], mg.channel_texts(texts, g, best=True), types) for g in gs]
            else:
                chans = [mg.cosine(Q[view], group_vec[g]) for g in gs]
            per_view[view], n_fb[view] = mg.zfuse(chans, S0[view], neutral=neutral)
        return (per_view["topCam"] + per_view["sideView"]) / 2.0, per_view, n_fb

    all_groups = {"topCam": mg.GROUPS, "sideView": mg.GROUPS}
    results = {}
    results["T1"] = timed("T1", lambda: mean_variant("T1"))
    results["T2"] = timed("T2", lambda: mean_variant("T2"))
    results["T3"] = timed("T3", lambda: grouped(False, all_groups))
    results["T3-best"] = timed("T3-best", lambda: grouped(True, all_groups))
    results["T4"] = timed("T4", lambda: grouped(False, {v: tuple(g) for v, g in settings["view_aware"].items()}))
    results["T3-neutral"] = timed("T3-neutral", lambda: grouped(False, all_groups, neutral=True))
    results["T4-neutral"] = timed("T4-neutral", lambda: grouped(False, {v: tuple(g) for v, g in settings["view_aware"].items()}, neutral=True))
    group_chan = {g: {v: mg.cosine(Q[v], group_vec[g]) for v in Q} for g in mg.GROUPS}

    def usage(view_groups):
        return {t: {v: {g: ("group" if has[g][j] else "fallback_T0") for g in gs} for v, gs in view_groups.items()} for j, t in enumerate(types)}

    group_usage = {"T3": usage(all_groups), "T4": usage({v: tuple(g) for v, g in settings["view_aware"].items()})}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "group_usage.json", {"version": mg.MG_VERSION, "attribute_group": mg.ATTRIBUTE_GROUP, "coverage": cov, "usage": group_usage})
    write_json(out / "type_texts.json", {"coverage": cov, "texts": texts})     # KB-derived text: stays local (retrieval/ is git-ignored)

    # aggregation diagnostics: how far the single R13 mean vector sits from its identity and morphology parts
    T1v = mg.mean_vectors(E, mg.channel_texts(texts, "T1"), types)
    T2v = mg.mean_vectors(E, mg.channel_texts(texts, "T2"), types)
    agg = {}
    for j, t in enumerate(types):
        rows_t = E0[[k for k, (tt, _) in enumerate(flat) if tt == t]]
        d = {"n_texts": len(rows_t), "norm_of_mean_before_renormalising": round(float(np.linalg.norm(rows_t.mean(axis=0))), 4),
             "cos_T0_T1": round(float(T0[j] @ T1v[j]), 4)}
        if has["working_end"][j] or has["global_morphology"][j] or has["handle_joint_locking"][j]:
            d["cos_T0_T2"] = round(float(T0[j] @ T2v[j]), 4)
            d["cos_T1_T2"] = round(float(T1v[j] @ T2v[j]), 4)
        agg[t] = d
    write_json(out / "aggregation_stats.json", {"note": "R13 type vector T0 = l2n(mean of l2n text embeddings); T1 identity mean, T2 morphology mean",
                                                 "per_type": agg})

    text_info = {"coverage": cov, "distinct_texts_encoded": len(uniq), "texts_truncated_new": truncated_new,
                 "r13_texts_truncated": (read_json(s3 / "R13" / "config.json").get("text_knowledge") or {}).get("texts_truncated"),
                 "mg_text_cache": {k: eminfo.get(k) for k in ("encode_s", "index_bytes", "shape", "cache_hit")},
                 "r13_text_cache": {k: e0info.get(k) for k in ("encode_s", "index_bytes", "shape", "cache_hit")},
                 "query_cache": {v: {k: qinfo[v].get(k) for k in ("encode_s", "cache_hit")} for v in qinfo},
                 "encoded_as": e.TEXT_PREPROCESS}

    def write_variant(name, rows, spec, extra=None):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / "rankings.jsonl", rows)
        cfg = {**base, "variant": name, "spec": spec, "encoder": e.identity(), "text_knowledge": text_info, "status": "ok", **(extra or {})}
        write_json(d / "config.json", cfg)
        print(f"{name}: ok -> {rel_to_bench(d)}  {cfg.get('timing')}")

    # T0: R13 reused (copied, not recomputed)
    (out / "T0").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(s3 / "R13" / "rankings.jsonl", out / "T0" / "rankings.jsonl")
    write_json(out / "T0" / "config.json", {**base, "variant": "T0", "status": "ok", "encoder": e.identity(),
                                            "spec": {"task": "text", "reused": rel_to_bench(s3 / "R13" / "rankings.jsonl")},
                                            "reused_sha256": sha256_file(s3 / "R13" / "rankings.jsonl"), "reproduction": reproduction,
                                            "timing": {"ranking_ms_per_sample": round(t0_ms, 3)}, "text_knowledge": text_info})
    print(f"T0: R13 reused; recomputed T0 {reproduction}")

    specs = {"T1": "identity texts (canonical name, verified aliases, family), mean embedding, (top + side) / 2",
             "T2": "name-free morphology texts, mean embedding, (top + side) / 2; types without morphology unscored (appended by type id)",
             "T3": "four group embeddings, per view z-scored group channels averaged (missing group -> T0 channel), (top + side) / 2",
             "T3-best": "as T3, group score = best single text (variant alternatives separate); diagnostic",
             "T4": f"view-aware {mg.VIEW_GROUPS}, missing group -> T0 channel of that view, (top + side) / 2",
             "T3-neutral": "as T3, missing group -> 0 (channel mean); post-hoc diagnostic, not fused, not selectable",
             "T4-neutral": "as T4, missing group -> 0 (channel mean); post-hoc diagnostic, not fused, not selectable"}
    text_rank = {}
    for name in TEXT_VARIANTS:
        res = results[name]
        scores, per_view = res[0], res[1]
        rows = mg.rankings(scores, types, ids)
        for i, r in enumerate(rows):
            r["channels"] = {"top_text": mg.full_order(per_view["topCam"][i], types)[0], "side_text": mg.full_order(per_view["sideView"][i], types)[0]}
            if name == "T3":
                r["groups"] = {g: {ch: mg.full_order(group_chan[g][v][i], types)[0][:int(has[g].sum())]
                                   for ch, v in (("top_text", "topCam"), ("side_text", "sideView"))} for g in mg.GROUPS}
        text_rank[name] = {r["sample_id"]: r["ranking"][:r["n_scored"]] for r in rows}
        extra = {"timing": {"ranking_ms_per_sample": timing[name]}}
        if len(res) == 3:
            extra["fallback_slots_per_type"] = {v: {t: int(n) for t, n in zip(types, res[2][v])} for v in res[2]}
            extra["types_with_any_fallback"] = {v: int((res[2][v] > 0).sum()) for v in res[2]}
        write_variant(name, rows, {"task": "text", "rule": specs[name]}, extra)

    # ---- fusions with R12b (RRF k=60, as R14)
    r12b = {r["sample_id"]: r["ranking"] for r in read_jsonl(s3 / "R12b" / "rankings.jsonl")}
    sources = {"R13-top_text": {s: r13[s]["channels"]["top_text"] for s in ids}, "T0": {s: r13[s]["ranking"] for s in ids}, **text_rank}
    r14 = {r["sample_id"]: r for r in read_jsonl(s3 / "R14" / "rankings.jsonl")}
    for x in settings["fusion"]["texts"]:
        t0 = time.perf_counter()
        scores = np.stack([rrf(r12b[s], sources[x][s], types, k_rrf) for s in ids])
        rows = diag.rankings(scores, types, ids)
        ms = 1000 * (time.perf_counter() - t0) / len(ids)
        extra = {"timing": {"ranking_ms_per_sample": round(ms, 3)},
                 "fused": {"R12b": sha256_file(s3 / "R12b" / "rankings.jsonl"), x: "text ranking of this run" if x in text_rank else
                           sha256_file(s3 / "R13" / "rankings.jsonl")}}
        if x == "T0":
            extra["reproduces_R14"] = all(r["ranking"] == r14[r["sample_id"]]["ranking"] for r in rows)
        write_variant(f"F-{x}", rows, {"task": "fusion", "rule": f"rrf k={k_rrf}", "visual": "R12b", "text": x}, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
