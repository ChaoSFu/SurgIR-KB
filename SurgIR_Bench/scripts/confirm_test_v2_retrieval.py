#!/usr/bin/env python3
"""test_v2 confirmation (docs/test_v2_confirmation_plan.md), ranking side: every frozen retrieval arm on one split.

  python scripts/confirm_test_v2_retrieval.py --sample-list benchmark/splits/dev_v2_seed42.json --check-dev
  python scripts/confirm_test_v2_retrieval.py --sample-list benchmark/splits/test_v2_seed42.json \
      --protocol docs/test_v2_confirmation_plan.md --dataset-root <UFG-SIC root>

One pass, the library functions and feature caches of the dev studies, nothing tuned:
  R12b  SigLIP2 image-to-image, rotation-aware top view (stage 3)      R13  SigLIP2 image-to-text, R13 type texts
  T1    names / aliases / family only (phase 1)                         R14 = B0, B1, B2  RRF(k=60) with R12b
  K0 / N / S / K1 / K3 / K2  phase-2 text controls (both views and top view, and RRF with R12b both ways)
  refsel  query-conditioned reference image per (sample, type) (phase 3, D1)
and writes the frozen candidates (B0 / B1 / B2) and the reference selection in the formats the runner reads.
--check-dev compares every output with the stored dev results and fails on any difference: the gate before test.
A test split is refused unless --protocol names the approved, committed, unmodified plan; its hash goes into every
manifest. Never opens the ground truth. Weights and text features come from local files only.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench import protocol  # noqa: E402
from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, refsel, stage2, type_text  # noqa: E402
from surgir_bench.retrieval import knowledge_controls as kc  # noqa: E402
from surgir_bench.retrieval import multigranular as mg  # noqa: E402
from surgir_bench.retrieval.encoders import l2n, make_encoder  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"
CONTROLS = ("K0", "N", "S", "K1", "K3", "K2")
GENERATORS = {"B0": ("R14", "R13", "RRF k=60: R12b + R13", "stage 3 (pre-specified R14 condition)", False),
              "B1": ("R14-TopText", "R13-top", "RRF k=60: R12b + R13 (top_text channel)", "phase 1, kept after dev results", True),
              "B2": ("R14-Name", "T1", "RRF k=60: R12b + T1", "phase 1, kept after dev results", True)}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--protocol", help="the approved, committed plan (required for a test split)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--kb-v3-release", default="data/kb_v3/releases/kb_v3_qwen4max")
    ap.add_argument("--encoder-config", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--caches", nargs="*", default=["retrieval/diag_dev_v2/_cache/stage3", "retrieval/mg_dev_v2/_cache", "retrieval/p2text_dev_v2/_cache"],
                    help="read-only feature caches of the dev studies (text features are split-independent)")
    ap.add_argument("--check-dev", action="store_true", help="compare every output with the stored dev results")
    ap.add_argument("--out")
    a = ap.parse_args()
    mgm, s3m = _script("retrieval_mg"), _script("retrieval_stage3")
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    proto = protocol.require(sl.get("name"), sl_path, a.protocol)
    if a.check_dev and protocol.is_test(sl.get("name"), sl_path):
        raise SystemExit("--check-dev compares with dev results: use it on the dev split")
    ids = list(sl["sample_ids"])
    bench = resolve_path(a.benchmark_root)
    qsha = read_json(bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    out = resolve_path(a.out or f"retrieval/confirm_{sl.get('name')}")
    cache = mgm.Cache(out / "_cache", [resolve_path(c) for c in a.caches])
    cfg = load_yaml(resolve_path(a.encoder_config))
    sig, angles = cfg["encoders"]["siglip2"], list(cfg["rotation"]["angles"])
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    refs, types = fkb.reps, sorted({r["type_id"] for r in fkb.reps})
    ref_ids, ref_types = [r["image_id"] for r in refs], [r["type_id"] for r in refs]
    kb = resolve_path(a.kb_root)
    e = make_encoder("siglip2", sig)
    e.load()
    enc_key = {"encoder": "siglip2", "cfg": sig, **({"weights_sha256": e.weights_sha256} if getattr(e, "weights_sha256", None) else {})}
    t_start = time.perf_counter()

    def images(view):
        from PIL import Image
        if not a.dataset_root:
            raise SystemExit("query features are not cached for this split: --dataset-root is needed")
        root = resolve_path(a.dataset_root)
        allq = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}
        ims = []
        for s in ids:
            meta = next(i for i in allq[s]["images"] if i["view"] == view)
            if meta.get("sha256") and sha256_file(root / meta["path"]) != meta["sha256"]:
                raise SystemExit(f"image does not match the benchmark: {meta['path']}")
            with Image.open(root / meta["path"]) as im:
                im.load()
                ims.append(im.convert("RGB"))
        return ims

    Q, qinfo = {}, {}
    for view in ("topCam", "sideView"):
        Q[view], qinfo[view] = cache.get(f"siglip2_q_{view}", {**enc_key, "ids": ids, "q": qsha, "view": view},
                                         lambda: (e.encode_images(images(view)), {"what": f"query {view}", "n": len(ids)}))
    R, rinfo = cache.get("siglip2_refs", {**enc_key, "refs": sha256_text("\n".join(ref_ids)), "angles": angles, "v": stage2.ROT_VERSION},
                         lambda: (_ for _ in ()).throw(SystemExit("reference features missing from the stage-3 cache")))
    n_ang = len(angles)
    S_rot = (Q["topCam"] @ R.T).reshape(len(ids), len(refs), n_ang)
    S_side_ref = Q["sideView"] @ R.reshape(len(refs), n_ang, -1)[:, angles.index(0)].T
    rk, rows_out = {}, {}

    # R12b
    S_top, _ = stage2.rotation_max(S_rot)
    _, T_top = diag.type_max(S_top, ref_types, types)
    _, T_side = diag.type_max(S_side_ref, ref_types, types)
    rows_out["R12b"] = diag.rankings((T_top + T_side) / 2.0, types, ids)
    # R13
    cards_l, names = read_jsonl(kb / CARDS), read_jsonl(kb / NAMES)
    r13_texts, _ = type_text.build(cards_l, names, types)
    flat = [(t, x["text"]) for t in types for x in r13_texts.get(t, [])]
    E0, _ = cache.get("siglip2_texts", {**enc_key, "texts": sha256_text("\n".join(f"{t}\t{s}" for t, s in flat)), "v": type_text.TEXT_VERSION,
                                        "text_preprocess": e.TEXT_PREPROCESS}, lambda: (e.encode_texts([s for _, s in flat]), {"what": "type texts", "n": len(flat)}))
    T0 = np.stack([l2n(E0[[k for k, (tt, _) in enumerate(flat) if tt == t]].mean(axis=0)) for t in types])
    s0t, s0s = Q["topCam"] @ T0.T, Q["sideView"] @ T0.T
    rows_out["R13"] = diag.rankings((s0t + s0s) / 2.0, types, ids)
    for i, r in enumerate(rows_out["R13"]):
        r["channels"] = {"top_text": diag.order(s0t[i], types), "side_text": diag.order(s0s[i], types)}
    # T1 (phase-1 identity texts, phase-1 text cache)
    mtexts, _ = mg.build(cards_l, names, types)
    uniq = sorted({s.lower() for xs in mtexts.values() for x in xs for s in [x["text"], *x.get("alternatives", [])]})
    EM, _ = cache.get("siglip2_mgtexts", {**enc_key, "texts": sha256_text("\n".join(uniq)), "v": mg.MG_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                      lambda: (e.encode_texts(uniq), {"what": "multi-granular texts", "n": len(uniq)}))
    Em = dict(zip(uniq, EM))
    V1 = mg.mean_vectors(Em, mg.channel_texts(mtexts, "T1"), types)
    c1t, c1s = mg.cosine(Q["topCam"], V1), mg.cosine(Q["sideView"], V1)
    rows_out["T1"] = mg.rankings((c1t + c1s) / 2.0, types, ids)
    for i, r in enumerate(rows_out["T1"]):
        r["channels"] = {"top_text": mg.full_order(c1t[i], types)[0], "side_text": mg.full_order(c1s[i], types)[0]}
    for name, r_ in (("R12b", "R12b"), ("R13", "R13"), ("T1", "T1")):
        rk[name] = {r["sample_id"]: r["ranking"][: r.get("n_scored", len(r["ranking"]))] for r in rows_out[r_]}
    rk["R13-top"] = {r["sample_id"]: r["channels"]["top_text"] for r in rows_out["R13"]}

    def fuse(text_key):
        sc = np.stack([s3m.rrf(rk["R12b"][s], rk[text_key][s], types, 60) for s in ids])
        return diag.rankings(sc, types, ids)

    for g, (gname, text_key, *_rest) in GENERATORS.items():
        rows_out[g] = fuse(text_key)
    # phase-2 text controls
    cards = {c["instrument_type_id"].replace("type.", "type:", 1): c for c in cards_l}
    aliases = {d["instrument_type_id"].replace("type.", "type:", 1): d.get("verified_aliases") or [] for d in names}
    rel = kb / a.kb_v3_release
    if read_json(rel / "kb_v3_manifest.json").get("default_for_experiments") is not False:
        raise SystemExit("the KB v3 release must not be the experiments' default")
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    from surgir_kb.kb_v3.fusion import COMPATIBLE_V3
    kb1 = kb_v1_hash(kb / "data")
    shuffled, _ = kc.shuffle_morphology(cards, types)
    adds, _ = kc.kb_v3_additions(read_jsonl(rel / "claims.jsonl"), cards, types, load_yaml(kb / "configs/text_kb/attributes.yaml")["legacy_map"], COMPATIBLE_V3)
    ct = {t: {"K0": kc.identity_texts(cards[t], aliases.get(t, [])), "N": kc.namerep_texts(cards[t], aliases.get(t, [])),
              "K1": kc.k1_texts(cards[t], aliases.get(t, [])), "K3": kc.k3_texts(cards[t], aliases.get(t, []), shuffled.get(t, [])),
              "K2": kc.k2_texts(cards[t], aliases.get(t, []), adds.get(t, [])), "S_identity": kc.identity_texts(cards[t], aliases.get(t, [])),
              "S_slots": kc.split_slots(cards[t])} for t in types}
    cu = sorted({s.lower() for t in types for k, v in ct[t].items() if k != "S_slots" for s in v} | {s.lower() for t in types for p in ct[t]["S_slots"] for s in p})
    EC, _ = cache.get("siglip2_p2texts", {**enc_key, "texts": sha256_text("\n".join(cu)), "v": kc.CONTROLS_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                      lambda: (e.encode_texts(cu), {"what": "phase-2 control texts", "n": len(cu)}))
    Ec = dict(zip(cu, EC))
    for var in CONTROLS:
        def vec(t):
            if var == "S":
                rows = [Ec[s.lower()] for s in ct[t]["S_identity"]] + [l2n(Ec[n.lower()] + Ec[x.lower()]) for n, x in ct[t]["S_slots"]]
            else:
                rows = [Ec[s.lower()] for s in ct[t][var]]
            return l2n(np.mean(rows, axis=0))
        V = np.stack([vec(t) for t in types])
        top, side = Q["topCam"] @ V.T, Q["sideView"] @ V.T
        rows = diag.rankings((top + side) / 2.0, types, ids)
        for i, r in enumerate(rows):
            r["channels"] = {"top_text": diag.order(top[i], types), "side_text": diag.order(side[i], types)}
        rows_out[var] = rows
        rk[var] = {r["sample_id"]: r["ranking"] for r in rows}
        rk[f"{var}-top"] = {r["sample_id"]: r["channels"]["top_text"] for r in rows}
        rows_out[f"F-{var}"], rows_out[f"F-{var}-top"] = fuse(var), fuse(f"{var}-top")
    # phase-3 query-conditioned references
    sel = refsel.select_all(refsel.reference_scores(S_rot, S_side_ref, angles), refs, types)
    elapsed = round(time.perf_counter() - t_start, 2)

    git = {k: v for k, v in git_info().items() if k != "dirty_files"}
    split = {"path": rel_to_bench(sl_path), "name": sl.get("name"), "n": len(ids), "sha256": sha256_file(sl_path)}
    common = {"created_at": utc_now(), "git": git, "protocol": proto, "sample_list": split, "ground_truth_read": False, "kb_v1_hash": kb1}
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in rows_out.items():
        write_jsonl(out / "rankings" / f"{name}.jsonl", rows)
    c3 = read_json(resolve_path("retrieval/diag_dev_v2/R12b/config.json"))
    for g, (gname, _tk, rule, origin, expl) in GENERATORS.items():
        write_jsonl(out / "candidates" / g / "candidates.jsonl",
                    [{"sample_id": r["sample_id"], "generator": g, "ranking": r["ranking"], "scores": r["scores"], "top_k": r["ranking"][:20]} for r in rows_out[g]])
    cman = {**common, "what": "confirmation candidate generators (full 94-type rankings)", "rrf_k": 60,
            "shared": {"model": {k: c3["encoder"].get(k) for k in ("encoder", "model_id", "model_revision", "model_path", "dtype", "dim")},
                       "image_preprocessing": c3["encoder"].get("preprocess"), "rotation": {"angles": angles, "rotation_version": stage2.ROT_VERSION},
                       "text_rules": {"r13": type_text.TEXT_VERSION, "t1": mg.MG_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                       "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"]}},
            "generators": {g: {"name": v[0], "rule": v[2], "origin": v[3], "exploratory": v[4],
                               "output": {"path": rel_to_bench(out / "candidates" / g / "candidates.jsonl"), "sha256": sha256_file(out / "candidates" / g / "candidates.jsonl")}}
                           for g, v in GENERATORS.items()}}
    write_json(out / "candidates" / "manifest.json", cman)
    write_jsonl(out / "refsel" / "refsel.jsonl", [{"sample_id": s, "references": sel[i]} for i, s in enumerate(ids)])
    write_json(out / "refsel" / "manifest.json", {**common, "version": refsel.REFSEL_VERSION, "rule": "as retrieval/refsel.py (phase 3)",
                                                  "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"]},
                                                  "files": {"refsel.jsonl": sha256_file(out / "refsel" / "refsel.jsonl")}})
    report = {**common, "elapsed_s": elapsed, "query_features": {v: {k: qinfo[v].get(k) for k in ("cache_hit", "encode_s", "shape")} for v in qinfo},
              "reference_features": {k: rinfo.get(k) for k in ("cache_hit", "shape")}, "arms": sorted(rows_out),
              "outputs": {f"rankings/{n}.jsonl": sha256_file(out / "rankings" / f"{n}.jsonl") for n in rows_out}}
    if a.check_dev:
        report["check_dev"] = check_dev(rows_out, sel, ids)
    write_json(out / "manifest.json", report)
    print({k: report[k] for k in ("protocol", "sample_list", "elapsed_s", "query_features")})
    if a.check_dev:
        bad = {k: v for k, v in report["check_dev"].items() if not v["identical"]}
        print("check_dev:", "all identical" if not bad else bad)
        if bad:
            raise SystemExit(1)
    print(f"written: {rel_to_bench(out)}")
    return 0


def check_dev(rows_out: dict, sel: list, ids: list) -> dict:
    """Every confirmation output against the stored dev result it must reproduce."""
    ref = {"R12b": "retrieval/diag_dev_v2/R12b/rankings.jsonl", "R13": "retrieval/diag_dev_v2/R13/rankings.jsonl",
           "B0": "retrieval/diag_dev_v2/R14/rankings.jsonl", "T1": "retrieval/mg_dev_v2/T1/rankings.jsonl",
           "B1": "retrieval/candidates_p2_dev_v2/B1/candidates.jsonl", "B2": "retrieval/candidates_p2_dev_v2/B2/candidates.jsonl"}
    for v in CONTROLS:
        ref[v] = f"retrieval/p2text_dev_v2/{v}/rankings.jsonl"
        ref[f"F-{v}"] = f"retrieval/p2text_dev_v2/F-{v}/rankings.jsonl"
        ref[f"F-{v}-top"] = f"retrieval/p2text_dev_v2/F-{v}-top/rankings.jsonl"
    out = {}
    for name, path in ref.items():
        stored = {r["sample_id"]: r for r in read_jsonl(resolve_path(path))}
        mism, dev = 0, 0.0
        for r in rows_out[name]:
            s = stored[r["sample_id"]]
            same = r["ranking"] == s["ranking"] and (("channels" not in s) or r.get("channels") == s["channels"])
            mism += not same
            if s.get("scores") and r.get("scores"):
                dev = max(dev, max(abs(x - y) for x, y in zip(r["scores"], s["scores"]) if x is not None and y is not None))
        out[name] = {"identical": mism == 0, "samples_differing": mism, "max_score_difference": round(dev, 8), "against": path}
    stored = {r["sample_id"]: r["references"] for r in read_jsonl(resolve_path("retrieval/refsel_p3_dev_v2/refsel.jsonl"))}
    mism = sum(1 for i, s in enumerate(ids) if sel[i] != stored[s])
    out["refsel"] = {"identical": mism == 0, "samples_differing": mism, "against": "retrieval/refsel_p3_dev_v2/refsel.jsonl"}
    return out


if __name__ == "__main__":
    sys.exit(main())
