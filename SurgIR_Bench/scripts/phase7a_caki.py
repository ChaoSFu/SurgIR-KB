#!/usr/bin/env python3
"""Phase 7A - CAKI (Coverage-Aware Knowledge Intervention), inference side: dev_v2 only, never opens the ground truth.

  python scripts/phase7a_caki.py encode-rotations --dataset-root <UFG-SIC root>   # Query Stability baseline (frozen SigLIP2, local weights)
  python scripts/phase7a_caki.py evidence                                        # reproduction, KB audit, all pair evidence, signals
  python scripts/eval_phase7a_caki.py baseline coverage diagnostics               # evaluation side -> reports/phase7a_gate.json
  python scripts/phase7a_caki.py fusion --gate reports/phase7a_gate.json          # experiment matrix (GO only)
  python scripts/phase7a_caki.py robustness --gate reports/phase7a_gate.json      # outer KB conditions (GO only)
  python scripts/eval_phase7a_caki.py fusion robustness

--override-gate '<reason>' runs fusion / robustness after a NO-GO on the project owner's explicit decision (recorded).
Settings: configs/phase7a_caki.yaml (frozen). Outputs: retrieval/phase7a_caki_dev_v2/. Protocol: docs/phase7a_caki_protocol.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path, sha256_file, write_json, write_jsonl  # noqa: E402
from surgir_bench.phase7a_caki import assets as A  # noqa: E402
from surgir_bench.phase7a_caki import evidence as ev  # noqa: E402
from surgir_bench.phase7a_caki import pipeline as P  # noqa: E402
from surgir_bench.phase7a_caki import reference_metadata as rm  # noqa: E402
from surgir_bench.phase7a_caki import robustness as RB  # noqa: E402
from surgir_bench.phase7a_caki import scoring  # noqa: E402
from surgir_bench.phase7a_caki import variants as V  # noqa: E402


def common(a):
    cfg = A.load_config(a.config)
    kb_root = resolve_path(a.kb_root)
    return cfg, kb_root, resolve_path(a.out)


def engine_for(gal, txt, types, cfg):
    e = cfg["evidence"]
    return ev.Engine(gal, txt, types, e["tie_eps"], e["coverage_min_groups"], e["bal_subsets"], e["rnd_replicates"], e["text_fields"])


def prepare(cfg, kb_root, out):
    """Assets, reproduction check, reference groups and metadata, galleries, base rankings (shared by every stage)."""
    a = A.load_assets(cfg, kb_root)
    rep = A.reproduce(a, cfg)
    comp, edges, sens = P.reference_groups(a, cfg, out)
    meta = rm.build(a.refs, a.cards, comp, f"siglip2_refs_{a.identity['features']['references']['key']}")
    gal, txt = P.galleries(a, meta, comp)
    base = P.rankings_from(rep["scores"]["i2i"], rep["scores"]["i2t"], a.types, int(cfg["frozen"]["rrf_k"]))
    return a, rep, comp, edges, sens, meta, gal, txt, base


def cmd_encode_rotations(a) -> int:
    from PIL import Image
    from surgir_bench.retrieval import stage2
    from surgir_bench.retrieval.encoders import make_encoder
    from surgir_bench.retrieval.frozen_r14 import FeatureCache, siglip2_config
    cfg, kb_root, out = common(a)
    t0 = time.perf_counter()
    assets = A.load_assets(cfg, kb_root)
    sig, _, enc_key = siglip2_config(cfg["frozen"]["stage3_config"])
    enc = make_encoder("siglip2", {**sig, **({"device": a.device} if a.device else {})})
    enc.load()
    root = resolve_path(a.dataset_root)
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(cfg["data"]["questions"]))}
    cache = FeatureCache(out / "_cache", [])
    checks = {}
    for view in ("topCam", "sideView"):
        ims = []
        for sid in assets.ids:
            meta = next(i for i in qs[sid]["images"] if i["view"] == view)
            if meta.get("sha256") and sha256_file(root / meta["path"]) != meta["sha256"]:
                raise SystemExit(f"image does not match the benchmark: {meta['path']}")
            with Image.open(root / meta["path"]) as im:
                im.load()
                ims.append(im.convert("RGB"))
        V0 = enc.encode_images(ims)
        checks[view] = {"max_abs_diff_vs_frozen_0deg": float(np.abs(V0 - assets.Q[view]).max()),
                        "min_cosine_vs_frozen_0deg": float((V0 * assets.Q[view]).sum(1).min())}
        for ang in cfg["signals"]["rotation_angles"]:
            cache.get(f"siglip2_q_{view}_rot{ang}", P.rotation_key(enc_key, assets, view, int(ang)),
                      lambda: (enc.encode_images([stage2.rotate(im, int(ang)) for im in ims]),
                               {"what": f"query {view} rotated {ang} degrees", "n": len(ims), "rotation_version": stage2.ROT_VERSION}))
    write_json(out / "manifest_rotations.json", P.stamp("encode-rotations", t0, {"encoder": enc.identity(), "checks": checks,
                                                                              "angles": cfg["signals"]["rotation_angles"]}))
    print(f"rotated query features -> {P.relpath(out / '_cache')}  checks: {checks}")
    return 0


def cmd_evidence(a) -> int:
    cfg, kb_root, out = common(a)
    t0 = time.perf_counter()
    kb_before = P.kb_hash(kb_root)
    if kb_before["sha256"] != cfg["frozen"]["kb_v1_hash"]:
        raise SystemExit(f"KB v1 hash {kb_before['sha256'][:12]} differs from the frozen one")
    a_, rep, comp, edges, sens, meta, gal, txt, base = prepare(cfg, kb_root, out)
    t_prep = time.perf_counter() - t0
    write_jsonl(out / "reference_metadata.jsonl", meta)
    cov = rm.coverage_stats(meta, a_.types, a_.texts)
    write_json(out / "duplicate_groups.json", {"rule": cfg["reference_metadata"]["near_duplicate"], "edges": edges, "sensitivity": sens,
                                               "n_groups": int(comp.max()) + 1,
                                               "cross_type_groups": sum(len({m["class_id"] for m in meta if m["duplicate_group_id"] == g}) > 1
                                                                        for g in {m["duplicate_group_id"] for m in meta}),
                                               "cross_manufacturer_groups": sum(len({m["manufacturer"] for m in meta if m["duplicate_group_id"] == g}) > 1
                                                                                for g in {m["duplicate_group_id"] for m in meta})})
    write_json(out / "coverage_audit.json", cov)
    ranks = {}
    for name, key in (("CAKI-B0_I2I", "i2i"), ("CAKI-B1_I2T", "i2t"), ("CAKI-B2_R14", "r14")):
        ranks[name] = P.write_rankings(out / "rankings" / f"{name}.jsonl", a_.ids, a_.types, base[key])
    t1 = time.perf_counter()
    engine = engine_for(gal, txt, a_.types, cfg)
    need = P.needed_pairs(base)
    E = P.compute_evidence(engine, need, text=True)
    t_ev = time.perf_counter() - t1
    ev_sha = P.save_evidence(E, out / "evidence.npz")
    row_of = P.row_index(E)
    rot = P.rotated_top1(a_, cfg, out, len(a_.types))
    sig = P.query_signals(a_, base, E, row_of, None, rot)
    write_jsonl(out / "signals.jsonl", sig)
    avail = P.pair_availability(E, row_of, base, int(cfg["candidates"]["k"]))
    write_json(out / "pair_availability.json", avail)
    kb_after = P.kb_hash(kb_root)
    man = P.stamp("evidence", t0, {
        "identity": a_.identity, "reproduction": rep["checks"], "kb_v1_hash": {"before": kb_before, "after": kb_after,
                                                                               "unchanged": kb_before == kb_after},
        "frozen_rankings_unchanged": P.frozen_hashes(cfg), "reference_metadata_sha256": rm.metadata_hash(meta),
        "evidence": {"path": P.relpath(out / "evidence.npz"), "sha256": ev_sha, "rows": int(len(E["rows"])),
                     "unique_pairs": int(len({(int(x), int(y)) for _, x, y in E["rows"]})), "families": list(ev.FAM), "states": list(ev.STATES),
                     "rnd_matched_group_counts": {"matched": int(E["rnd_match"][0]), "total": int(E["rnd_match"][1])}},
        "rankings_sha256": ranks, "rotation_signal": rot is not None,
        "timing": {"prepare_s": round(t_prep, 2), "evidence_s": round(t_ev, 2), "evidence_ms_per_query": round(1000 * t_ev / len(a_.ids), 2),
                   "cached_subset_scores": len(engine._cache)},
        "complexity": {"n_refs": len(a_.refs), "n_types": len(a_.types), "n_texts": len(a_.texts), "candidate_pairs_k20": 190}})
    write_json(out / "manifest_evidence.json", man)
    print(f"evidence: {len(E['rows'])} query-pair rows, {man['evidence']['unique_pairs']} pairs, {t_ev:.1f}s; rotation signal: {rot is not None}; "
          f"structured-valid pairs (top 10): {avail['any_structured_valid_share']:.3f} -> {P.relpath(out)}")
    return 0


def cmd_fusion(a) -> int:
    cfg, kb_root, out = common(a)
    gate = P.gate_ok(resolve_path(a.gate) if a.gate else None, a.override_gate)
    t0 = time.perf_counter()
    a_, rep, comp, edges, sens, meta, gal, txt, base = prepare(cfg, kb_root, out)
    man_ev = read_json(out / "manifest_evidence.json")
    if sha256_file(out / "evidence.npz") != man_ev["evidence"]["sha256"]:
        raise SystemExit("evidence.npz differs from the one recorded by the evidence stage")
    E = P.load_evidence(out / "evidence.npz")
    row_of = P.row_index(E)
    rot = P.rotated_top1(a_, cfg, out, len(a_.types))
    arrays = V.variant_arrays(E)
    ctx = P.contexts(a_, base, rot, int(cfg["frozen"]["rrf_k"]))
    timing, info = {}, {}
    for vid, spec in V.VARIANTS.items():
        if spec.get("signal") == "rotation" and rot is None:
            info[vid] = {"status": "blocked", "reason": "rotated query features not encoded (run encode-rotations)"}
            continue
        t1 = time.perf_counter()
        res = [V.rerank(vid, q, row_of, arrays, int(cfg["candidates"]["k"])) for q in ctx]
        timing[vid] = round(1000 * (time.perf_counter() - t1) / len(ctx), 3)
        extra = [{k: v for k, v in r.items() if k != "ranking"} for r in res]
        sha = P.write_rankings(out / "variants" / f"{vid}.jsonl", a_.ids, a_.types, [r["ranking"] for r in res], extra)
        info[vid] = {"status": "ok", "name": spec["name"], "sha256": sha,
                     **({"queries_with_3_cycles": sum(r.get("three_cycles", 0) > 0 for r in res)} if spec["level"] == "pair" else {})}
    man = P.stamp("fusion", t0, {"gate": gate, "variants": info, "rerank_ms_per_query": timing, "evidence_sha256": man_ev["evidence"]["sha256"],
                                 "frozen_rankings_unchanged": P.frozen_hashes(cfg), "aliases": V.ALIASES, "primary": V.PRIMARY})
    write_json(out / "manifest_fusion.json", man)
    print(f"fusion: {sum(v['status'] == 'ok' for v in info.values())} variants -> {P.relpath(out / 'variants')}  ({gate['decision']})")
    return 0


def cmd_robustness(a) -> int:
    cfg, kb_root, out = common(a)
    gate = P.gate_ok(resolve_path(a.gate) if a.gate else None, a.override_gate)
    t0 = time.perf_counter()
    a_, rep, comp, edges, sens, meta, gal, txt, base0 = prepare(cfg, kb_root, out)
    k = int(cfg["frozen"]["rrf_k"])
    kc = int(cfg["candidates"]["k"])
    conds = RB.conditions(gal, list(cfg["robustness"]["seeds"]))
    desc = []
    for c in conds:
        t1 = time.perf_counter()
        g2 = RB.apply(gal, c, len(a_.types))
        s_i2i = scoring.i2i_type_scores(g2.S_top, g2.S_side, g2.type_idx, len(a_.types))
        base = P.rankings_from(s_i2i, base0["s_i2t"], a_.types, k)
        eng = engine_for(g2, None, a_.types, cfg)
        need = P.needed_pairs({"r14": base["r14"], "i2i": base["i2i"], "i2t": base["i2t"]}, k_pairs=kc)
        E = P.compute_evidence(eng, need, text=False)
        row_of = P.row_index(E)
        arrays = {vid: {"i2i": V.pair_arrays(V.VARIANTS[vid]["i2i"], E), "i2t": None} for vid in ("CAKI-06", "CAKI-08")}
        ctx = P.contexts(a_, base, None, k)
        key = c["id"] + ("" if c["seed"] is None else f"_{c['seed']}")
        d = out / "robustness" / key
        P.write_rankings(d / "CAKI-B0_I2I.jsonl", a_.ids, a_.types, base["i2i"])
        P.write_rankings(d / "CAKI-B1_I2T.jsonl", a_.ids, a_.types, base["i2t"])
        P.write_rankings(d / "CAKI-00.jsonl", a_.ids, a_.types, base["r14"])
        for vid in ("CAKI-06", "CAKI-08"):
            P.write_rankings(d / f"{vid}.jsonl", a_.ids, a_.types, [V.rerank(vid, q, row_of, arrays, kc)["ranking"] for q in ctx])
        rel = ev.reliability(E["counts"], V.STRUCT, 2.0)
        rows10 = [row_of[(qi, min(x, y), max(x, y))] for qi, o in enumerate(base["r14"]) for i, x in enumerate(o[:kc]) for y in o[i + 1:kc]]
        desc.append({**RB.describe(gal, g2, c), "key": key, "reliability_available_share": round(float(rel["available"][rows10].mean()), 6),
                     "elapsed_s": round(time.perf_counter() - t1, 2)})
        print(f"{key}: {desc[-1]['n_references']} refs, {desc[-1]['types_without_references']} types without references, "
              f"reliability available {desc[-1]['reliability_available_share']:.3f}")
    write_json(out / "robustness" / "conditions.json", desc)
    write_json(out / "manifest_robustness.json", P.stamp("robustness", t0, {"gate": gate, "n_conditions": len(desc),
                                                                            "frozen_rankings_unchanged": P.frozen_hashes(cfg)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["encode-rotations", "evidence", "fusion", "robustness"])
    ap.add_argument("--config", default=A.CONFIG)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root (type cards, KB v1)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--device", default=None, help="encode-rotations: torch device (default: the stage-3 setting, auto)")
    ap.add_argument("--out", default=P.OUT)
    ap.add_argument("--gate", default=None, help="fusion / robustness: the go / no-go decision written by eval_phase7a_caki.py")
    ap.add_argument("--override-gate", default=None, help="run after a NO-GO on the project owner's explicit decision (reason recorded)")
    a = ap.parse_args()
    return {"encode-rotations": cmd_encode_rotations, "evidence": cmd_evidence, "fusion": cmd_fusion, "robustness": cmd_robustness}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
