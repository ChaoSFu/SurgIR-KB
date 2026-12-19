#!/usr/bin/env python3
"""Phase 13 (CCEM) preparation on the Mac: GT-free manifest (records, frozen TopCam top 10, one reference image per query and
candidate, anonymous knowledge cards, controls) and the call plan. No model call; reads no label.

  python scripts/phase13_prepare.py [--stage-c-split <split.json> --stage-c-features <query_features.npz>]
  -> retrieval/phase13/manifest.json (local), ../reports/phase13_call_plan.json, ../reports/phase13_reference_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import git_info, load_yaml, read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.ccem import cards as K  # noqa: E402
from surgir_bench.ccem import prompts as P  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402

CONFIG = "configs/phase13.yaml"


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def flags(x) -> list:
    if isinstance(x, list):
        return x
    import ast
    return list(ast.literal_eval(x)) if x else []


def query_features(paths: dict) -> dict:
    out = {}
    for p in paths.values():
        z = np.load(resolve_path(p), allow_pickle=False)
        for s, v in zip(z["sha"].tolist(), z["raw"]):
            out[str(s)] = np.asarray(v, dtype=np.float32)
    return out


def jobs(man: dict, c: dict, stage: str, views: list[str], modes: list[str], controls: bool = False) -> list[dict]:
    """Unique calls of a stage: (view, mode, query, candidate[, control]). C01 is skipped for a candidate without knowledge."""
    out, seen = [], set()
    recs = sorted((r for r in man["records"].values() if stage in r["stages"]), key=lambda r: r["sample_id"])
    for r in recs:
        for view in views:
            if view == "V02" and not r.get("side"):
                continue
            for mode in modes:
                for i, e in enumerate(r["candidates"]):
                    if mode == "C01" and not man["cards"][e]["n_facts"]:
                        continue
                    j = {"view": view, "mode": mode, "top": r["top"], "side": r.get("side") if view == "V02" else None, "candidate": e, "control": None}
                    k = json.dumps(j, sort_keys=True)
                    if k not in seen:
                        seen.add(k)
                        out.append(j)
    if controls:
        ids = sorted(s for s, r in man["records"].items() if "A" in r["stages"])
        for pos in c["controls"]["items"]:
            r = man["records"][ids[pos]]
            for kind, spec in c["controls"]["kinds"].items():
                for i, e in enumerate(r["candidates"]):
                    nxt = r["candidates"][(i + 1) % len(r["candidates"])]
                    out.append({"view": "V01", "mode": spec["mode"], "top": r["top"], "side": None, "candidate": e,
                                "control": {"kind": kind, "query": spec.get("query"), "reference_of": nxt if spec.get("reference") else None,
                                            "knowledge_of": nxt if spec.get("knowledge") else None, "sample_id": r["sample_id"]}})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage-c-split", help="future independent split (sample_ids); prepared only, never run without --allow-stage-c")
    ap.add_argument("--stage-c-features", help="query_features.npz (raw, sha) of the stage C TopCam images")
    a = ap.parse_args()
    c = cfg()
    vb = load_yaml(resolve_path(c["base"]["v2k_config"]))
    vman = read_json(resolve_path(c["base"]["v2k_manifest"]))
    C = read_json(resolve_path(c["base"]["v2k_candidates"]))
    idx = read_json(resolve_path(c["base"]["v2k_index"]))
    from surgir_bench.retrieval import frozen_r14 as F
    A = F.load_assets(resolve_path(c["references"]["kb_root"]), own_cache=None)
    reps, R, n_ang = A["fkb"].reps, np.asarray(A["R"], dtype=np.float32), len(A["angles"])
    qf = query_features(c["references"]["query_features"] | ({"C": a.stage_c_features} if a.stage_c_features else {}))
    audit = {}
    ap10 = resolve_path(c["references"]["audit_10b9"])
    if ap10.exists():
        for x in read_json(ap10)["references"]:
            audit[x["index"]] = x
    all_names = [n for t in idx["types"].values() for n in [t.get("name") or "", *(t.get("aliases") or [])]]
    all_names += [t.split(":", 1)[1].replace("_", " ") for t in idx["types"]]
    setting = c["candidates"]["setting"]
    records, sel, used_refs = {}, {}, Counter()
    for s, r in sorted(vman["records"].items()):
        cand = C["records"][s][setting]
        records[s] = {"sample_id": s, "split": r["split"], "stages": list(r["stages"]), "top": r["top"], "side": r["side"],
                      "candidates": cand["top_k"], "full": cand["full"]}
    if a.stage_c_split:
        raise SystemExit("stage C manifests are built by a future protocol amendment (records, pairs and candidates of the new split)")
    cards = {}
    for s, r in records.items():
        q = qf.get(r["top"])
        if q is None:
            raise SystemExit(f"{s}: no frozen query feature for its TopCam image")
        for e in r["candidates"]:
            mem = C["members"].get(e, [e])
            rows = [i for i, t in enumerate(A["ref_types"]) if t in mem]
            if not rows:
                raise SystemExit(f"{e}: no reference image")
            sel.setdefault(r["top"], {})[e] = K.select_reference(q, R, rows, n_ang)
            if e not in cards:
                cards[e] = K.card(KI.eval_knowledge(idx, e, mem), all_names)
    refs = {}
    for t, d in sel.items():
        for e, x in d.items():
            i = x["ref_index"]
            used_refs[i] += 1
            if i not in refs:
                rp = reps[i]
                au = audit.get(i, {})
                refs[i] = {"index": i, "image_id": rp["image_id"], "type_id": rp["type_id"], "path": rp["kb_local_path"], "sha256": rp["sha256"],
                           "modality": rp["modality"], "source_type": rp["source_type"], "product_ids": rp["product_ids"], "n_type_images": rp["n_type_images"],
                           "flags_10b9": au.get("flags"), "eval_type_10b9": au.get("eval_type"), "size": au.get("size")}
    leak = [e for e, cd in cards.items() for p in cd["parts"].values() for x in p if "[instrument]" in x["text"]]
    man = {"schema": "phase13-manifest/v1", "created_at": utc_now(), "contains_answer": False, "config_sha256": sha256_file(resolve_path(CONFIG)),
           "note": "paths load pixels only; no path, file name, label, class name or rank reaches the model",
           "images": {k: v for k, v in vman["images"].items()}, "records": records, "selection": sel, "references": {str(k): v for k, v in refs.items()},
           "cards": cards, "controls_cfg": c["controls"], "kb_root_relative": c["references"]["kb_root"],
           "inputs": {"v2k_manifest": sha256_file(resolve_path(c["base"]["v2k_manifest"])), "v2k_candidates": sha256_file(resolve_path(c["base"]["v2k_candidates"])),
                      "v2k_index": idx["index_sha256"], "reference_features": A["identity"]["reference_features"], "fineg_kb": A["identity"]["fineg_kb"]}}
    man["records"] = {s: r for s, r in records.items()}
    write_json(resolve_path(c["outputs"]["manifest"]), man)
    # ---- call plan (counts only) and timing at the measured Phase 12 decoding speed
    spt = float(c["timing"]["measured_seconds_per_output_token"])
    tok = c["timing"]["assumed_output_tokens"]
    plan = {"created_at": utc_now(), "records": {st: sum(st in r["stages"] for r in records.values()) for st in ("A", "B")},
            "unique_topcam": {st: len({r["top"] for r in records.values() if st in r["stages"]}) for st in ("A", "B")},
            "candidates_per_record": int(c["candidates"]["top_k"]), "candidates_without_knowledge": sum(not cards[e]["n_facts"] for e in cards),
            "calls": {}, "note": "one call per (view, mode, query image(s), candidate); stage B reuses the stage A calls of the 12 dev items; "
                                 "C01 is skipped for a candidate without visual knowledge; hours = calls x assumed output tokens x measured s/token "
                                 "(Phase 12, single image) - the smoke test measures the real multi-image cost"}
    jA = {}
    for st in ("A", "B"):
        for view in ("V01", "V02"):
            for mode in ("C01", "C02", "C03"):
                js = jobs(man, c, st, [view], [mode])
                jA[(st, view, mode)] = js
                plan["calls"][f"{st}/{view}/{mode}"] = {"calls": len(js), "hours": round(len(js) * tok[mode] * spt / 3600, 2)}
    keyA = {json.dumps(j, sort_keys=True) for v in ("V01",) for m in ("C01", "C02", "C03") for j in jA[("A", v, m)]}
    plan["calls"]["B/V01 new after A"] = {"calls": sum(json.dumps(j, sort_keys=True) not in keyA for m in ("C01", "C02", "C03") for j in jA[("B", "V01", m)])}
    ctl = [j for j in jobs(man, c, "A", ["V01"], [], controls=True)]
    plan["calls"]["A/controls"] = {"calls": len(ctl), "hours": round(len(ctl) * tok["C03"] * spt / 3600, 2)}
    plan["stage_A_V01_all_modes"] = {"calls": sum(len(jA[("A", "V01", m)]) for m in ("C01", "C02", "C03")),
                                     "hours": round(sum(len(jA[("A", "V01", m)]) * tok[m] for m in ("C01", "C02", "C03")) * spt / 3600, 2)}
    plan["prompt_version"] = P.PROMPT_VERSION
    write_json(resolve_path(c["outputs"]["public_plan"]), plan)
    # ---- reference audit (aggregates)
    fl = Counter(f for i in refs for f in flags(refs[i]["flags_10b9"]))
    ra = {"created_at": utc_now(), "rule": c["references"]["rule"], "query_candidate_pairs": sum(len(d) for d in sel.values()),
          "distinct_references_used": len(refs), "of_kb_references": len(reps),
          "modality": dict(Counter(refs[i]["modality"] for i in refs)), "source_type": dict(Counter(refs[i]["source_type"] for i in refs)),
          "flags_10b9_among_used": dict(fl), "used_references_with_any_10b9_flag": sum(bool(flags(refs[i]["flags_10b9"])) for i in refs),
          "eval_type_differs_from_10b9_mapping": sum(1 for i in refs if refs[i]["eval_type_10b9"] and refs[i]["eval_type_10b9"] not in
                                                     {e for e in cards if refs[i]["type_id"] in C["members"].get(e, [e])}),
          "candidate_types_with_one_reference_only": sum(1 for e in cards if sum(t in C["members"].get(e, [e]) for t in A["ref_types"]) == 1),
          "cards": {"candidate_types": len(cards), "without_visual_knowledge": sum(not cards[e]["n_facts"] for e in cards),
                    "mean_facts": round(float(np.mean([cards[e]["n_facts"] for e in cards])), 2), "texts_with_a_scrubbed_name": len(set(leak))},
          "human_review_10b9": "pending (risks recorded, nothing filtered)", "git": git_info()}
    write_json(resolve_path(c["outputs"]["public_reference_audit"]), ra)
    print(json.dumps({"plan": plan["calls"], "stage_A_V01_all_modes": plan["stage_A_V01_all_modes"], "references": {k: ra[k] for k in ("distinct_references_used", "used_references_with_any_10b9_flag")},
                      "cards": ra["cards"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
