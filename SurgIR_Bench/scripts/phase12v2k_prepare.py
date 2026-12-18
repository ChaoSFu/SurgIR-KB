#!/usr/bin/env python3
"""Phase 12 (V2K) preparation on the Mac: part-level knowledge index and audit, GT-free inference manifest, frozen candidates,
Qwen call plan. No model call. Reads no label except the evaluation-only coverage counts of the audit (marked).

  python scripts/phase12v2k_prepare.py index        # retrieval/phase12v2k/knowledge_index.json (local) + ../reports/phase12v2k_knowledge_audit.{json,md}
  python scripts/phase12v2k_prepare.py manifest     # inference manifest (stage A 28 items, stage B dev_v2 unique images, controls) + candidates + call plan
  python scripts/phase12v2k_prepare.py all
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402
from surgir_bench.v2k import vocab as V  # noqa: E402

CONFIG = "configs/phase12v2k.yaml"


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def taxonomy(c):
    tax = bp1tax.load(resolve_path(c["knowledge"]["taxonomy"]))
    members = defaultdict(list)
    for kb, e in tax["eval_type"].items():
        members[e].append(kb)
    return tax, {e: sorted(v) for e, v in members.items()}


def load_index(c) -> dict:
    return read_json(resolve_path(c["outputs"]["index_local"]))


def cmd_index(c) -> int:
    K = c["knowledge"]
    tax, members = taxonomy(c)
    types = sorted(t["type_id"] for t in tax["types"])
    kb3 = {k: list(read_jsonl(resolve_path(p))) for k, p in K["kb3_releases"].items()}
    idx = KI.build(list(read_jsonl(resolve_path(K["kb1_attribute_index"]))), kb3, list(read_jsonl(resolve_path(K["kb12"]))),
                   list(read_jsonl(resolve_path(K["type_cards"]))), types)
    idx["inputs"] = {k: sha256_file(resolve_path(v)) for k, v in (("kb1_attribute_index", K["kb1_attribute_index"]), ("kb12", K["kb12"]),
                                                                   ("type_cards", K["type_cards"]), ("taxonomy", K["taxonomy"]))} | \
                    {k: sha256_file(resolve_path(v)) for k, v in K["kb3_releases"].items()}
    idx["index_sha256"] = KI.index_hash({k: v for k, v in idx.items() if k != "index_sha256"})
    out = resolve_path(c["outputs"]["index_local"])
    write_json(out, idx)
    a = KI.audit(idx, types)
    # ---- evaluation types used by UFG-SIC (the 24 dev / test types) and top-10 coverage of the frozen candidates (GT-free)
    evals = sorted({tax["eval_type"][t] for t in types})
    ek = {e: KI.eval_knowledge(idx, e, members.get(e, [e])) for e in evals}
    a["eval_types"] = len(evals)
    a["eval_type_part_coverage"] = {p: round(sum(any(KI.matchable(f) and f["part"] == p for f in ek[e]["facts"]) for e in evals) / len(evals), 4) for p in V.PARTS}
    a["source_counts"] = dict(Counter(s for t in types for f in idx["types"][t]["facts"] for s in f["source"].split("+")))
    a["vocab_fact_share"] = round(sum(f["vocab"] for t in types for f in idx["types"][t]["facts"] if KI.matchable(f)) /
                                  max(1, sum(KI.matchable(f) for t in types for f in idx["types"][t]["facts"])), 4)
    cand = resolve_path(c["outputs"]["candidates"])
    if cand.exists():
        C = read_json(cand)
        for setting in ("top", "dual"):
            rows = [r for r in C["records"].values() if setting in r]
            if not rows:
                continue
            kc, comp, diff = [], [], []
            for r in rows:
                cs = r[setting]["top_k"]
                kc.append(sum(any(KI.matchable(f) for f in ek.get(e, {"facts": []})["facts"]) for e in cs) / len(cs))
                parts = [p for p in V.PARTS if sum(bool(KI.texts(ek[e])["K03"].get(p)) for e in cs if e in ek) >= 2]
                comp.append(len(parts) > 0)
                st = [KI.structured(ek[e]) for e in cs if e in ek]
                keys = {k for s in st for k in s}
                dk = [k for k in keys if len([s for s in st if s.get(k)]) >= 2 and len({frozenset(s[k]) for s in st if s.get(k)}) >= 2]
                diff.append(len(dk) / max(1, len(keys)))
            a[f"top10_{setting}"] = {"records": len(rows), "candidates_with_matchable_knowledge": round(sum(kc) / len(kc), 4),
                                     "records_with_a_comparable_part": round(sum(comp) / len(comp), 4),
                                     "share_of_documented_attributes_that_differ": round(sum(diff) / len(diff), 4)}
    a.update({"created_at": utc_now(), "index_version": idx["version"], "index_sha256": idx["index_sha256"], "git": git_info(),
              "limits": ["no KB source documents the joint for most types; KB v1 has no joint attribute",
                         "absent knowledge is never read as an absent attribute",
                         "product / manufacturer facts are indexed but never matched",
                         "P03 Kelly / Crile serration knowledge is kept unchanged as a historical diagnostic case"]})
    write_json(resolve_path(c["outputs"]["public_audit"]), a)
    md = ["# Phase 12 (V2K) knowledge index audit", "", f"Index {idx['version']} `{idx['index_sha256'][:12]}`; {a['n_types']} KB types, {a['eval_types']} evaluation types.", "",
          "| part | KB types with matchable knowledge | coverage | evaluation-type coverage |", "|---|---|---|---|"]
    md += [f"| {p} | {a['types_with_matchable_knowledge_per_part'][p]} | {a['part_coverage'][p]:.1%} | {a['eval_type_part_coverage'][p]:.1%} |" for p in V.PARTS]
    md += ["", f"Facts by level: {a['facts_by_level']}; type-level share {a['type_level_share']:.1%}; vocabulary (structured) share of matchable facts {a['vocab_fact_share']:.1%}.",
           f"Matchable facts per type: {a['matchable_facts_per_type']['min']} / {a['matchable_facts_per_type']['median']} / {a['matchable_facts_per_type']['max']} (min / median / max); "
           f"types without any: {len(a['matchable_facts_per_type']['zero'])}."]
    for s in ("top", "dual"):
        if f"top10_{s}" in a:
            t = a[f"top10_{s}"]
            md.append(f"Frozen F-T02 top 10 ({s}, {t['records']} records): candidates with matchable knowledge {t['candidates_with_matchable_knowledge']:.1%}; "
                      f"records with a comparable part {t['records_with_a_comparable_part']:.1%}; documented attributes that differ {t['share_of_documented_attributes_that_differ']:.1%}.")
    md += ["", "Limits: " + "; ".join(a["limits"]) + "."]
    resolve_path(c["outputs"]["public_audit"]).with_suffix(".md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: a[k] for k in ("part_coverage", "facts_by_level", "type_level_share")}, indent=1))
    return 0


def grounding_rows(c) -> dict:
    out = {}
    for split, d in c["inputs"]["grounding_cache"].items():
        idx = {q["sha256"]: q["id"] for q in read_json(resolve_path(d) / "query_index.json")["images"]}
        rows = {r["id"]: r for r in read_json(resolve_path(d) / "pilot_parsed_a2.json")["rows"]}
        for sh, qid in idx.items():
            if qid in rows:
                out[sh] = (split, qid, rows[qid])
    return out


def crop_of(top: dict, gr: dict, root: Path, cc: dict) -> dict:
    g = gr.get(top["sha256"])
    if not g:
        return {"box": None, "why": "no grounding row for this TopCam sha256 (fallback: no crop call, V02 = V01 working end)"}
    split_g, qid, grow = g
    box, why = IN.grounding_box(grow)
    if not box:
        return {"box": None, "why": why}
    img = IN.load_clean(root / top["path"])
    W, H = img.size
    cb = IN.crop_box(box, W, H, float(cc["margin"]))
    native, _ = IN.make_crop(img, cb, int(cc["sent_long_side"]))
    return {"box": cb, "native_size": list(native.size), "native_pixel_sha256": IN.pixel_sha256(native),
            "touches_border": IN.touches_border(box, W, H, int(cc["border_touch_px"])), "source": f"grounding cache ({split_g}) {qid}"}


def cmd_manifest(c, root: Path) -> int:
    tax, members = taxonomy(c)
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(c["inputs"]["questions"]))}
    gr = grounding_rows(c)
    images, records = {}, {}

    def add(sample_id: str, split: str, stage: str, top: dict, side: dict | None, crop: dict | None):
        k = top["sha256"]
        if k not in images:
            images[k] = {"top": {"path": top["path"], "sha256": top["sha256"]}, "crop": crop if crop is not None else crop_of(top, gr, root, c["inputs"]["crop"])}
        rec = records.setdefault(sample_id, {"sample_id": sample_id, "split": split, "stages": [], "top": k, "side": None})
        if stage not in rec["stages"]:
            rec["stages"].append(stage)
        if side:
            rec["side"] = side["sha256"]
            images.setdefault("side:" + side["sha256"], {"side": {"path": side["path"], "sha256": side["sha256"]}})

    # stage A: the frozen Phase 11B items (top / crop / side already audited there)
    m11 = read_json(resolve_path(c["stages"]["A"]["manifest"]))
    for it in m11["items"]:
        side = it["side"] if (it.get("side") or {}).get("ok") else None
        add(it["sample_id"], it["split"], "A", it["top"], side, {k: v for k, v in (it.get("crop") or {}).items()})
    # stage B: dev_v2 (one call per unique image)
    sl = read_json(resolve_path(c["stages"]["B"]["split"]))
    if len(sl["sample_ids"]) != int(c["stages"]["B"]["n"]):
        raise SystemExit("dev_v2 list size changed")
    for s in sl["sample_ids"]:
        v = {im["view"]: im for im in qs[s]["images"]}
        add(s, "dev", "B", v["topCam"], v.get("sideView"), None)
    for k, im in images.items():
        for view in ("top", "side"):
            if view in im and sha256_file(root / im[view]["path"]) != im[view]["sha256"]:
                raise SystemExit(f"{k}: image file differs from its sha256")
    tops = sorted(k for k in images if not k.startswith("side:"))
    dev_tops = sorted({records[s]["top"] for s in sl["sample_ids"]})
    controls = [{"id": f"{kind}:{t}", "kind": kind, "of": t} for t in dev_tops[: int(c["stages"]["controls"]["n_images"])] for kind in c["stages"]["controls"]["kinds"]]
    man = {"schema": "phase12v2k-manifest/v1", "created_at": utc_now(), "contains_answer": False, "config_sha256": sha256_file(resolve_path(CONFIG)),
           "note": "image paths are used to load pixels only; no path, file name, label or candidate reaches the model",
           "images": images, "records": records, "controls": controls, "crop": c["inputs"]["crop"]}
    write_json(resolve_path(c["outputs"]["manifest"]), man)
    # ---- frozen candidates per record and setting (top 10 evaluation types), GT-free
    C = {"schema": "phase12v2k-candidates/v1", "created_at": utc_now(), "top_k": int(c["candidates"]["top_k"]), "sources": {}, "records": {}}
    for setting, gens in c["candidates"]["settings"].items():
        for gen, by_split in gens.items():
            for split, p in by_split.items():
                pth = resolve_path(p)
                if not pth.exists():
                    continue
                C["sources"][f"{setting}/{gen}/{split}"] = {"path": p, "sha256": sha256_file(pth)}
                rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(pth)}
                for s, rec in records.items():
                    if rec["split"] != split or s not in rk:
                        continue
                    seq = U.as_eval_types(rk[s], tax)
                    C["records"].setdefault(s, {}).setdefault(setting, {}) if gen != c["candidates"]["generator"] else None
                    entry = {"top_k": seq[: C["top_k"]], "full": seq, "generator": gen}
                    if gen == c["candidates"]["generator"]:
                        C["records"].setdefault(s, {})[setting] = entry
                    else:
                        C["records"].setdefault(s, {}).setdefault("alternatives", {})[f"{setting}/{gen}"] = {"top_k": entry["top_k"]}
    C["members"] = {e: members.get(e, [e]) for r in C["records"].values() for st in ("top", "dual") if st in r for e in r[st]["top_k"]}
    write_json(resolve_path(c["outputs"]["candidates"]), C)
    n_crop = sum(1 for k in tops if (images[k].get("crop") or {}).get("box"))
    sides = [k for k in images if k.startswith("side:")]
    plan = {"created_at": utc_now(), "unique_topcam_images": len(tops), "unique_sideview_images": len(sides),
            "records": {"A": sum("A" in r["stages"] for r in records.values()), "B": sum("B" in r["stages"] for r in records.values())},
            "calls": {"top": len(tops), "crop": n_crop, "side": len(sides), "controls": len(controls)},
            "crop_fallback_no_box": len(tops) - n_crop, "total_calls": len(tops) + n_crop + len(sides) + len(controls),
            "note": "one call per unique image and call kind; V02 / V03 reuse the V01 top call; re-runs hit the cache"}
    write_json(resolve_path(c["outputs"]["public_plan"]), plan)
    print(json.dumps(plan, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["index", "manifest", "all"])
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    a = ap.parse_args()
    c = cfg()
    if a.step in ("manifest", "all"):
        cmd_manifest(c, resolve_path(a.dataset_root))
    if a.step in ("index", "all"):
        cmd_index(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
