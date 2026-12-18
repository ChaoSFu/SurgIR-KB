#!/usr/bin/env python3
"""Phase 11A.2 preparation on the Mac (docs/phase11b_protocol.md). No model inference.

  python scripts/phase11a2_prepare.py audit-review   # integrity of the researcher's AI-assisted human review export
  python scripts/phase11a2_prepare.py kb             # KB v1.2 (KB v1.1 + configs/phase11a2_knowledge_revision.yaml)
  python scripts/phase11a2_prepare.py inputs         # SideView pairing audit, native crops, the inference manifest (no answer)
  python scripts/phase11a2_prepare.py all

The answer key is read through a field whitelist (items.key_fields_read): candidates, split, sample_id and top_sha256 only.
SideView images come from the dataset's own pairing record (benchmark/questions.jsonl), never from labels or neighbours.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))

from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.kave import knowledge as K  # noqa: E402
from surgir_bench.kave import parse as PA  # noqa: E402
from surgir_bench.kave import prompts as PR  # noqa: E402

CONFIG = "configs/phase11b.yaml"
GT_FIELDS = {"answer", "gt_eval_type", "kind"}           # never read, never written
KEY_EXCLUDED = GT_FIELDS | {"pair"}


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def overlay(c: dict) -> dict:
    return load_yaml(resolve_path(c["knowledge"]["revision"]))


def sha_file(p) -> str:
    return sha256_file(resolve_path(p))


def key_items(c: dict) -> dict:
    """{item id: whitelisted fields}. Raises if a non-whitelisted field would be needed."""
    K_ = read_json(resolve_path(c["items"]["key"]))["items"]
    allowed = set(c["items"]["key_fields_read"])
    if allowed & KEY_EXCLUDED:
        raise SystemExit("key_fields_read must not contain GT fields")
    return {i: {f: v[f] for f in allowed} for i, v in K_.items()}


def pair_items(c: dict, cards: dict) -> dict:
    """{pair: [item ids]} - items whose two candidates are exactly the pair's evaluation types (as 11A.1)."""
    ki = key_items(c)
    out = {}
    for pid in c["items"]["pairs"]:
        m = cards[pid]["evaluation_type_mapping"]
        want = {m["a"], m["b"]}
        out[pid] = sorted(i for i, v in ki.items() if set(v["candidates"].values()) == want)
        if len(out[pid]) != c["items"]["expected_items"][pid]:
            raise SystemExit(f"{pid}: {len(out[pid])} items, expected {c['items']['expected_items'][pid]}")
    return out


# ---------------------------------------------------------------------------------------------------------------------------
def cmd_audit_review(c: dict) -> int:
    ov = overlay(c)
    rv_path = resolve_path(ov["review"]["file"])
    if not rv_path.exists():
        raise SystemExit(f"review file missing: {rv_path} (copy the researcher's export there)")
    review = read_json(rv_path)
    v11 = read_jsonl(resolve_path(ov["base_kb"]))
    a = K.audit_review(review, v11, ov["review"]["expect"])
    cards = {x["pair_id"]: x for x in v11}
    pilot = set(ov["pilot_pairs"])
    # summary of the TopCam (E01) observations, counted per pair / attribute; no item ids, no GT
    attrs = K.attr_index(v11)
    summ = collections.defaultdict(lambda: collections.Counter())
    for v in review["visual"]:
        B = v["review"]["B"]
        st = {n: x["value"] for n, x in B["states"].items()}
        summ[f"{v['pair']}.jaw_state"][st.get("jaw_state")] += 1
        for an, o in B["obs"].items():
            ok, _ = (lambda r: (not r and o["value"] != "unknown", r))(K.check_observation(attrs[an], o, st, cards[v["pair"]]["unknown_reasons"]))
            summ[an]["definitive" if ok else f"unknown:{o.get('unknown_reason')}"] += 1
    out = {"schema": "phase11a2-review-audit/v1", "created_at": utc_now(), "review_file_sha256": sha256_file(rv_path),
           "review_schema": review.get("schema"), "annotation_source": review.get("annotation_source"), "reviewer": review.get("reviewer"),
           "page_manifest_sha256": review.get("page_manifest_sha256"), **a,
           "e01_topcam_summary": {k: dict(v) for k, v in sorted(summ.items())}, "pilot_pairs": sorted(pilot)}
    write_json(resolve_path(c["outputs"]["review_audit"]), out)
    print(f"review audit: {'OK' if a['ok'] else 'PROBLEMS'} - {a['n_knowledge']} knowledge, {a['n_visual']} items, "
          f"{a['n_observations']} observations, {len(a['consistency_violations'])} violations")
    for p in a["problems"]:
        print("  -", p)
    return 0 if a["ok"] else 2


def cmd_kb(c: dict) -> int:
    ov = overlay(c)
    review = read_json(resolve_path(ov["review"]["file"]))
    v11 = read_jsonl(resolve_path(ov["base_kb"]))
    a = K.audit_review(review, v11, ov["review"]["expect"])
    if not a["ok"]:
        raise SystemExit("review audit failed - run audit-review")
    cards, version, record = K.build_v12(v11, ov, review, utc_now())
    version["inputs"] = {"base_kb_sha256": sha_file(ov["base_kb"]), "overlay_sha256": sha_file(c["knowledge"]["revision"]),
                         "review_file_sha256": sha256_file(resolve_path(ov["review"]["file"]))}
    write_jsonl(resolve_path(c["knowledge"]["kb_public"]), cards)
    write_json(resolve_path(c["knowledge"]["version"]), version)
    write_json(resolve_path(c["knowledge"]["review_record"]), record)
    print(f"KB v1.2: {version['knowledge_version_hash'][:12]} (base {version['base_knowledge_version_hash'][:12]}); "
          f"{sum(1 for r in record['attributes'] if r['in_pilot'])} pilot attributes; VERIFIED 0")
    for r in record["attributes"]:
        print(f"  {r['attribute_id']:32s} {r['role_v12']:24s} use={r['decision_use']:12s} pilot={r['in_pilot']}")
    return 0


def load_v12(c: dict) -> tuple[dict, dict]:
    cards = {x["pair_id"]: x for x in read_jsonl(resolve_path(c["knowledge"]["kb_public"]))}
    ver = read_json(resolve_path(c["knowledge"]["version"]))
    if K.knowledge_version_hash(list(cards.values())) != ver["knowledge_version_hash"]:
        raise SystemExit("KB v1.2 file does not match its version hash - rerun kb")
    return cards, ver


def grounding_rows(c: dict) -> dict:
    out = {}
    for split, d in c["inputs"]["grounding_cache"].items():
        idx = {q["sha256"]: q["id"] for q in read_json(resolve_path(d) / "query_index.json")["images"]}
        rows = {r["id"]: r for r in read_json(resolve_path(d) / "pilot_parsed_a2.json")["rows"]}
        for sh, qid in idx.items():
            if qid in rows:
                out[sh] = (split, qid, rows[qid])
    return out


def baseline_ranks(c: dict) -> dict:
    out = {}
    for split, p in c["inputs"]["baseline"]["rankings"].items():
        for r in read_jsonl(resolve_path(p)):
            out[(split, r["sample_id"])] = r["ranking"]
    return out


def folder_merge() -> dict:
    audit = read_json(resolve_path("benchmark/dataset_audit.json"))
    same = collections.defaultdict(set)
    for grp in audit["duplicates"]["exact_duplicate_groups"]:
        ks = {(p.split("/")[0].replace("_tray_images_fgvc12", ""), p.split("/")[1]) for p in grp}
        for k in ks:
            same[k] |= ks
    return same


def cmd_inputs(c: dict, dataset_root: Path) -> int:
    from PIL import Image
    cards, ver = load_v12(c)
    ov = overlay(c)
    groups = pair_items(c, cards)
    ki = key_items(c)
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(c["inputs"]["benchmark_questions"]))}
    gr = grounding_rows(c)
    bl = baseline_ranks(c)
    same = folder_merge()
    type_cards = read_jsonl(resolve_path(ov["general_knowledge"]["source"]))
    crop_cfg = c["inputs"]["crop"]
    crops_dir = resolve_path(c["outputs"]["crops_dir"])
    crops_dir.mkdir(parents=True, exist_ok=True)
    items, local, problems = [], [], []
    for pid, ids in groups.items():
        card = cards[pid]
        m = card["evaluation_type_mapping"]
        kb = {m["a"]: card["candidate_a_kb_types"], m["b"]: card["candidate_b_kb_types"]}
        names = {m["a"]: card["candidate_definitions"]["a"]["kb_name"][0], m["b"]: card["candidate_definitions"]["b"]["kb_name"][0]}
        gen = K.general_texts(type_cards, [kb[m["a"]][0], kb[m["b"]][0]], ov["general_knowledge"]["exclude_attributes"])
        for iid in ids:
            k = ki[iid]
            q = qs.get(k["sample_id"])
            row = {"id": iid, "pair": pid, "checks": {}}
            if q is None:
                problems.append(f"{iid}: sample not in questions.jsonl")
                continue
            views = {im["view"]: im for im in q["images"]}
            top, side = views.get("topCam"), views.get("sideView")
            ck = row["checks"]
            ck["one_top_one_side"] = top is not None and side is not None and len(q["images"]) == 2
            if not ck["one_top_one_side"]:
                problems.append(f"{iid}: pairing record incomplete")
                continue
            tp, sp = Path(top["path"]), Path(side["path"])
            ck["same_tray_and_class_folder"] = tp.parts[:2] == sp.parts[:2]
            ck["same_pair_prefix"] = tp.name.split("_topCam")[0] == sp.name.split("_sideView")[0]
            ck["top_sha_matches_key"] = top["sha256"] == k["top_sha256"]
            recs = {}
            for view, im in (("top", top), ("side", side)):
                p = dataset_root / im["path"]
                ok_file = p.exists() and sha256_file(p) == im["sha256"]
                ck[f"{view}_file_sha256"] = ok_file
                size, mode, decodes = None, None, False
                if p.exists():
                    try:
                        with Image.open(p) as x:
                            x.load()
                            size, mode, decodes = list(x.size), x.mode, True
                    except Exception:  # noqa: BLE001
                        decodes = False
                ck[f"{view}_decodes"] = decodes
                recs[view] = {"path": im["path"], "sha256": im["sha256"], "size": size, "mode": mode}
            side_ok = all(ck[x] for x in ("one_top_one_side", "same_tray_and_class_folder", "same_pair_prefix", "side_file_sha256", "side_decodes"))
            recs["side"]["ok"] = side_ok
            # crop from the cached working-end box (by TopCam sha256)
            crop = {}
            g = gr.get(top["sha256"])
            if g and ck["top_decodes"]:
                split_g, qid, grow = g
                box, why = IN.grounding_box(grow)
                if box:
                    img = IN.load_clean(dataset_root / top["path"])
                    W, H = img.size
                    cb = IN.crop_box(box, W, H, float(crop_cfg["margin"]))
                    native, sent = IN.make_crop(img, cb, int(crop_cfg["sent_long_side"]))
                    native.save(crops_dir / f"{iid}_crop.png")
                    crop = {"box": cb, "working_end_box": [round(x, 1) for x in box], "native_size": list(native.size),
                            "sent_size": list(sent.size), "native_pixel_sha256": IN.pixel_sha256(native),
                            "touches_border": IN.touches_border(box, W, H, int(crop_cfg["border_touch_px"])),
                            "source": f"grounding cache ({split_g}) {qid}"}
                else:
                    crop = {"box": None, "why": why}
            else:
                crop = {"box": None, "why": "no grounding row for this TopCam sha256"}
            ck["crop_available"] = bool(crop.get("box"))
            # F-T02 order of the two candidates (frozen baseline; a model output, not a label)
            rk = bl.get((k["split"], k["sample_id"]))
            pos = {}
            for s in ("A", "B"):
                t = k["candidates"][s]
                pos[s] = min((rk.index(x) + 1 for x in kb[t] if rk and x in rk), default=10 ** 6)
            ck["baseline_ranking_found"] = rk is not None
            order = sorted(("A", "B"), key=lambda s: pos[s])
            cands = {s: {"eval_type": k["candidates"][s], "kb_types": kb[k["candidates"][s]], "name": names[k["candidates"][s]],
                         "general": gen[kb[k["candidates"][s]][0]]} for s in ("A", "B")}
            items.append({"id": iid, "pair": pid, "split": k["split"], "sample_id": k["sample_id"], "candidates": cands,
                          "top": recs["top"], "side": recs["side"], "crop": crop,
                          "baseline": {"name": c["inputs"]["baseline"]["name"], "order": order, "ranks": pos}})
            tray, folder = tp.parts[0].replace("_tray_images_fgvc12", ""), tp.parts[1]
            members = sorted(same.get((tray, folder), {(tray, folder)}))
            local.append({**row, "raw_folder": f"{tray}/{folder}", "independent_folder": "/".join(members[0]), "split": k["split"],
                          "crop": crop, "side_ok": side_ok})
            if not all(ck.values()):
                problems.append(f"{iid}: {[n for n, v in ck.items() if not v]}")
    manifest = {"schema": "phase11b-inference-manifest/v1", "created_at": utc_now(), "contains_answer": False,
                "note": "no answer / GT field; image paths are dataset paths and never reach the model",
                "knowledge_version_hash": ver["knowledge_version_hash"], "kb_public_sha256": sha_file(c["knowledge"]["kb_public"]),
                "config_sha256": sha_file(CONFIG), "prompt_version": PR.PROMPT_VERSION, "parser_version": PA.PARSER_VERSION,
                "crop": crop_cfg, "n_items": len(items), "items": items}
    for it in items:
        if GT_FIELDS & set(it):
            raise SystemExit("GT field in manifest")
    write_json(resolve_path(c["outputs"]["manifest"]), manifest)
    msha = hashlib.sha256(resolve_path(c["outputs"]["manifest"]).read_bytes()).hexdigest()
    write_json(resolve_path(c["outputs"]["input_audit_local"]), {"created_at": utc_now(), "manifest_sha256": msha, "items": local, "problems": problems})
    # public aggregate (no item id, no path, no class)
    cnt = collections.Counter()
    nat = collections.defaultdict(list)
    for it in items:
        cnt[f"{it['pair']}.items"] += 1
        cnt[f"{it['pair']}.side_pairing_ok"] += bool(it["side"]["ok"])
        cnt[f"{it['pair']}.crop_available"] += bool(it["crop"].get("box"))
        cnt[f"{it['pair']}.crop_box_touches_border"] += bool(it["crop"].get("touches_border"))
        cnt[f"{it['pair']}.top_size_{'x'.join(map(str, it['top']['size']))}"] += 1
        cnt[f"{it['pair']}.side_size_{'x'.join(map(str, it['side']['size']))}"] += 1
        if it["crop"].get("native_size"):
            nat[it["pair"]].append(max(it["crop"]["native_size"]))
    pub = {"schema": "phase11a2-input-audit/v1", "created_at": utc_now(), "manifest_sha256": msha,
           "knowledge_version_hash": ver["knowledge_version_hash"], "n_items": len(items), "n_problems": len(problems),
           "counts": dict(sorted(cnt.items())),
           "crop_native_long_side": {p: {"min": min(v), "median": sorted(v)[len(v) // 2], "max": max(v)} for p, v in nat.items()},
           "selection": "SideView = the paired sideView of the same sample in benchmark/questions.jsonl (same tray / folder / prefix); "
                        "no GT, class, answer key or neighbour retrieval used"}
    write_json(resolve_path(c["outputs"]["input_audit_public"]), pub)
    print(f"inputs: {len(items)} items, SideView pairing ok {sum(i['side']['ok'] for i in items)}, crops {sum(bool(i['crop'].get('box')) for i in items)}, "
          f"problems {len(problems)}; manifest {msha[:12]}")
    for p in problems:
        print("  -", p)
    return 0 if not problems else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["audit-review", "kb", "inputs", "all"])
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets", help="folder holding the UFG-SIC tray folders")
    a = ap.parse_args()
    c = cfg()
    root = resolve_path(a.dataset_root)
    if a.step == "audit-review":
        return cmd_audit_review(c)
    if a.step == "kb":
        return cmd_kb(c)
    if a.step == "inputs":
        return cmd_inputs(c, root)
    rc = cmd_audit_review(c)
    if rc:
        return rc
    cmd_kb(c)
    return cmd_inputs(c, root)


if __name__ == "__main__":
    sys.exit(main())
