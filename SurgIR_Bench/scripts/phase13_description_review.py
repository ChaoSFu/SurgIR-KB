#!/usr/bin/env python3
"""Phase 13 (CCEM) stage A V01: per-sample, per-candidate review of the visual descriptions and of the knowledge contribution.

Reads only what already exists: results/<tag>/compare.jsonl (raw responses exactly as returned and the stored parse),
score/<view>/traces.jsonl, the frozen manifest (images, references, cards, frozen top 10), GT (evaluation only) and the
11A.1 / 11A.2 AI-assisted human reviews. No model call, no change to knowledge, prompts, scoring or results.
Every prompt is rebuilt with the runner's own request() and checked against the row's cache key (image ids + prompt text +
model fingerprint + generation), every stored parse against the frozen parser, every used relation and Copeland score
against the frozen evidence rules.

Outputs
  reports/phase13_description_review.html         local page: dataset and vendor images (relative links to the local files),
                                                  GT, knowledge, raw outputs, review form (browser storage, JSON export).
                                                  Never committed.
  reports/phase13_description_review_local.md     local report: the case lists (sample ids, GT).
  ../reports/phase13_description_review.{json,md} aggregate diagnostics only (no image, no per-item answer).

  python scripts/phase13_description_review.py --results results/phase13/main \
      --review11a2 reports/phase11a2_multiview_review_P03_F.json reports/phase11a2_multiview_review_P05_F.json

The page is a known-answer diagnostic review (GT is shown); it is not an independent blind annotation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.ccem import cards as K  # noqa: E402
from surgir_bench.ccem import evidence as E  # noqa: E402
from surgir_bench.ccem import prompts as P  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave.engine import cache_key  # noqa: E402

import eval_phase12v2k as EVV  # noqa: E402
import eval_phase13 as EP  # noqa: E402
import run_phase13_compare as RC  # noqa: E402

MODES = ("C02", "C03")
METHODS = ("M00", "M03", "M04", "M05", "M06")
METHOD_MODE = {"M03": "C02", "M04": "C03", "M05": "C02", "M06": "C03"}
PARTS = P.V.PARTS
KEYS = P.KEYS
TEMPLATE = Path(__file__).resolve().parent / "phase13_description_review_template.html"
CONDS = {"E01": "TopCam 整图（与 V01 同一张图）", "E02": "TopCam 工作端放大裁剪", "E03": "SideView", "E04": "TopCam + SideView"}


def definitive(v) -> bool:
    return E.definitive(v)


def namer(tax: dict):
    merged = {m["eval_type"]: m["name"] for m in tax["merged_eval_types"]}
    return lambda e: merged.get(e) or tax["type_name"].get(e, e)


def rel_url(p: Path, out_dir: Path) -> str:
    return quote(os.path.relpath(Path(p).resolve(), Path(out_dir).resolve()).replace(os.sep, "/"))


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
def align(attrs2: dict, attrs3: dict, card: dict, top1_card: dict | None, is_top1: bool) -> dict:
    """Per attribute, C02 next to C03 for one (query, candidate) with the review flags.
    attrs*: {key: {"q", "r", "used", ...}}; card: the candidate's card (knowledge as sent in C03)."""
    out = {}
    for k in KEYS:
        a, b = attrs2.get(k) or {}, attrs3.get(k) or {}
        q2, q3, r2, r3 = a.get("q"), b.get("q"), a.get("r"), b.get("r")
        exp = card["expected"].get(k) or {}
        tl = card["expected_type_level"].get(k) or []
        f = []
        if a and b and q2 != q3:
            f.append("q_changed")
            if not definitive(q2) and definitive(q3):
                f.append("unknown_to_definite")
            elif definitive(q2) and not definitive(q3):
                f.append("definite_to_unknown")
            else:
                f.append("definite_to_other")
            if definitive(q3) and exp.get(q3) and not exp.get(q2):
                f.append("toward_knowledge")
            if definitive(q2) and exp.get(q2) and not exp.get(q3):
                f.append("away_from_knowledge")
        if b and definitive(q3) and exp.get(q3):
            f.append("c03_q_in_knowledge")
        if a and b and r2 != r3:
            f.append("r_changed")
        if a.get("used") == "different" or b.get("used") == "different":
            f.append("different_used")
        if not is_top1 and top1_card is not None:
            t1 = top1_card["expected_type_level"].get(k) or []
            if tl and t1 and not set(tl) & set(t1):
                f.append("knowledge_disjoint_vs_top1")
        out[k] = {"flags": f, "knowledge": {"values": exp, "type_level": tl}}
    return out


def cross_candidate(q_by_cand: dict[str, dict[str, str]]) -> dict:
    """{cand: {key: q}} of one query and mode -> {key: {"values": {cand: q}, "distinct": [...], "contradiction": bool}}."""
    out = {}
    for k in KEYS:
        vals = {c: d.get(k) for c, d in q_by_cand.items()}
        dist = sorted({v for v in vals.values() if definitive(v)})
        out[k] = {"values": vals, "distinct": dist, "contradiction": len(dist) >= 2,
                  "unknown": sum(not definitive(v) for v in vals.values())}
    return out


def pair_contrib(vi: dict, vj: dict) -> dict:
    """S01 contribution of each shared attribute to d(i, j) = sum (v_i - v_j) / 2; common attributes contribute 0."""
    shared = sorted(set(vi) & set(vj))
    attrs = {k: (vi[k] - vj[k]) / 2 for k in shared}
    return {"d": sum(attrs.values()), "attrs": attrs, "shared": len(shared), "discriminative": sum(1 for x in attrs.values() if x)}


# ------------------------------------------------------------------------------------------------ assembly
def load_human(c: dict, exports: list[str]) -> tuple[dict, dict]:
    """-> ({sample: {cond: {ccem_key: {"value", "raw", "visibility", "unknown_reason"}}}}, {sample: item})."""
    m11 = read_json(resolve_path(load_yaml(resolve_path(c["base"]["v2k_config"]))["stages"]["A"]["manifest"]))
    items = {it["sample_id"]: it for it in m11["items"]}
    if not exports:
        return {}, items
    E11 = __import__("eval_phase11b")
    import phase11a2_prepare as PP
    human = E11.human_records(PP.cfg(), exports)
    id2s = {it["id"]: it["sample_id"] for it in m11["items"]}
    out: dict = defaultdict(dict)
    for cond, recs in human.items():
        for iid, rec in recs.items():
            s = id2s.get(iid)
            if not s:
                continue
            obs = {}
            for aid, h in (rec.get("obs") or {}).items():
                if aid not in EVV.HUMAN_MAP:
                    continue
                (part, att), vm = EVV.HUMAN_MAP[aid]
                h = h or {}
                obs[f"{part}.{att}"] = {"value": vm.get(h.get("value")), "raw": h.get("value"), "visibility": h.get("visibility"),
                                        "unknown_reason": h.get("unknown_reason")}
            out[s][cond] = obs
    return dict(out), items


def build(a) -> dict:
    c = load_yaml(resolve_path(RC.CONFIG))
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    tax = bp1tax.load(resolve_path(c["base"]["taxonomy"]))
    name = namer(tax)
    gt = EP.load_gt(man)
    gtl = {s: U.gt_labels(gt[s], tax) for s in man["records"] if s in gt}
    meta = read_json(d / "run_meta.json")
    fp, gen = meta["fingerprint"], c["generation"]["compare"]
    traces = {t["sample_id"]: t for t in read_jsonl(d / "score" / a.view / "traces.jsonl")}
    calls = {}
    for x in read_jsonl(d / "compare.jsonl"):
        if x["view"] == a.view and not x.get("control") and x["mode"] in MODES and x["status"] == "success":
            calls[(x["mode"], x["top"], x["candidate"])] = x
    human, items11 = load_human(c, a.review11a2)
    ns = argparse.Namespace(dataset_root=a.dataset_root, server_config=None, kb_root=a.kb_root)
    root, kb = RC.dataset_root(ns), RC.kb_root(ns, c)
    ims = RC.Images(man, root, kb, c["controls"])
    out_dir = resolve_path(a.out).parent
    ids = sorted(s for s, r in man["records"].items() if a.stage in r["stages"] and s in traces and s in gtl)
    correct = {}
    for m in METHODS:
        rk = {s: traces[s]["orders"][m] for s in ids}
        _, ps = EVV.metrics(rk, ids, gtl, gt, tax, c["evaluation"]["ks"])
        correct[m] = {s: bool(ps[s]["correct"]) for s in ids}
    prompts, checks = {}, Counter()
    samples = []
    for s in ids:
        r, t = man["records"][s], traces[s]
        cands = t["candidates"]
        g = gtl[s]["type"]
        c1 = cands[0]
        im = man["images"][r["top"]]
        top_p = root / im["top"]["path"]
        side = None
        if r.get("side") and ("side:" + r["side"]) in man["images"]:
            sp = root / man["images"]["side:" + r["side"]]["side"]["path"]
            side = {"src": rel_url(sp, out_dir), "file": sp.name}
        S = {"id": s, "pair": (items11.get(s) or {}).get("pair"), "item11": (items11.get(s) or {}).get("id"), "split": r.get("split"),
             "gt": g, "gt_name": name(g), "gt_rank": cands.index(g) + 1 if g in cands else None,
             "top": {"src": rel_url(top_p, out_dir), "file": top_p.name, "sha256": im["top"]["sha256"],
                     "crop": {k: im.get("crop", {}).get(k) for k in ("box", "working_end_box", "native_size", "source")} if im.get("crop") else None},
             "side": side, "human": human.get(s, {}),
             "methods": {m: {"top1": t["orders"][m][0], "top1_name": name(t["orders"][m][0]), "correct": correct[m][s],
                             "gt_pos": (t["orders"][m].index(g) + 1) if g in t["orders"][m] else None} for m in METHODS},
             "fallback": {m: {sc: {k: t["modes"][m][sc].get(k) for k in ("fallback", "challenger", "d_challenger_top1", "discriminative")}
                              for sc in ("S01", "S02")} for m in MODES if t["modes"][m]["complete"]},
             "cands": [], "modes_complete": {m: bool(t["modes"][m]["complete"]) for m in MODES}}
        parsed_by = {m: {} for m in MODES}
        for e in cands:
            for m in MODES:
                x = calls.get((m, r["top"], e))
                if x:
                    parsed_by[m][e] = x["parsed"]
        ev = {m: E.evidence(m, cands, parsed_by[m], man["cards"], c["evidence"]) for m in MODES if t["modes"][m]["complete"]}
        for m in ev:                                   # frozen evidence rules reproduce the stored trace
            same = all(list(ev[m]["relations"][e][k]) == t["modes"][m]["relations"][e][k] for e in cands for k in t["modes"][m]["relations"][e])
            rr = E.rerank(cands, ev[m]["v"], "S01", man["cards"], c["evidence"])
            checks["scoring_reproduced"] += same and rr["copeland"] == t["modes"][m]["S01"]["copeland"]
            checks["scoring_checked"] += 1
        top1_card = man["cards"][c1]
        for i, e in enumerate(cands):
            sel = man["selection"][r["top"]][e]
            ref = man["references"][str(sel["ref_index"])]
            card = man["cards"][e]
            facts = [{"part": p, "text": f["text"], "level": f["level"], "tag": f["tag"], "sources": f.get("sources") or []}
                     for p in PARTS for f in card["parts"].get(p, [])]
            C = {"id": e, "name": name(e), "rank0": i + 1, "is_gt": e == g, "is_top1": e == c1,
                 "ref": {"index": ref["index"], "src": rel_url(kb / ref["path"], out_dir), "size": ref.get("size"), "modality": ref.get("modality"),
                         "source_type": ref.get("source_type"), "product_ids": ref.get("product_ids"), "flags_10b9": ref.get("flags_10b9"),
                         "n_type_images": ref.get("n_type_images"), "i2i": sel.get("score"), "best_angle": sel.get("best_angle_index")},
                 "card": {"text": K.card_text(card), "facts": facts, "n_facts": card["n_facts"], "n_hidden": card.get("n_hidden_product_or_nonvisual")},
                 "modes": {}}
            attrs_by = {}
            for m in MODES:
                x = calls.get((m, r["top"], e))
                if not x:
                    continue
                j = {"view": a.view, "mode": m, "top": r["top"], "side": x.get("side"), "candidate": e, "control": None}
                q = RC.request(ims, man, j)
                ok_key = cache_key(q["ids"], q["text"], fp, gen) == x["key"]
                ok_parse = P.parse(m, x["raw_response"], q["views"]) == x["parsed"]
                checks["prompt_verified"] += ok_key
                checks["parse_verified"] += ok_parse
                checks["calls"] += 1
                ph = P.sha(q["text"])
                prompts[ph] = q["text"]
                rels = (t["modes"][m].get("relations") or {}).get(e, {})
                vv = ev[m]["v"].get(e, {}) if m in ev else {}
                attrs = {}
                for cc in x["parsed"].get("comparisons", []):
                    k = f"{cc['part']}.{cc['attribute']}"
                    used, flag = (rels.get(k) or [None, None])
                    attrs[k] = {"q": cc["query_observation"], "r": cc["reference_observation"], "rel": cc["relation_model"], "cmp": cc["comparability"],
                                "why": cc["reason"], "present": cc["present_in_response"], "used": used, "flag": flag, "v": vv.get(k)}
                attrs_by[m] = attrs
                order_pos = {mm: t["orders"][mm].index(e) + 1 for mm, mo in METHOD_MODE.items() if mo == m}
                C["modes"][m] = {"key": x["key"], "prompt_verified": ok_key, "parse_verified": ok_parse, "prompt": ph, "raw": x["raw_response"],
                                 "finish": x.get("finish_reason"), "in_tok": x.get("input_tokens"), "out_tok": x.get("output_tokens"),
                                 "latency_s": round((x.get("latency_ms") or 0) / 1000, 1), "model_input_resolution": x.get("model_input_resolution"),
                                 "sent_sizes": x.get("sent_sizes"), "parse_ok": x["parsed"].get("ok"), "invalid": x["parsed"].get("invalid", []),
                                 "n_present": sum(bool(cc.get("present_in_response")) for cc in x["parsed"].get("comparisons", [])),
                                 "attrs": attrs, "pos": order_pos,
                                 "copeland": {sc: t["modes"][m][sc]["copeland"][e] for sc in ("S01", "S02")} if m in ev else None,
                                 "evidence_n": t["modes"][m]["S01"]["evidence_attributes"][e] if m in ev else None,
                                 "vs_top1": pair_contrib(vv, ev[m]["v"].get(c1, {})) if m in ev and e != c1 else None,
                                 "vs_gt": pair_contrib(vv, ev[m]["v"].get(g, {})) if m in ev and g in cands and e != g else None}
            C["align"] = align(attrs_by.get("C02", {}), attrs_by.get("C03", {}), card, top1_card, e == c1)
            S["cands"].append(C)
        S["cross"] = {m: cross_candidate({C["id"]: {k: v["q"] for k, v in C["modes"][m]["attrs"].items()} for C in S["cands"] if m in C["modes"]})
                      for m in MODES}
        for m in MODES:
            cons = (t["modes"][m].get("consistency") or {}) if t["modes"][m]["complete"] else {}
            for k, v in S["cross"][m].items():
                v["status"] = (cons.get(k) or {}).get("status")
                v["modal"] = (cons.get(k) or {}).get("modal")
                v["share"] = (cons.get(k) or {}).get("share")
        S["flags"] = sample_flags(S)
        samples.append(S)
    return {"samples": samples, "prompts": prompts, "checks": dict(checks), "meta": {
        "results": a.results, "view": a.view, "stage": a.stage, "created_at": utc_now(), "prompt_version": meta.get("prompt_version"),
        "parser_version": meta.get("parser_version"), "fingerprint": {k: fp.get(k) for k in ("backend", "name", "torch_dtype", "enable_thinking")},
        "generation": gen, "score_manifest_sha256": sha256_file(d / "score" / "score_manifest.json"),
        "compare_sha256": sha256_file(d / "compare.jsonl"), "conditions": CONDS,
        "consistency_rule": c["evidence"]["consistency"], "margin": c["evidence"]["selective"]["margin"]}}


def sample_flags(S: dict) -> dict:
    M = S["methods"]
    f = {"ft02_wrong": not M["M00"]["correct"],
         "corrected": [m for m in METHODS[1:] if M[m]["correct"] and not M["M00"]["correct"]],
         "broken": [m for m in METHODS[1:] if M["M00"]["correct"] and not M[m]["correct"]]}
    g, c1 = S["gt"], S["cands"][0]["id"]
    ties = []
    for m in MODES:
        cop = {C["id"]: (C["modes"].get(m) or {}).get("copeland") for C in S["cands"]}
        if any(v is None for v in cop.values()) or g not in cop:
            continue
        cop = {k: v["S01"] for k, v in cop.items()}
        mx = max(cop.values())
        wrong_at_max = [k for k, v in cop.items() if v == mx and k != g]
        if (cop[g] == mx and wrong_at_max) or (f["ft02_wrong"] and cop[g] == cop[c1]):
            ties.append(m)
    f["gt_tied_with_wrong"] = ties
    f["knowledge_changes"] = sum("q_changed" in x["flags"] for C in S["cands"] for x in C["align"].values())
    f["contradictions"] = {m: sum(v["contradiction"] for v in S["cross"][m].values()) for m in MODES}
    return f


# ------------------------------------------------------------------------------------------------ diagnostics
def share(a: float, b: float):
    return round(a / b, 4) if b else None


def diagnostics(data: dict) -> tuple[dict, dict]:
    """-> (aggregate diagnostics, local case lists)."""
    S = data["samples"]
    n = len(S)
    # 1. cross-candidate consistency per attribute
    cons = {}
    for m in MODES:
        per = {}
        for k in KEYS:
            rows = [s["cross"][m][k] for s in S]
            per[k] = {"queries": len(rows), "contradiction": sum(x["contradiction"] for x in rows),
                      "unanimous_definite": sum(len(x["distinct"]) == 1 and x["unknown"] == 0 for x in rows),
                      "mean_unknown_calls": round(sum(x["unknown"] for x in rows) / max(1, len(rows)), 2),
                      "status": dict(Counter(x["status"] for x in rows))}
        cons[m] = per
    extra = {k: sum(s["cross"]["C03"][k]["contradiction"] and not s["cross"]["C02"][k]["contradiction"] for s in S) for k in KEYS}
    fewer = {k: sum(s["cross"]["C02"][k]["contradiction"] and not s["cross"]["C03"][k]["contradiction"] for s in S) for k in KEYS}
    # 2. knowledge (C02 -> C03, same query, same candidate, same reference image)
    kc = {k: Counter() for k in KEYS}
    for s in S:
        for C in s["cands"]:
            if not ("C02" in C["modes"] and "C03" in C["modes"]):
                continue
            for k in KEYS:
                fl = C["align"][k]["flags"]
                b = kc[k]
                b["pairs"] += 1
                for x in ("q_changed", "unknown_to_definite", "definite_to_unknown", "definite_to_other", "toward_knowledge",
                          "away_from_knowledge", "c03_q_in_knowledge", "r_changed"):
                    b[x] += x in fl
                b["has_knowledge"] += bool(C["align"][k]["knowledge"]["values"])
                a2, a3 = C["modes"]["C02"]["attrs"].get(k, {}), C["modes"]["C03"]["attrs"].get(k, {})
                kv = C["align"][k]["knowledge"]["values"]
                b["c02_q_in_knowledge"] += definitive(a2.get("q")) and bool(kv.get(a2.get("q")))
                b["c02_r_in_knowledge"] += definitive(a2.get("r")) and bool(kv.get(a2.get("r")))
                b["c03_r_in_knowledge"] += definitive(a3.get("r")) and bool(kv.get(a3.get("r")))
                b["r_toward_knowledge"] += a2.get("r") != a3.get("r") and definitive(a3.get("r")) and bool(kv.get(a3.get("r"))) and not kv.get(a2.get("r"))
                b["used_changed"] += a2.get("used") != a3.get("used")
    tot = Counter()
    for b in kc.values():
        tot.update(b)
    # 3. shared vs discriminative evidence (S01, all unordered candidate pairs), and the GT vs F-T02 top-1 pair
    contrib = {}
    for m in MODES:
        shared, disc, per_attr_disc, per_attr_shared = 0, 0, Counter(), Counter()
        gt_pairs = {"pairs": 0, "d_pos": 0, "d_zero": 0, "d_neg": 0, "shared": 0, "discriminative": 0, "attr_up": Counter(), "attr_down": Counter()}
        for s in S:
            cs = [C for C in s["cands"] if m in C["modes"]]
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    vi = {k: v["v"] for k, v in cs[i]["modes"][m]["attrs"].items() if v["v"] is not None}
                    vj = {k: v["v"] for k, v in cs[j]["modes"][m]["attrs"].items() if v["v"] is not None}
                    pc = pair_contrib(vi, vj)
                    shared += pc["shared"]
                    disc += pc["discriminative"]
                    for k, x in pc["attrs"].items():
                        per_attr_shared[k] += 1
                        per_attr_disc[k] += bool(x)
            if s["flags"]["ft02_wrong"] and s["gt_rank"]:
                G = next(C for C in s["cands"] if C["is_gt"])
                vs = (G["modes"].get(m) or {}).get("vs_top1")
                if vs is None:
                    continue
                gt_pairs["pairs"] += 1
                gt_pairs["d_pos" if vs["d"] > 0 else "d_zero" if vs["d"] == 0 else "d_neg"] += 1
                gt_pairs["shared"] += vs["shared"]
                gt_pairs["discriminative"] += vs["discriminative"]
                for k, x in vs["attrs"].items():
                    if x > 0:
                        gt_pairs["attr_up"][k] += 1
                    elif x < 0:
                        gt_pairs["attr_down"][k] += 1
        gt_pairs["attr_up"], gt_pairs["attr_down"] = dict(gt_pairs["attr_up"].most_common()), dict(gt_pairs["attr_down"].most_common())
        contrib[m] = {"shared_attribute_instances": shared, "discriminative_instances": disc, "discriminative_share": share(disc, shared),
                      "per_attribute": {k: {"shared": per_attr_shared[k], "discriminative": per_attr_disc[k]} for k in KEYS if per_attr_shared[k]},
                      "gt_vs_ft02_top1_on_ft02_errors": gt_pairs}
    # 4. references and comparability
    refs = {}
    for s in S:
        for C in s["cands"]:
            refs[C["ref"]["index"]] = C["ref"]
    cmp_by = {m: Counter() for m in MODES}
    cmp_by_mod = {m: defaultdict(Counter) for m in MODES}
    r_unknown_by_mod = {m: defaultdict(Counter) for m in MODES}
    void = {m: Counter() for m in MODES}
    r_stab = {m: Counter() for m in MODES}
    for m in MODES:
        rvals = defaultdict(lambda: defaultdict(set))
        for s in S:
            for C in s["cands"]:
                x = C["modes"].get(m)
                if not x:
                    continue
                mod = C["ref"]["modality"]
                for k, v in x["attrs"].items():
                    cmp_by[m][v["cmp"]] += 1
                    cmp_by_mod[m][mod][v["cmp"]] += 1
                    r_unknown_by_mod[m][mod]["calls"] += 1
                    r_unknown_by_mod[m][mod]["r_unknown"] += not definitive(v["r"])
                    void[m][v["flag"] or "none"] += 1
                    rvals[(C["ref"]["index"], k)][s["id"]] = v["r"]
                    rvals[(C["ref"]["index"], k)]["_all"].add(v["r"])
        for (idx, k), d in rvals.items():
            qs = [q for q in d if q != "_all"]
            if len(qs) < 2:
                continue
            r_stab[m]["reference_attribute_pairs_seen_in_2plus_queries"] += 1
            r_stab[m]["same_r_in_every_query"] += len(d["_all"]) == 1
    sizes = [min(r["size"]) for r in refs.values() if r.get("size")]
    we = [s["top"]["crop"]["working_end_box"] for s in S if s["top"]["crop"] and s["top"]["crop"].get("working_end_box")]
    we_wh = sorted((round(b[2] - b[0]), round(b[3] - b[1])) for b in we)
    ref_q = {"references_used": len(refs), "modality": dict(Counter(r["modality"] for r in refs.values())),
             "source_type": dict(Counter(r["source_type"] for r in refs.values())),
             "flags_10b9": dict(Counter(f for r in refs.values() for f in (r.get("flags_10b9") or []))),
             "min_side_px": {"min": min(sizes) if sizes else None, "median": sorted(sizes)[len(sizes) // 2] if sizes else None,
                             "under_300": sum(x < 300 for x in sizes)},
             "comparability": {m: dict(cmp_by[m]) for m in MODES},
             "comparability_by_reference_modality": {m: {k: dict(v) for k, v in cmp_by_mod[m].items()} for m in MODES},
             "r_unknown_share_by_reference_modality": {m: {k: share(v["r_unknown"], v["calls"]) for k, v in r_unknown_by_mod[m].items()} for m in MODES},
             "relation_void_flags": {m: dict(void[m]) for m in MODES},
             "same_reference_description_stability": {m: dict(r_stab[m]) for m in MODES},
             "query_working_end_box_px": {"n": len(we_wh), "median_w_h": list(we_wh[len(we_wh) // 2]) if we_wh else None,
                                          "source": "grounding cache box (localisation only; not GT, not sent to the model in V01)"}}
    # 5. human-backed observations (11A, AI-assisted human review) vs model q
    hb = {m: defaultdict(Counter) for m in MODES}
    for s in S:
        for cond, obs in (s["human"] or {}).items():
            for k, h in obs.items():
                for m in MODES:
                    for C in s["cands"]:
                        x = C["modes"].get(m)
                        if not x or k not in x["attrs"]:
                            continue
                        q = x["attrs"][k]["q"]
                        b = hb[m][f"{cond}:{k}"]
                        if h["value"] and definitive(q):
                            b["both_definite"] += 1
                            b["agree"] += h["value"] == q
                        elif definitive(q):
                            b["model_definite_human_unknown"] += 1
                        elif h["value"]:
                            b["model_unknown_human_definite"] += 1
                        else:
                            b["both_unknown"] += 1
    # 6. Copeland shape and failure-case categories
    shape = {m: Counter() for m in MODES}
    cat = Counter()
    cases = []
    for s in S:
        for m in MODES:
            cop = {C["id"]: C["modes"][m]["copeland"]["S01"] for C in s["cands"] if C["modes"].get(m) and C["modes"][m]["copeland"]}
            if len(cop) < len(s["cands"]):
                continue
            c1 = s["cands"][0]["id"]
            mx = max(cop.values())
            at = [k for k, v in cop.items() if v == mx]
            shape[m]["all_zero" if all(v == 0 for v in cop.values()) else "top1_tied_at_max" if (len(at) > 1 and c1 in at)
                     else "top1_unique_max" if at == [c1] else "another_candidate_above_top1"] += 1
        f = s["flags"]
        if f["ft02_wrong"] or f["corrected"] or f["broken"]:
            G = next((C for C in s["cands"] if C["is_gt"]), None)
            T1 = s["cands"][0]
            row = {"sample": s["id"], "pair": s["pair"], "gt": s["gt_name"], "gt_rank0": s["gt_rank"], "ft02_top1": T1["name"],
                   "corrected": f["corrected"], "broken": f["broken"], "ties": f["gt_tied_with_wrong"], "modes": {}}
            for m in MODES:
                if not G or m not in G["modes"] or not G["modes"][m]["copeland"]:
                    continue
                if f["ft02_wrong"]:
                    W = T1
                else:                                  # a break: GT was the F-T02 top 1; compare it with the method's new top 1
                    newt = [s["methods"][mm]["top1"] for mm in f["broken"] if METHOD_MODE[mm] == m]
                    W = next((C for C in s["cands"] if newt and C["id"] == newt[0]), None)
                    if W is None:
                        continue
                vg = {k: v["v"] for k, v in G["modes"][m]["attrs"].items() if v["v"] is not None}
                vw = {k: v["v"] for k, v in W["modes"][m]["attrs"].items() if v["v"] is not None}
                vs = pair_contrib(vg, vw)
                row["modes"][m] = {"other": W["name"], "other_role": "F-T02 top-1" if W["is_top1"] else "new top-1 of " + ",".join(f["broken"]),
                                   "copeland_gt": G["modes"][m]["copeland"]["S01"], "copeland_other": W["modes"][m]["copeland"]["S01"],
                                   "d_gt_other": vs["d"], "shared": vs["shared"],
                                   "attrs_for_gt": [k for k, x in vs["attrs"].items() if x > 0],
                                   "attrs_against_gt": [k for k, x in vs["attrs"].items() if x < 0],
                                   "gt_different_used": [k for k, v in G["modes"][m]["attrs"].items() if v["used"] == "different"],
                                   "other_different_used": [k for k, v in W["modes"][m]["attrs"].items() if v["used"] == "different"],
                                   "gt_q_changed_c02_c03": [k for k, x in G["align"].items() if "q_changed" in x["flags"]],
                                   "contradictory_attributes": [k for k, x in s["cross"][m].items() if x["contradiction"]]}
            if f["ft02_wrong"]:
                for m in MODES:
                    x = row["modes"].get(m)
                    if not x:
                        continue
                    cat[f"{m}: GT {'>' if x['d_gt_other'] > 0 else '=' if x['d_gt_other'] == 0 else '<'} F-T02 top-1 (d)"] += 1
                    if x["d_gt_other"] == 0 and x["shared"] and not x["attrs_for_gt"] and not x["attrs_against_gt"]:
                        cat[f"{m}: d = 0 with only common attributes"] += 1
            cases.append(row)
    trunc = [{"mode": m, "finish": C["modes"][m]["finish"], "out_tok": C["modes"][m]["out_tok"], "attributes_parsed": C["modes"][m]["n_present"],
              "candidate_is_gt": C["is_gt"], "candidate_is_ft02_top1": C["is_top1"]}
             for s in S for C in s["cands"] for m in MODES if C["modes"].get(m) and C["modes"][m]["finish"] == "length"]
    agg = {"schema": "phase13-description-review/v1", "created_at": data["meta"]["created_at"], "stage": data["meta"]["stage"], "view": data["meta"]["view"],
           "label": "known-answer diagnostic review of cached outputs (no new model call); visual errors without a human basis are 'to be verified'",
           "records": n, "calls": data["checks"].get("calls"), "checks": data["checks"],
           "score_manifest_sha256": data["meta"]["score_manifest_sha256"], "compare_sha256": data["meta"]["compare_sha256"],
           "cross_candidate_consistency": cons, "c03_extra_contradictions_vs_c02": extra, "c03_fewer_contradictions_vs_c02": fewer,
           "knowledge_change": {"per_attribute": {k: dict(v) for k, v in kc.items()}, "total": dict(tot)},
           "shared_vs_discriminative": contrib, "copeland_shape": {m: dict(v) for m, v in shape.items()},
           "references_and_comparability": ref_q,
           "human_backed": {"label": "11A.1 / 11A.2 AI-assisted human review, exposed items; only 3 attributes are covered",
                            "by_mode": {m: {k: dict(v) for k, v in sorted(hb[m].items())} for m in MODES}},
           "ft02_error_categories": dict(cat), "truncated_calls": trunc}
    local = {"contains_answer_key": True, "cases": cases}
    return agg, local


# ------------------------------------------------------------------------------------------------ reports
ATTR_ZH = {"overall": "整体", "working_end": "工作端", "joint": "关节", "shank": "杆部", "handle": "手柄"}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def _hb_table(hb: dict) -> list[str]:
    L = ["| 模式 | 人工条件:属性 | 双方都确定 | 一致 | 一致率 | 模型确定、人工判为看不清 | 模型 unknown、人工确定 | 双方 unknown |", "|---|---|---|---|---|---|---|---|"]
    for m, d in hb.items():
        for k, v in d.items():
            L.append(f"| {m} | {k} | {v.get('both_definite', 0)} | {v.get('agree', 0)} | {pct(share(v.get('agree', 0), v.get('both_definite', 0)))} | "
                     f"{v.get('model_definite_human_unknown', 0)} | {v.get('model_unknown_human_definite', 0)} | {v.get('both_unknown', 0)} |")
    return L


def md_public(g: dict) -> str:
    ck, t = g["checks"], g["knowledge_change"]["total"]
    sd, rq, cc = g["shared_vs_discriminative"], g["references_and_comparability"], g["cross_candidate_consistency"]
    n = g["records"]
    hb = g["human_backed"]["by_mode"]
    e01 = {m: {k.split(":", 1)[1]: v for k, v in d.items() if k.startswith("E01:")} for m, d in hb.items()}
    top_contra = sorted(KEYS, key=lambda k: -(cc["C02"][k]["contradiction"] + cc["C03"][k]["contradiction"]))[:4]
    top_change = sorted(KEYS, key=lambda k: -g["knowledge_change"]["per_attribute"][k].get("q_changed", 0))[:4]
    gp2, gp3 = sd["C02"]["gt_vs_ft02_top1_on_ft02_errors"], sd["C03"]["gt_vs_ft02_top1_on_ft02_errors"]
    L = ["# Phase 13 Stage A V01：视觉描述与知识贡献审查（汇总）", "",
         f"- **范围：** Stage A，{n} 道已暴露题，每题冻结 top 10。C02、C03 共 {g['calls']} 次已缓存调用，本轮没有新的模型调用。",
         "- **内容：** 只含汇总统计，不含图片和逐题答案。逐题案例在本地报告 `SurgIR_Bench/reports/phase13_description_review_local.md`，交互页面在本地 `SurgIR_Bench/reports/phase13_description_review.html`，都不提交。",
         "- **性质：** 已知答案条件下的诊断，不是独立盲标。视觉判断的对错只有 3 个属性有人工依据（第 5 节）；其余视觉错误一律待核验。",
         "- **因果：** 同一候选的 C02 与 C03 只差知识文本和随之改变的提示措辞，二者的差异只能说与加入知识相关，不能单独归因于知识内容。", "",
         "## 主要发现", "",
         f"1. **C03 的证据几乎不区分候选。** 两两候选之间共有证据的属性中，双方证据不同、对得分有贡献的只占 {pct(sd['C03']['discriminative_share'])}"
         f"（C02 为 {pct(sd['C02']['discriminative_share'])}）；其余双方证据相同（绝大多数是都 match），在成对比较中相互抵消。"
         f"F-T02 答错的 {gp3['pairs']} 题中，C03 下 GT 与原 Top-1 的 d 全部为 0：共有证据属性 {gp3['shared']} 个，有贡献的 {gp3['discriminative']} 个。"
         f"C02 下 d > 0 的 {gp2['d_pos']} 题，= 0 的 {gp2['d_zero']} 题，< 0 的 {gp2['d_neg']} 题；不利于 GT 的贡献来自 {gp2['attr_down'] or '无'}，有利于 GT 的来自 {gp2['attr_up'] or '无'}。其中 overall.jaw_state 是钳口开合状态，不是类别属性，但按冻结规则它的 DIFFERENT 也计入得分。",
         f"2. **同一测试图的描述随候选条件变化。** 矛盾最多的属性是 {', '.join(top_contra)}；例如 working_end.serration_extent 在 C02 中 {cc['C02']['working_end.serration_extent']['contradiction']}/{n} 题、"
         f"C03 中 {cc['C03']['working_end.serration_extent']['contradiction']}/{n} 题出现不同确定值。C02 中候选之间只换了参考图，所以这些矛盾与参考图相关。",
         f"3. **加入知识后，测试图描述更多地与该候选的知识预期一致。** q 改变 {t.get('q_changed')}/{t.get('pairs')}（{pct(share(t.get('q_changed', 0), t.get('pairs', 0)))}），"
         f"其中 {t.get('toward_knowledge')} 次改变后与该候选的知识预期一致、{t.get('away_from_knowledge')} 次远离；q 落在知识预期中的次数从 {t.get('c02_q_in_knowledge')} 增至 {t.get('c03_q_in_knowledge')}。"
         f"变化最多的属性：{', '.join(top_change)}。working_end.type 在 C02 中有 {cc['C02']['working_end.type']['contradiction']} 题出现跨候选矛盾，C03 中 {cc['C03']['working_end.type']['contradiction']} 题。",
         f"4. **参考图相同，参考图描述也随知识改变。** r 改变 {t.get('r_changed')} 次，其中 {t.get('r_toward_knowledge')} 次改变后与知识预期一致；"
         f"r 落在知识预期中的次数 C02 {t.get('c02_r_in_knowledge')}、C03 {t.get('c03_r_in_knowledge')}。"
         f"同一参考图在不同测试题中，同一属性的 r 每次都相同的比例：C02 {pct(share(rq['same_reference_description_stability']['C02'].get('same_r_in_every_query', 0), rq['same_reference_description_stability']['C02'].get('reference_attribute_pairs_seen_in_2plus_queries', 0)))}，"
         f"C03 {pct(share(rq['same_reference_description_stability']['C03'].get('same_r_in_every_query', 0), rq['same_reference_description_stability']['C03'].get('reference_attribute_pairs_seen_in_2plus_queries', 0)))}。",
         f"5. **可比较性标签几乎不提供信息。** C02 中 {rq['comparability']['C02'].get('comparable', 0)}/{sum(rq['comparability']['C02'].values())} 个属性判断标为 comparable，"
         f"C03 中 {rq['comparability']['C03'].get('comparable', 0)}/{sum(rq['comparability']['C03'].values())}。",
         "6. **有人工依据的属性上，模型描述与人工观察很少一致。** E01（与 V01 同一张 TopCam 图）下："
         + "；".join(f"{m} 开窗 {e01[m].get('working_end.fenestration', {}).get('agree', 0)}/{e01[m].get('working_end.fenestration', {}).get('both_definite', 0)}、"
                    f"齿尖 {e01[m].get('working_end.tip_teeth', {}).get('agree', 0)}/{e01[m].get('working_end.tip_teeth', {}).get('both_definite', 0)} 一致，"
                    f"另有 {sum(v.get('model_definite_human_unknown', 0) for v in e01[m].values())} 次（3 个属性合计）模型给出确定值而人工判为看不清" for m in MODES) + "。",
         f"7. **截断调用的解析问题（待登记修复，本轮未改）。** {len(g['truncated_calls'])} 次调用达到 1024 token 上限；原始响应中已有大部分属性，"
         f"但冻结解析器解析出的属性数为 {[x['attributes_parsed'] for x in g['truncated_calls']]}，即这些调用的全部属性按 unknown 计。"
         "这是解析器对截断 JSON 的处理问题；本轮按要求不修改解析与评分。", "",
         "## 0. 复现校验", "",
         f"- 用 runner 的 request() 重建提示，与缓存键一致：{ck.get('prompt_verified')}/{ck.get('calls')}",
         f"- 用冻结解析器重新解析原始响应，与存储的解析一致：{ck.get('parse_verified')}/{ck.get('calls')}",
         f"- 用冻结证据规则重算关系与 Copeland，与 traces 一致：{ck.get('scoring_reproduced')}/{ck.get('scoring_checked')}", "",
         "## 1. 跨候选观察一致性", "",
         "同一测试图、同一模式下，模型面对 10 个候选时对测试图的描述（q）。矛盾 = 至少两个不同的确定值。", "",
         "| 属性 | C02 矛盾题数 | C03 矛盾题数 | C03 新增矛盾 | C03 消除矛盾 | C02 全部一致且确定 | C03 全部一致且确定 | C02 每题平均 unknown 调用 | C03 每题平均 unknown 调用 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k in KEYS:
        a2, a3 = cc["C02"][k], cc["C03"][k]
        L.append(f"| {k} | {a2['contradiction']} | {a3['contradiction']} | {g['c03_extra_contradictions_vs_c02'][k]} | {g['c03_fewer_contradictions_vs_c02'][k]} | "
                 f"{a2['unanimous_definite']} | {a3['unanimous_definite']} | {a2['mean_unknown_calls']} | {a3['mean_unknown_calls']} |")
    L += ["", "- C02 中候选之间只换了参考图，所以 C02 的矛盾与参考图相关；C03 相对 C02 新增的矛盾与加入知识相关。两者都只是关联。",
          "- 每题平均 unknown 调用约 0.04（= 1/28）的属性，来自第 7 条所述的截断调用。", "",
          "## 2. 加入知识前后（同一测试图、同一候选、同一参考图）", "",
          f"- 属性对（候选 × 属性）{t.get('pairs')} 个；q 改变 {t.get('q_changed')}：UNKNOWN → 确定值 {t.get('unknown_to_definite')}，确定值 → UNKNOWN {t.get('definite_to_unknown')}，"
          f"确定值 → 另一确定值 {t.get('definite_to_other')}。",
          f"- 改变后与该候选知识预期一致（原来不一致）{t.get('toward_knowledge')}；改变后不再一致 {t.get('away_from_knowledge')}。",
          f"- q 落在该候选知识预期中：C02 {t.get('c02_q_in_knowledge')}，C03 {t.get('c03_q_in_knowledge')}（有知识预期的属性对共 {t.get('has_knowledge')}）。",
          f"- r 改变 {t.get('r_changed')}，其中趋向知识预期 {t.get('r_toward_knowledge')}；采用的关系改变 {t.get('used_changed')}。", "",
          "| 属性 | q 改变 | UNKNOWN→确定 | 确定→UNKNOWN | 趋向知识 | 远离知识 | r 改变 | r 趋向知识 |", "|---|---|---|---|---|---|---|---|"]
    for k in KEYS:
        b = g["knowledge_change"]["per_attribute"][k]
        L.append(f"| {k} | {b.get('q_changed', 0)} | {b.get('unknown_to_definite', 0)} | {b.get('definite_to_unknown', 0)} | {b.get('toward_knowledge', 0)} | "
                 f"{b.get('away_from_knowledge', 0)} | {b.get('r_changed', 0)} | {b.get('r_toward_knowledge', 0)} |")
    L += ["", "## 3. 共享属性与判别属性对得分的贡献（S01，M03–M06 所用）", "",
          "| 模式 | 两两候选共有证据的属性实例 | 其中有贡献（双方证据不同） | 占比 | F-T02 答错题中 GT 对原 Top-1：d > 0 / = 0 / < 0 | 其中共有证据 / 有贡献 |",
          "|---|---|---|---|---|---|"]
    for m in MODES:
        x = sd[m]
        gp = x["gt_vs_ft02_top1_on_ft02_errors"]
        L.append(f"| {m} | {x['shared_attribute_instances']} | {x['discriminative_instances']} | {pct(x['discriminative_share'])} | "
                 f"{gp['d_pos']} / {gp['d_zero']} / {gp['d_neg']} | {gp['shared']} / {gp['discriminative']} |")
    L += ["", "按属性（共有证据实例 / 有贡献实例）：", "", "| 属性 | C02 | C03 |", "|---|---|---|"]
    for k in KEYS:
        p2, p3 = sd["C02"]["per_attribute"].get(k, {}), sd["C03"]["per_attribute"].get(k, {})
        L.append(f"| {k} | {p2.get('shared', 0)} / {p2.get('discriminative', 0)} | {p3.get('shared', 0)} / {p3.get('discriminative', 0)} |")
    L += ["", "F-T02 答错题中，支持 GT 或原 Top-1 的属性（实例数）：", ""]
    for m in MODES:
        gp = sd[m]["gt_vs_ft02_top1_on_ft02_errors"]
        L.append(f"- {m}：支持 GT {gp['attr_up'] or '无'}；支持原 Top-1 {gp['attr_down'] or '无'}")
    shp = g["copeland_shape"]
    L += ["", "Copeland 分数的形态（每题一次）：", "", "| 模式 | 原 Top-1 与他人并列最高 | 原 Top-1 唯一最高 | 有候选高于原 Top-1 | 全部为 0 |", "|---|---|---|---|---|"]
    for m in MODES:
        L.append(f"| {m} | {shp[m].get('top1_tied_at_max', 0)} | {shp[m].get('top1_unique_max', 0)} | {shp[m].get('another_candidate_above_top1', 0)} | {shp[m].get('all_zero', 0)} |")
    L += ["", "R02 的回退原因“第一名已经最好”在这里大多来自并列：并列时按 F-T02 顺序取原 Top-1。", "",
          "## 4. 参考图质量与可比较性", "",
          f"- Stage A 用到的参考图 {rq['references_used']} 张。模态：{json.dumps(rq['modality'], ensure_ascii=False)}；来源：{json.dumps(rq['source_type'], ensure_ascii=False)}。",
          f"- 10B.9 风险标记（一张图可有多个）：{json.dumps(rq['flags_10b9'], ensure_ascii=False)}。",
          f"- 参考图短边：最小 {rq['min_side_px']['min']} px，中位 {rq['min_side_px']['median']} px，短于 300 px 的 {rq['min_side_px']['under_300']} 张。",
          f"- 测试图是 TopCam 1000×1000 整图；工作端框的中位尺寸 {rq['query_working_end_box_px']['median_w_h']} px（{rq['query_working_end_box_px']['n']} 题；来自定位缓存，只用于定位，不是 GT，V01 中未送入模型）。",
          "- 可比较性标签：", "", "| 模式 | " + " | ".join(sorted({k for m in MODES for k in rq["comparability"][m]})) + " |",
          "|---|" + "---|" * len({k for m in MODES for k in rq["comparability"][m]})]
    labs = sorted({k for m in MODES for k in rq["comparability"][m]})
    for m in MODES:
        L.append(f"| {m} | " + " | ".join(str(rq["comparability"][m].get(x, 0)) for x in labs) + " |")
    L += ["", f"- 参考图描述为 unknown 的比例（按参考图模态）：{json.dumps(rq['r_unknown_share_by_reference_modality'], ensure_ascii=False)}。",
          f"- 采用关系的作废原因：{json.dumps(rq['relation_void_flags'], ensure_ascii=False)}（query_conflict / query_outlier 来自跨候选一致性规则，inconsistent 是模型关系与它自己的 q、r 不符）。",
          f"- 同一参考图在 2 题以上出现时，同一属性的 r 每题都相同：{json.dumps(rq['same_reference_description_stability'], ensure_ascii=False)}。", "",
          "## 5. 有人工依据的观察（11A AI 辅助人工审查，只覆盖 3 个属性）", "",
          "人工条件：E01 TopCam 整图（与 V01 同一张图），E02 TopCam 工作端裁剪，E03 SideView，E04 二者结合。只有 E01 与 V01 的输入相同；其他条件下人工能看到 V01 中模型看不到的细节，只作参考。计数单位是候选调用。", ""]
    L += _hb_table(hb)
    L += ["", "## 6. F-T02 答错题的失败形态", "", "| 形态 | 题数 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(g["ft02_error_categories"].items())]
    L += ["", "## 7. 截断的调用", "", "| 模式 | 输出 token | 解析出的属性数 | 候选是 GT | 候选是 F-T02 Top-1 |", "|---|---|---|---|---|"]
    L += [f"| {x['mode']} | {x['out_tok']} | {x['attributes_parsed']} | {x['candidate_is_gt']} | {x['candidate_is_ft02_top1']} |" for x in g["truncated_calls"]]
    return "\n".join(L) + "\n"


def md_local(g: dict, local: dict) -> str:
    L = ["# Phase 13 Stage A V01：典型失败案例（本地，含 GT，不提交）", "",
         "- d = S01 下 GT 对比较对象的净属性单位；比较对象：F-T02 答错时是原 Top-1，重排序破坏时是该方法的新 Top-1。",
         "- 没有人工审查依据的视觉判断，只能算待核验。逐属性细节请在交互页面中查看。", ""]
    for x in local["cases"]:
        L += [f"## {x['sample']} · {x['pair']} · GT {x['gt']}（F-T02 第 {x['gt_rank0']} 名）· F-T02 Top-1 {x['ft02_top1']}",
              f"- 纠正：{x['corrected'] or '无'}；破坏：{x['broken'] or '无'}；GT 与错误候选并列：{x['ties'] or '无'}"]
        for m, v in x["modes"].items():
            L += [f"- **{m}**（对比 {v['other']}，{v['other_role']}）：Copeland GT {v['copeland_gt']} / 对比对象 {v['copeland_other']}，d {v['d_gt_other']}，共有证据属性 {v['shared']}",
                  f"  - 支持 GT：{v['attrs_for_gt'] or '无'}；支持对比对象：{v['attrs_against_gt'] or '无'}",
                  f"  - 采用为 DIFFERENT：GT {v['gt_different_used'] or '无'}；对比对象 {v['other_different_used'] or '无'}",
                  f"  - 本题跨候选矛盾的属性：{v['contradictory_attributes'] or '无'}"]
        if x["modes"].get("C03"):
            L.append(f"- GT 候选加入知识后 q 改变的属性：{x['modes']['C03']['gt_q_changed_c02_c03'] or '无'}")
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ page
def page(data: dict) -> str:
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
    h = hashlib.sha256(js.encode()).hexdigest()
    js = js.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    tpl = TEMPLATE.read_text(encoding="utf-8")
    return tpl.replace("__DATA_SHA256__", h).replace("__DATA__", js)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--view", default="V01")
    ap.add_argument("--stage", default="A")
    ap.add_argument("--review11a2", nargs="*", default=[])
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--kb-root", default=None)
    ap.add_argument("--out", default="reports/phase13_description_review.html")
    ap.add_argument("--out-local", default="reports/phase13_description_review_local.md")
    ap.add_argument("--out-public", default="../reports/phase13_description_review.json", help="aggregate json; the .md goes next to it")
    a = ap.parse_args(argv)
    data = build(a)
    agg, local = diagnostics(data)
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(data), encoding="utf-8")
    pub = resolve_path(a.out_public)
    pub.parent.mkdir(parents=True, exist_ok=True)
    write_json(pub, agg)
    pub.with_suffix(".md").write_text(md_public(agg), encoding="utf-8")
    loc = resolve_path(a.out_local)
    loc.write_text(md_local(agg, local), encoding="utf-8")
    ck = data["checks"]
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB, {len(data['samples'])} samples); {pub} (+ .md); {loc}")
    print(f"checks: prompts {ck.get('prompt_verified')}/{ck.get('calls')}, parse {ck.get('parse_verified')}/{ck.get('calls')}, "
          f"scoring {ck.get('scoring_reproduced')}/{ck.get('scoring_checked')}")
    bad = ck.get("calls", 0) - ck.get("prompt_verified", 0) + ck.get("calls", 0) - ck.get("parse_verified", 0) + ck.get("scoring_checked", 0) - ck.get("scoring_reproduced", 0)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
