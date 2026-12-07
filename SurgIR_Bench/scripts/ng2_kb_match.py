#!/usr/bin/env python3
"""Next Generation phase 2A-1: KB-only cross-product part matching (SurgIR-KB read-only; no benchmark data, no VLM).

  python scripts/ng2_kb_match.py              # after scripts/ng2_audit.py (needs docs/ng2_kb_image_review.csv)

Units are product groups of the phase-2 inventory (products sharing an image are one group). A group is in the pool
when it has no image reviewed as `mismatch`, at least one global image reviewed `whole` and at least one part image
reviewed `we` (sensitivity: `we` or `face`). Every pool group is a query; its gallery is every other pool group with
no image related to any of the query's images (same bytes, pHash link, same source page, DINOv2 near-identity; see
retrieval/ng2_kb.py) - the whole group is dropped, so every level of a query sees the same reference groups.

Levels (cosine of L2-normalised features; a group scores the max over its image pairs, a type the max over its groups):
  L0  SigLIP2 global vs global            L1  SigLIP2 working end vs working end (official part images)
  L2  SigLIP2 handle vs handle            L3  SigLIP2 working end vs handle (non-corresponding, negative control)
  L3b SigLIP2 handle vs working end       L4  DINOv2 working end vs working end (stored SurgIR-KB vectors)
  L0d DINOv2 global vs global (encoder-matched control for L4)
  L0+L1, L0+L1+L2: equal-weight reciprocal-rank fusion (k = 60) of the type rankings
Handle crops are the ring-pair boxes (retrieval/part_roi.py) of the query's / reference's `whole` global images; L2,
L3, L3b and the fusion with L2 are compared on the groups that have one (pool_H), with L0 / L1 re-scored on that pool.
SigLIP2 input: pad to a square with the border-median colour, then the model's own resize (fixed for every level).

Settings: main (all images, all other groups), cross_brand (references of another manufacturer only), photo_photo,
drawing_drawing, photo_drawing, drawing_photo (query / reference images restricted by modality), main_we_face (parts
reviewed `we` or `face`). Every rule is fixed here before the first run; nothing is tuned on the results.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, stable_hash, utc_now, write_json)
from surgir_bench.evaluation.paired import mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.retrieval import part_roi  # noqa: E402
from surgir_bench.retrieval.encoders import l2n, make_encoder, pad_to_square  # noqa: E402
from surgir_bench.retrieval.ng2_kb import INVENTORY_VERSION, Inventory  # noqa: E402

RRF_K = 60
LEVELS = {"L0": ("siglip2", "global", "global"), "L1": ("siglip2", "part", "part"), "L2": ("siglip2", "handle", "handle"),
          "L3": ("siglip2", "part", "handle"), "L3b": ("siglip2", "handle", "part"), "L4": ("dinov2", "part", "part"),
          "L0d": ("dinov2", "global", "global")}
FUSIONS = {"L0+L1": ("L0", "L1"), "L0+L1+L2": ("L0", "L1", "L2")}
SETTINGS = {"main": (None, None, "any", ("we",)), "cross_brand": (None, None, "other", ("we",)),
            "photo_photo": ("photo", "photo", "any", ("we",)), "drawing_drawing": ("illustration", "illustration", "any", ("we",)),
            "photo_drawing": ("photo", "illustration", "any", ("we",)), "drawing_photo": ("illustration", "photo", "any", ("we",)),
            "main_we_face": (None, None, "any", ("we", "face"))}
POOL_LEVELS = ("L0", "L1", "L4", "L0d", "L0+L1")
POOL_H_LEVELS = ("L0", "L1", "L2", "L3", "L3b", "L0+L1+L2")
COMPARE = {"pool": [("L1", "L0"), ("L4", "L0d"), ("L4", "L1"), ("L0+L1", "L0")],
           "pool_H": [("L2", "L0"), ("L1", "L3"), ("L0+L1+L2", "L0")]}
GATE = "2B runs only if, in `main`: [L1 - L0 or (L0+L1) - L0] R@1 has a group-bootstrap 95% lower bound > 0 AND L1 - L3 " \
       "R@1 on pool_H has a lower bound > 0, AND the query working-end ROI is usable in the 2A-0 audit"


def read_review(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def build_pool(inv: Inventory, review: dict, part_ok: tuple, q_mod, g_mod) -> tuple[dict, dict]:
    """Query-side and gallery-side image sets per pool group (modality filters applied per side)."""
    side = {}
    for which, mod in (("q", q_mod), ("g", g_mod)):
        out = {}
        for gid, g in inv.groups.items():
            imgs = g["global"] + g["part"]
            if any(review[i]["review_view"] == "mismatch" for i in imgs if i in review):
                continue
            gl = [i for i in g["global"] if review[i]["review_view"] == "whole" and (mod is None or inv.modality(i) == mod)]
            pa = [i for i in g["part"] if review[i]["review_view"] in part_ok and (mod is None or inv.modality(i) == mod)]
            if gl and pa:
                out[gid] = {"global": gl, "part": pa}
        side[which] = out
    return side["q"], side["g"]


def related_groups(inv: Inventory, gids: list[str]) -> dict[str, set]:
    img_group = defaultdict(set)
    for gid in gids:
        for i in inv.groups[gid]["global"] + inv.groups[gid]["part"]:
            img_group[i].add(gid)
    imgs = sorted(img_group)
    rel = defaultdict(set)
    why = Counter()
    for x in range(len(imgs)):
        for y in range(x + 1, len(imgs)):
            r = inv.related(imgs[x], imgs[y])
            if r:
                why.update(r)
                for a in img_group[imgs[x]]:
                    for b in img_group[imgs[y]]:
                        if a != b:
                            rel[a].add(b)
                            rel[b].add(a)
    related_groups.why = dict(why)
    return rel


class Features:
    """SigLIP2 features of globals, parts and handle crops (cached); stored SurgIR-KB DINOv2 vectors."""

    def __init__(self, inv: Inventory, enc_cfg: dict, cache_dir: Path):
        self.inv, self.cfg, self.cache_dir = inv, enc_cfg, cache_dir
        self.enc = None
        self.vec: dict[tuple, np.ndarray] = {}
        self.handles: dict[str, list] = {}

    def handle_boxes(self, iid: str) -> list:
        if iid not in self.handles:
            from PIL import Image
            with Image.open(self.inv.path(iid)) as im:
                im = im.convert("RGB")
            r = part_roi.ring_pair(im)
            self.handles[iid] = [r["box"]] if r["status"] == "ok" else []
        return self.handles[iid]

    def ensure(self, keys: list[tuple]) -> None:
        """keys: ('global'|'part', iid) or ('handle', iid, box)."""
        todo = [k for k in keys if ("siglip2",) + k not in self.vec]
        if not todo:
            return
        ident = {"model": self.cfg.get("model_id"), "rev": self.cfg.get("model_revision"), "pre": "pad_square_bgmedian+processor", "roi": part_roi.ROI_VERSION}
        path = self.cache_dir / f"siglip2_{stable_hash([ident, sorted(map(str, todo))])[:16]}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=False)
            X = z["X"]
        else:
            from PIL import Image
            if self.enc is None:
                self.enc = make_encoder("siglip2", self.cfg).load()
            ims = []
            for k in todo:
                with Image.open(self.inv.path(k[1])) as im:
                    im = im.convert("RGB")
                if k[0] == "handle":
                    im = part_roi.crop(im, k[2])
                ims.append(pad_to_square(im))
            X = self.enc.encode_images(ims)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, X=X)
        for k, x in zip(todo, X):
            self.vec[("siglip2",) + k] = x

    def get(self, encoder: str, key: tuple) -> np.ndarray:
        if encoder == "dinov2":
            return self.inv.dino[key[1]]
        return self.vec[("siglip2",) + key]


def keys_of(feat: Features, kind: str, imgs: dict) -> list[tuple]:
    if kind == "handle":
        return [("handle", i, tuple(b)) for i in imgs["global"] for b in feat.handle_boxes(i)]
    return [(kind, i) for i in imgs[kind]]


def type_scores(feat, enc, q_keys, refs) -> tuple[dict, dict]:
    """refs: [(gid, type, keys)] -> best score per type and the (gid, key) behind it."""
    Q = np.stack([feat.get(enc, k) for k in q_keys])
    best, src = {}, {}
    for gid, t, ks in refs:
        if not ks:
            continue
        G = np.stack([feat.get(enc, k) for k in ks])
        S = Q @ G.T
        j = int(S.max(axis=0).argmax())
        s = float(S.max())
        if s > best.get(t, -np.inf):
            best[t], src[t] = s, (gid, ks[j])
    return best, src


def finite(x: float) -> float | None:
    return round(float(x), 6) if np.isfinite(x) else None


def ranking(scores: dict) -> list[str]:
    return sorted(scores, key=lambda t: (-scores[t], t))


def record(inv, gt, order) -> dict:
    fam = inv.family(gt)
    same = [t for t in order if inv.family(t) == fam]
    return {"rank": order.index(gt) + 1, "n_types": len(order), "top5": order[:5],
            "family_rank": same.index(gt) + 1, "n_family_types": len(same)}


def evaluate(inv, feat, qside, gside, rel, brand_rule, levels, need_handle) -> dict:
    """Per level: {query gid: record}. Queries / references limited to groups with handles when need_handle."""
    out = {lv: {} for lv in levels}
    pool_q = {g: v for g, v in qside.items() if not need_handle or keys_of(feat, "handle", v)}
    pool_g = {g: v for g, v in gside.items() if not need_handle or keys_of(feat, "handle", v)}
    for q, qi in sorted(pool_q.items()):
        qb = set(inv.groups[q]["brands"])
        gal = [g for g in sorted(pool_g) if g != q and g not in rel.get(q, set())
               and (brand_rule == "any" or not (set(inv.groups[g]["brands"]) & qb))]
        gt = inv.groups[q]["type_id"]
        if gt not in {inv.groups[g]["type_id"] for g in gal}:
            continue
        per = {}
        for lv in [x for x in levels if x in LEVELS]:
            enc, qk, gk = LEVELS[lv]
            q_keys = keys_of(feat, qk, qi)
            refs = [(g, inv.groups[g]["type_id"], keys_of(feat, gk, pool_g[g])) for g in gal]
            sc, src = type_scores(feat, enc, q_keys, refs)
            types = sorted({t for _, t, _ in refs})
            for t in types:                       # every gallery type is ranked; a type without features ranks last
                sc.setdefault(t, -np.inf)
            order = ranking(sc)
            per[lv] = order
            out[lv][q] = record(inv, gt, order) | {"best": {t: [src[t][0], list(src[t][1][1:])] for t in order[:3] if t in src},
                                                   "gt_score": finite(sc[gt]), "top1_score": finite(sc[order[0]])}
        for name in [x for x in levels if x in FUSIONS]:
            parts = FUSIONS[name]
            types = per[parts[0]]
            rr = {t: sum(1.0 / (RRF_K + per[p].index(t) + 1) for p in parts) for t in types}
            out[name][q] = record(inv, gt, ranking(rr))
    return out


def metrics(recs: dict) -> dict:
    r = [x["rank"] for x in recs.values()]
    fam = [x for x in recs.values() if x["n_family_types"] >= 2]
    if not r:
        return {"n": 0}
    return {"n": len(r), "R@1": round(float(np.mean([x == 1 for x in r])), 4), "R@5": round(float(np.mean([x <= 5 for x in r])), 4),
            "MRR": round(float(np.mean([1 / x for x in r])), 4), "types_mean": round(float(np.mean([x["n_types"] for x in recs.values()])), 1),
            "family_n": len(fam), "family_R@1": round(float(np.mean([x["family_rank"] == 1 for x in fam])), 4) if fam else None,
            "family_types_mean": round(float(np.mean([x["n_family_types"] for x in fam])), 2) if fam else None}


def compare(inv, new: dict, ref: dict, k: int, n_resamples: int) -> dict:
    qs = sorted(set(new) & set(ref))
    a = [ref[q]["rank"] <= k for q in qs]
    b = [new[q]["rank"] <= k for q in qs]
    gained = [q for q, x, y in zip(qs, a, b) if y and not x]
    lost = [q for q, x, y in zip(qs, a, b) if x and not y]
    out = {"n": len(qs), "diff": round(float(np.mean(b) - np.mean(a)), 4), "gained": len(gained), "lost": len(lost),
           "mcnemar_p": float(f"{mcnemar_exact(len(lost), len(gained)):.4g}"), "gained_ids": gained, "lost_ids": lost}
    for unit, key in (("group", lambda q: q), ("type", lambda q: inv.groups[q]["type_id"])):
        bs = paired_bootstrap(a, b, [key(q) for q in qs], n_resamples=n_resamples)
        out[f"ci95_{unit}"] = [round(bs["ci_low"], 4), round(bs["ci_high"], 4)]
    return out


def per_family(inv, recs: dict) -> dict:
    by = defaultdict(list)
    for q, x in recs.items():
        by[inv.family(inv.groups[q]["type_id"])].append(x["rank"])
    return {f: {"n": len(v), "R@1": round(float(np.mean([r == 1 for r in v])), 3), "R@5": round(float(np.mean([r <= 5 for r in v])), 3)}
            for f, v in sorted(by.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--review", default="docs/ng2_kb_image_review.csv")
    ap.add_argument("--audit", default="reports/ng2_audit_dev_v2.json")
    ap.add_argument("--encoders", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--cache", default="retrieval/ng2_kb/_cache")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng2_kb_match.md")
    ap.add_argument("--page", default="reports/ng2_kb_match_cases.html")
    a = ap.parse_args()
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    inv = Inventory(resolve_path(a.kb_root), types)
    review = read_review(resolve_path(a.review))
    if not all(r["review_view"] for r in review.values()):
        raise SystemExit("the KB image checklist is not fully reviewed")
    enc_cfg = load_yaml(resolve_path(a.encoders))["encoders"]["siglip2"]
    feat = Features(inv, enc_cfg, resolve_path(a.cache))

    rel = related_groups(inv, sorted(inv.groups))
    rep = {"phase": "Next Generation phase 2A-1: KB-only cross-product part matching", "exploratory": True, "created_at": utc_now(),
           "inventory_version": INVENTORY_VERSION, "roi_version": part_roi.ROI_VERSION, "kb_sources": inv.sources,
           "review_sha256": sha256_file(resolve_path(a.review)), "siglip2": {k: enc_cfg.get(k) for k in ("model_id", "model_revision")},
           "dinov2": {k: inv.vis_meta.get(k) for k in ("model_id", "revision", "image_size", "preprocess_version", "feature")},
           "rrf_k": RRF_K, "gate_rule": GATE, "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "relations": related_groups.why, "settings": {}, "n_resamples": a.n_resamples}
    all_recs = {}
    for name, (q_mod, g_mod, brand_rule, part_ok) in SETTINGS.items():
        qside, gside = build_pool(inv, review, part_ok, q_mod, g_mod)
        keys = set()
        for side in (qside, gside):
            for v in side.values():
                for kind in ("global", "part", "handle"):
                    keys.update(keys_of(feat, kind, v))
        feat.ensure(sorted(keys, key=str))
        res = {"pool": evaluate(inv, feat, qside, gside, rel, brand_rule, POOL_LEVELS, False)}
        res["pool_H"] = evaluate(inv, feat, qside, gside, rel, brand_rule, POOL_H_LEVELS, True)
        s = {"query_groups": len(qside), "gallery_groups": len(gside),
             "queries_with_gt_type_in_gallery": len(res["pool"]["L0"]),
             "queries_with_handle": sum(bool(keys_of(feat, "handle", v)) for v in qside.values()),
             "evaluable_pool_H": len(res["pool_H"]["L0"])}
        for pool, lv in res.items():
            s[pool] = {x: metrics(r) for x, r in lv.items()}
            s[f"{pool}_comparisons"] = {}
            for new, ref in COMPARE[pool]:
                if res[pool][new] and res[pool][ref]:
                    s[f"{pool}_comparisons"][f"{new} vs {ref}"] = {f"R@{k}": compare(inv, res[pool][new], res[pool][ref], k, a.n_resamples) for k in (1, 5)}
        if name == "main":
            s["per_family"] = {lv: per_family(inv, res["pool"][lv]) for lv in ("L0", "L1", "L4", "L0+L1")}
            s["per_family_H"] = {lv: per_family(inv, res["pool_H"][lv]) for lv in ("L0", "L1", "L2", "L3")}
            # complementarity of the global and working-end rankings at R@1
            c = Counter((res["pool"]["L0"][q]["rank"] == 1, res["pool"]["L1"][q]["rank"] == 1) for q in res["pool"]["L0"])
            s["complementarity_R@1"] = {"both": c[(True, True)], "L0_only": c[(True, False)], "L1_only": c[(False, True)], "neither": c[(False, False)]}
            s["brands_of_queries"] = dict(Counter("+".join(inv.groups[q]["brands"]) for q in res["pool"]["L0"]))
            missing = Counter()
            for gid, g in inv.groups.items():
                labs = [review[i]["review_view"] for i in g["part"]]
                if not any(x == "we" for x in labs):
                    missing["no_reviewed_working_end"] += 1
                if not any(feat.handle_boxes(i) for i in g["global"] if review[i]["review_view"] == "whole"):
                    missing[f"no_handle_crop:{inv.family(g['type_id'])}"] += 1
            s["missing_parts"] = dict(sorted(missing.items()))
        rep["settings"][name] = s
        all_recs[name] = res
    # gate
    m = rep["settings"]["main"]
    c01 = m["pool_comparisons"]["L1 vs L0"]["R@1"]["ci95_group"][0]
    cf = m["pool_comparisons"]["L0+L1 vs L0"]["R@1"]["ci95_group"][0]
    c13 = m["pool_H_comparisons"]["L1 vs L3"]["R@1"]["ci95_group"][0]
    audit = json.loads(resolve_path(a.audit).read_text()) if resolve_path(a.audit).exists() else {}
    roi_ok = ((audit.get("roi") or {}).get("query_top_working_end") or {}).get("decision") == "usable" \
        or ((audit.get("roi") or {}).get("query_side_view_working_end") or {}).get("decision") == "usable"
    rep["gate"] = {"L1-L0 R@1 lower bound": c01, "(L0+L1)-L0 R@1 lower bound": cf, "L1-L3 R@1 lower bound (pool_H)": c13,
                   "query working-end ROI usable": roi_ok,
                   "local_signal": bool((c01 > 0 or cf > 0) and c13 > 0), "pass": bool((c01 > 0 or cf > 0) and c13 > 0 and roi_ok)}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep | {"records": {k: {p: v for p, v in r.items()} for k, r in all_recs.items() if k in ("main", "cross_brand")}})
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    cases_page(resolve_path(a.page), inv, feat, review, all_recs["main"]["pool"], m)
    return 0


def markdown(rep: dict) -> str:
    L = [f"# {rep['phase']} (exploratory)", "", f"* created {rep['created_at']}; inventory {rep['inventory_version']}; ROI {rep['roi_version']}",
         f"* group relations excluded (image pairs by reason): {rep['relations']}", f"* gate rule: {rep['gate_rule']}", ""]
    for name, s in rep["settings"].items():
        L += [f"## {name}", "", f"* query groups {s['query_groups']}, gallery groups {s['gallery_groups']}, evaluable {s['queries_with_gt_type_in_gallery']}, "
              f"with handle {s['queries_with_handle']}, evaluable on pool_H {s['evaluable_pool_H']}", ""]
        for pool in ("pool", "pool_H"):
            L += [f"| {pool} level | n | R@1 | R@5 | MRR | types | family n | family R@1 | family types |", "|---|---|---|---|---|---|---|---|---|"]
            for lv, x in s[pool].items():
                if x.get("n"):
                    L.append(f"| {lv} | {x['n']} | {x['R@1']:.1%} | {x['R@5']:.1%} | {x['MRR']:.3f} | {x['types_mean']} | {x['family_n']} | "
                             f"{'-' if x['family_R@1'] is None else format(x['family_R@1'], '.1%')} | {x['family_types_mean']} |")
                else:
                    L.append(f"| {lv} | 0 | - | - | - | - | - | - | - |")
            L.append("")
            comps = s[f"{pool}_comparisons"]
            if comps:
                L += ["| comparison | k | diff | +/- (p) | CI groups | CI types |", "|---|---|---|---|---|---|"]
                for c, d in comps.items():
                    for k, x in d.items():
                        L.append(f"| {c} | {k} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p']:.3g}) | "
                                 f"[{x['ci95_group'][0] * 100:+.1f}, {x['ci95_group'][1] * 100:+.1f}] | [{x['ci95_type'][0] * 100:+.1f}, {x['ci95_type'][1] * 100:+.1f}] |")
                L.append("")
        for k in ("complementarity_R@1", "brands_of_queries", "missing_parts", "per_family", "per_family_H"):
            if k in s:
                L.append(f"* {k}: {json.dumps(s[k])}")
        L.append("")
    L += ["## Gate", "", f"* {json.dumps(rep['gate'])}"]
    return "\n".join(L) + "\n"


def cases_page(out: Path, inv, feat, review, recs, m) -> None:
    """Local page: recovered / degraded queries of L1 vs L0 (main), with the best reference image per top type."""
    from PIL import Image

    def tb(iid, box=None):
        with Image.open(inv.path(iid)) as im:
            im = im.convert("RGB")
        if box:
            im = part_roi.crop(im, box)
        im.thumbnail((150, 150))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    comp = m["pool_comparisons"]["L1 vs L0"]["R@1"]
    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 2A-1 KB matching cases (local)</title><style>body{font:13px system-ui;margin:16px}"
         ".c{border:1px solid #ccc;margin:10px 0;padding:6px} img{max-width:150px;max-height:150px;margin:2px;vertical-align:top} .gt{outline:3px solid #2a7}</style>",
         "<h1>NG phase 2A-1: L1 (working end) vs L0 (global), main setting - local file</h1><p>Manufacturer images: local research use only. "
         "Green outline = the query's type.</p>"]
    for title, ids in (("L1 right, L0 wrong (recovered)", comp["gained_ids"]), ("L0 right, L1 wrong (degraded)", comp["lost_ids"])):
        H.append(f"<h2>{title}: {len(ids)}</h2>")
        for q in ids:
            g = inv.groups[q]
            gt = g["type_id"]
            row = [f"<div class='c'><b>{html.escape(q)}</b> ({html.escape(gt[5:])}, {'+'.join(g['brands'])})<br>query: "]
            row += [f"<img src='{tb(i)}'>" for i in g["global"] if review[i]["review_view"] == "whole"][:1]
            row += [f"<img src='{tb(i)}'>" for i in g["part"] if review[i]["review_view"] == "we"][:1]
            for lv in ("L0", "L1"):
                r = recs[lv][q]
                row.append(f"<br>{lv} (GT rank {r['rank']}/{r['n_types']}): ")
                for t, (gid, key) in r["best"].items():
                    box = key[1] if len(key) > 1 else None
                    row.append(f"<img class='{'gt' if t == gt else ''}' title='{html.escape(t)}' src='{tb(key[0], box)}'>")
            H.append("".join(row) + "</div>")
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
