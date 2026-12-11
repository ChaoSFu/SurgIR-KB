#!/usr/bin/env python3
"""Phase 10B.3 KDVER inference side (docs/phase10b3_protocol.md). dev_v2 TopCam-only; never reads GT; no SideView pixel,
feature, score or ranking (SideView sha256 strings of questions.jsonl only locate TopCam rows of frozen caches).

  python scripts/run_phase10b3.py audit       # frozen assets, KB hashes, frozen rankings
  python scripts/run_phase10b3.py knowledge   # Stage 1: attribute index, pairwise differences, KB cross-check (no images)
  python scripts/run_phase10b3.py parts       # Stage 2: masks, PCA / grid regions, crops encoded (pooled), roles, 180-degree check
  python scripts/run_phase10b3.py evidence    # Stage 3-4: per-record Top-10 pairwise evidence for M00-M06 (+ shuffled control)
  python scripts/run_phase10b3.py tokens      # pre-registered conditional S00 control on the same semantic regions (M03 / M04);
                                              # run only after the evaluator reports the trigger (protocol section 5)
  python scripts/run_phase10b3.py timing      # online latency per TopCam image (Mac MPS)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file,  # noqa: E402
                                 stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.kdver import VERSION  # noqa: E402
from surgir_bench.kdver import knowledge as K  # noqa: E402
from surgir_bench.kdver import matching as M  # noqa: E402
from surgir_bench.kdver import parts as PT  # noqa: E402
from surgir_bench.local_visual_matching import foreground_patches as FP  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching.localization import generic_foreground as GF  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10b3.yaml"
OPP = {"END_A": "END_B", "CENTER": "CENTER", "END_B": "END_A"}


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class Ctx:
    def __init__(self, a):
        self.a = a
        self.cfg = load_yaml(resolve_path(CONFIG))
        if self.cfg["view"] != "topCam":
            raise SystemExit("Phase 10B.3 is TopCam-only")
        self.sl_path = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(self.sl_path)                       # refuses any test list
        self.kb = resolve_path(a.kb_root)
        self.bench = resolve_path(a.benchmark_root)
        self.data_root = resolve_path(a.dataset_root)
        self.assets = F.load_assets(self.kb, own_cache=None)
        self.types, self.ref_types, self.angles = self.assets["types"], self.assets["ref_types"], self.assets["angles"]
        self.reps = self.assets["fkb"].reps
        self.n_ref, self.n_ang = len(self.reps), len(self.angles)
        qidx = IN.query_index(self.bench / "questions.jsonl", self.ids)      # metadata only (sha256 / path strings)
        self.cache_rows = [i for i, m in enumerate(qidx["images"]) if m["view"] == "topCam"]
        self.timgs = [qidx["images"][i] for i in self.cache_rows]
        pos = {r: j for j, r in enumerate(self.cache_rows)}
        self.rec2t = np.array([pos[r] for r in qidx["top_rows"]])
        del qidx
        self.out = resolve_path(self.cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.p10a, self.p10b1, self.p10b2 = (resolve_path(self.cfg[k]) for k in ("phase10a_dir", "phase10b1_dir", "phase10b2_dir"))
        tax = bp1tax.load(self.bench / "phase1_taxonomy_v1.json")            # frozen taxonomy (no sample labels)
        self.family = {t: tax["type_l1"].get(tax["eval_type"].get(t, t)) for t in self.types}

    def kb_hash(self):
        if str(self.kb / "src") not in sys.path:
            sys.path.insert(0, str(self.kb / "src"))
        from surgir_kb.kb_v2.registry import kb_v1_hash
        return kb_v1_hash(self.kb / "data")

    def frozen_rankings(self) -> dict[str, dict[str, list[str]]]:
        man = read_json(self.p10b2 / "baselines" / "rank_manifest.json")
        out = {}
        for n, pre in self.cfg["expected"]["frozen_rankings_sha256_prefix"].items():
            f = self.p10b2 / "baselines" / "rankings" / f"{n}.jsonl"
            h = sha256_file(f)
            if not h.startswith(pre) or man["rankings"][n] != h:
                raise SystemExit(f"frozen ranking {n} changed")
            out[n] = {r["sample_id"]: r["ranking"] for r in read_jsonl(f)}
        return out

    def knowledge_inputs(self):
        kc = self.cfg["knowledge"]
        cards = {r["instrument_type_id"]: r for r in read_jsonl(self.kb / kc["type_cards"])}
        facts = {r["fact_id"]: r for r in read_jsonl(self.kb / kc["facts"])}
        obs = load_yaml(self.kb / kc["observability"])
        return cards, facts, obs

    def encoder(self):
        from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder
        from surgir_bench.retrieval.encoders import make_encoder
        sig, _, _ = F.siglip2_config(self.cfg["encoder_settings"])
        e = make_encoder("siglip2", sig).load()
        return e, PatchEncoder(e, 384, batch_size=16)


# ---------------------------------------------------------------------------------------------------- audit
def audit(a) -> int:
    c = Ctx(a)
    ex = c.cfg["expected"]
    h0 = c.kb_hash()
    ident = c.assets["identity"]
    c.frozen_rankings()
    checks = {"kb_v1_prefix": h0["sha256"].startswith(ex["kb_v1_sha256_prefix"]),
              "fineg_prefix": ident["fineg_kb"]["content_hash"].startswith(ex["fineg_content_hash_prefix"]),
              "references_373": c.n_ref == ex["references"], "types_94": len(c.types) == ex["types"], "records_124": len(c.ids) == ex["records"],
              "topcam_images_94": len(c.timgs) == ex["topcam_images"] == len({m["sha256"] for m in c.timgs}),
              "only_topcam_rows": all(m["view"] == "topCam" for m in c.timgs), "frozen_rankings_unchanged": True,
              "kb_parts_without_annotations": not any(p.get("bbox_xyxy") or p.get("crop_path") for p in read_jsonl(c.kb / "data/processed/parts.jsonl"))}
    h1 = c.kb_hash()
    checks["kb_v1_unchanged"] = h0 == h1
    (c.out / "audit").mkdir(exist_ok=True)
    write_json(c.out / "audit" / "audit.json", {"stage": "p10b3_audit", "created_at": utc_now(), "ground_truth_read": False, "sideview_read": False,
                                                "kb_v1_hash": {"before": h0, "after": h1}, "fineg_kb": ident["fineg_kb"], "checks": checks})
    bad = {k: v for k, v in checks.items() if not v}
    print(bad or "all audit checks pass")
    return 0 if not bad else 1


# ---------------------------------------------------------------------------------------------------- knowledge
def knowledge(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    kc = c.cfg["knowledge"]
    cards, facts, obs = c.knowledge_inputs()
    idx = K.build_index(cards, c.types, facts, obs, kc)
    u = K.usable_values(idx)
    regions = K.attr_regions(idx)
    d = c.out / "knowledge"
    d.mkdir(exist_ok=True)
    write_jsonl(d / "attribute_index.jsonl", idx)
    pairs = {}
    for i, x in enumerate(c.types):
        for y in c.types[i + 1:]:
            diff = K.pair_differences(u, x, y, kc["dimensions"], regions)
            if diff:
                pairs[f"{x}|{y}"] = diff
    # KB discriminative cards (type_vs_type) as an audit cross-check only
    agree = {"cards": 0, "both_types_in_94": 0, "same_different_attributes": 0, "kb_only": Counter(), "ours_only": Counter()}
    for r in read_jsonl(c.kb / kc["discriminative_cards"]):
        if r.get("level") != "type_vs_type":
            continue
        agree["cards"] += 1
        ts = r["candidate_type_ids"]
        if len(ts) != 2 or not all(t in c.types for t in ts):
            continue
        agree["both_types_in_94"] += 1
        kb_diff = {x["attribute"] for x in r.get("discriminative_attributes") or [] if x.get("comparison") == "different"}
        key = "|".join(sorted(ts, key=c.types.index))
        ours = {at["attribute"] for dd in (pairs.get(key) or {}).values() for at in dd["attributes"]}
        if kb_diff == ours:
            agree["same_different_attributes"] += 1
        agree["kb_only"].update(kb_diff - ours)
        agree["ours_only"].update(ours - kb_diff)
    h1 = c.kb_hash()
    write_json(d / "pairs.json", pairs)
    man = {"stage": "p10b3_knowledge", "created_at": utc_now(), "ground_truth_read": False, "images_read": False, "version": VERSION,
           "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "config": kc, "attribute_regions": regions,
           "observability_sha256": sha256_file(c.kb / kc["observability"]),
           "kb_cross_check": {**agree, "kb_only": dict(agree["kb_only"]), "ours_only": dict(agree["ours_only"])},
           "files": {f: sha256_file(d / f) for f in ("attribute_index.jsonl", "pairs.json")}}
    write_json(d / "manifest.json", man)
    print(len(idx), "attribute entries;", sum(e["usable"] for e in idx), "usable;", len(pairs), "type pairs with a difference")
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- parts
def r03_mask(im, gcfg) -> tuple[dict, np.ndarray | None, float, float]:
    r = GF.localize("q", im, gcfg)
    m = r.pop("mask")
    rgb, sx, sy = GF.work_image(im, gcfg["work_max_side"])
    return r, (m if r["status"] == "ok" else None), sx, sy


def propose(im, mask, sx, sy, pc: dict) -> dict:
    ax = PT.pca_axis(mask, sx, sy, int(pc["min_mask_pixels"]), float(pc["max_minor_major_eigen_ratio"]))
    gx = PT.grid_axis(mask, sx, sy, int(pc["min_mask_pixels"]))
    iv = {k: v for k, v in pc["intervals"].items()}
    out = {"axial": ax, "grid": gx, "fill": PT.border_median(im), "size": list(im.size)}
    out["axial_regions"] = PT.region_squares(ax, iv, float(pc["axial_margin"])) if ax["status"] == "OK" else {}
    out["grid_regions"] = PT.region_squares(gx, iv, float(pc["axial_margin"])) if gx["status"] == "OK" else {}
    return out


def crops_of(im, prop: dict, kind: str, regions=PT.REGIONS) -> dict:
    ax = prop["axial" if kind == "axial" else "grid"]
    reg = prop[f"{kind}_regions"]
    return {r: PT.affine_crop(im, reg[r]["center"], ax["u"], reg[r]["side"], prop["fill"]) for r in regions if r in reg}


def parts(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    pc = c.cfg["parts"]
    gcfg = load_yaml(resolve_path(c.cfg["localization_config"]))["localization"]["R03"]
    e, pe = c.encoder()
    tl = {k: e.encode_texts([v["working_end"], v["handle"]]) for k, v in pc["roles"].items()}
    templates = {k: (v[0], v[1]) for k, v in tl.items()}
    feats, keys = [], []

    def enc(items: list[tuple[str, object]]):
        if not items:
            return
        f = pe.encode([im for _, im in items])["pooled"]
        for (k, _), x in zip(items, f):
            keys.append(k)
            feats.append(x.astype(np.float32))

    def roles_for(prefix: str, n0: int) -> dict:
        ka, kb = f"{prefix}|axial|END_A|0", f"{prefix}|axial|END_B|0"
        pos = {k: i for i, k in enumerate(keys[n0:], start=n0)}
        if ka not in pos or kb not in pos:
            return {"status": "NO_AXIS", "working_end": None}
        return PT.roles(feats[pos[ka]], feats[pos[kb]], templates)

    b1 = {r["image_id"]: r for r in read_json(c.p10b1 / "loc" / "R03_queries.json")["results"] if r["image_id"].startswith("topCam:")}
    Q, R = [], []
    t0 = time.perf_counter()
    for j, meta in enumerate(c.timgs):
        im = IN.load_query_image(c.data_root, meta)
        res, mask, sx, sy = r03_mask(im, gcfg)
        prop = propose(im, mask, sx, sy, pc)
        if mask is None:
            prop["axial"] = {"status": "LOCALIZATION_FAILED", "reason": res["status"]}
            prop["grid"] = {"status": "LOCALIZATION_FAILED", "reason": res["status"]}
            prop["axial_regions"], prop["grid_regions"] = {}, {}
        n0 = len(keys)
        items = [(f"q{j}|axial|{r}|0", x) for r, x in crops_of(im, prop, "axial").items()] + \
                [(f"q{j}|grid|{r}|0", x) for r, x in crops_of(im, prop, "grid").items()]
        enc(items)
        role = roles_for(f"q{j}", n0) if prop["axial"]["status"] == "OK" else {"status": "NO_AXIS", "working_end": None}
        # 180-degree consistency: the same pipeline on the rotated image; same physical working end?
        rot = im.rotate(180)
        rres, rmask, rsx, rsy = r03_mask(rot, gcfg)
        rprop = propose(rot, rmask, rsx, rsy, pc) if rmask is not None else None
        rc = None
        if role["status"] == "OK" and rprop and rprop["axial"]["status"] == "OK":
            n1 = len(keys)
            enc([(f"qr{j}|axial|{r}|0", x) for r, x in crops_of(rot, rprop, "axial", ("END_A", "END_B")).items()])
            rrole = roles_for(f"qr{j}", n1)
            if rrole["status"] == "OK":
                we = np.array(prop["axial_regions"][role["working_end"]]["center"])
                ha = np.array(prop["axial_regions"][OPP[role["working_end"]]]["center"])
                back = np.array(PT.rotated_point(rprop["axial_regions"][rrole["working_end"]]["center"], rot.size))
                rc = bool(np.linalg.norm(back - we) < np.linalg.norm(back - ha))
            else:
                rc = "rotated_ambiguous"
        old = b1.get(meta["image_id"] if "image_id" in meta else f"topCam:{meta['sha256'][:16]}")
        Q.append({"index": j, "sha256": meta["sha256"], "r03_status": res["status"], "r03_bbox": res["bbox_xyxy"],
                  "r03_equals_10B1": (old is None) or (old["status"] == res["status"] and old["bbox_xyxy"] == res["bbox_xyxy"]),
                  **{k: v for k, v in prop.items()}, "role": role, "rotation_consistent": rc})
    t_q = time.perf_counter() - t0
    fkb = c.assets["fkb"]
    t0 = time.perf_counter()
    for i, r in enumerate(c.reps):
        im = IN.load_reference(fkb, r).convert("RGB")
        m = FP.reference_mask(im, r.get("modality"))
        prop = propose(im, m if m.any() else None, 1.0, 1.0, pc)
        n0 = len(keys)
        items = []
        for kind in ("axial", "grid"):
            for rg, x in crops_of(im, prop, kind).items():
                items += [(f"r{i}|{kind}|{rg}|0", x), (f"r{i}|{kind}|{rg}|180", x.rotate(180))]
        enc(items)
        role = roles_for(f"r{i}", n0) if prop["axial"]["status"] == "OK" else {"status": "NO_AXIS", "working_end": None}
        rot = im.rotate(180, expand=True)
        rm = FP.reference_mask(rot, r.get("modality"))
        rprop = propose(rot, rm if rm.any() else None, 1.0, 1.0, pc)
        rc = None
        if role["status"] == "OK" and rprop["axial"]["status"] == "OK":
            n1 = len(keys)
            enc([(f"rr{i}|axial|{rg}|0", x) for rg, x in crops_of(rot, rprop, "axial", ("END_A", "END_B")).items()])
            rrole = roles_for(f"rr{i}", n1)
            if rrole["status"] == "OK":
                we = np.array(prop["axial_regions"][role["working_end"]]["center"])
                ha = np.array(prop["axial_regions"][OPP[role["working_end"]]]["center"])
                back = np.array(PT.rotated_point(rprop["axial_regions"][rrole["working_end"]]["center"], rot.size))
                rc = bool(np.linalg.norm(back - we) < np.linalg.norm(back - ha))
            else:
                rc = "rotated_ambiguous"
        R.append({"index": i, "image_id": r["image_id"], "type_id": r["type_id"], "modality": r.get("modality"), "rank_in_type": r.get("rank_in_type"),
                  "mask_share": round(float(m.mean()), 6), **prop, "role": role, "rotation_consistent": rc})
    t_r = time.perf_counter() - t0
    d = c.out / "parts"
    d.mkdir(exist_ok=True)
    np.savez(d / "features.npz", keys=np.array(keys), feats=np.stack(feats))
    write_json(d / "query_parts.json", Q)
    write_json(d / "reference_parts.json", R)
    h1 = c.kb_hash()
    write_json(d / "manifest.json", {"stage": "p10b3_parts", "created_at": utc_now(), "ground_truth_read": False, "sideview_read": False, "version": VERSION,
                                     "encoder": pe.identity(), "device": device(), "config": pc, "localization_R03": gcfg, "reference_mask": FP.FGP_VERSION,
                                     "n_crops_encoded": len(keys), "timing_s": {"queries": round(t_q, 1), "references": round(t_r, 1)},
                                     "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1},
                                     "files": {f: sha256_file(d / f) for f in ("features.npz", "query_parts.json", "reference_parts.json")}})
    print("crops", len(keys), "queries", Counter(q["axial"]["status"] for q in Q), Counter(q["role"]["status"] for q in Q),
          "refs", Counter(x["axial"]["status"] for x in R), Counter(x["role"]["status"] for x in R), "r03 regression", all(q["r03_equals_10B1"] for q in Q))
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- evidence
class Feats:
    def __init__(self, d: Path):
        z = np.load(d / "features.npz")
        self.pos = {k: i for i, k in enumerate(z["keys"].tolist())}
        self.F = z["feats"]

    def get(self, k):
        i = self.pos.get(k)
        return None if i is None else self.F[i]

    def stack(self, ks):
        v = [self.F[self.pos[k]] for k in ks if k in self.pos]
        return np.stack(v) if v else None


def evidence(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    d = c.out / "parts"
    pman = read_json(d / "manifest.json")
    for f, h in pman["files"].items():
        if sha256_file(d / f) != h:
            raise SystemExit(f"parts/{f} changed")
    FT = Feats(d)
    Q, R = read_json(d / "query_parts.json"), read_json(d / "reference_parts.json")
    kd = c.out / "knowledge"
    kidx = read_jsonl(kd / "attribute_index.jsonl")
    u, regions = K.usable_values(kidx), K.attr_regions(kidx)
    dims = c.cfg["knowledge"]["dimensions"]
    rk = c.frozen_rankings()
    base = rk[c.cfg["candidates"]["ranking"]]
    k = int(c.cfg["candidates"]["top_k"])
    G = np.load(c.p10b2 / "ranking" / "type_scores.npz")
    col = {t: j for j, t in enumerate(G["types"].tolist())}
    rid = {s: i for i, s in enumerate(G["ids"].tolist())}
    M00 = G["G-H00"]                                          # R03 ROI Global (frozen), records x types
    by_type = defaultdict(list)
    for x in R:
        by_type[x["type_id"]].append(x)

    # reference part keys per type and semantic / geometric part (both orientations)
    def ref_keys(t: str, part: str, kind: str, matched: bool = False) -> list[str]:
        ks = []
        refs = sorted(by_type[t], key=lambda x: (x["rank_in_type"], x["index"]))
        for x in refs:
            if kind == "semantic":
                g = PT.semantic_map(x["role"]).get(part) if x["axial"]["status"] == "OK" else None
                if g is None:
                    continue
                cand = [f"r{x['index']}|axial|{g}|0", f"r{x['index']}|axial|{g}|180"]
            else:
                ax = x["axial" if kind == "axial" else "grid"]
                if ax["status"] != "OK":
                    continue
                cand = [f"r{x['index']}|{kind}|{part}|0", f"r{x['index']}|{kind}|{OPP[part]}|180"]
            cand = [kk for kk in cand if kk in FT.pos]
            if cand:
                ks += cand
                if matched:
                    break
        return ks

    RK = {}
    for t in c.types:
        for p in M.SEMANTIC:
            RK[(t, p, "s")], RK[(t, p, "s1")] = ref_keys(t, p, "semantic"), ref_keys(t, p, "semantic", True)
        for g in M.GEOMETRIC:
            RK[(t, g, "axial")], RK[(t, g, "grid")] = ref_keys(t, g, "axial"), ref_keys(t, g, "grid")
    rows = []
    t0 = time.perf_counter()
    for i, s in enumerate(c.ids):
        j = int(c.rec2t[i])
        q = Q[j]
        head = base[s][:k]
        qsem = PT.semantic_map(q["role"]) if q["axial"]["status"] == "OK" else {}
        qv = {p: FT.get(f"q{j}|axial|{g}|0") for p, g in qsem.items()}
        qa = {g: FT.get(f"q{j}|axial|{g}|0") for g in M.GEOMETRIC}
        qg = {g: FT.get(f"q{j}|grid|{g}|0") for g in M.GEOMETRIC}
        S = {t: {"sem": {p: M.max_cos(qv.get(p), FT.stack(RK[(t, p, "s")])) for p in M.SEMANTIC},
                 "sem1": {p: M.max_cos(qv.get(p), FT.stack(RK[(t, p, "s1")])) for p in M.SEMANTIC},
                 "axial": [M.max_cos(qa[g], FT.stack(RK[(t, g, "axial")])) for g in M.GEOMETRIC],
                 "grid": [M.max_cos(qg[g], FT.stack(RK[(t, g, "grid")])) for g in M.GEOMETRIC],
                 "M00": float(M00[rid[s], col[t]])} for t in head}
        for x in range(len(head)):
            for y in range(x + 1, len(head)):
                ta, tb = head[x], head[y]
                pd = {p: M.delta(S[ta]["sem"][p], S[tb]["sem"][p]) for p in M.SEMANTIC}
                avail = {p for p, v in pd.items() if v is not None}
                diff = K.pair_differences(u, ta, tb, dims, regions)
                st, reg = K.select(diff, avail)
                rows.append({"sample_id": s, "image": j, "a": ta, "b": tb, "rank_a": x + 1, "rank_b": y + 1, "M00": S[ta]["M00"] - S[tb]["M00"],
                             "geo": {"M01": [M.delta(p_, q_) for p_, q_ in zip(S[ta]["grid"], S[tb]["grid"])],
                                     "M02": [M.delta(p_, q_) for p_, q_ in zip(S[ta]["axial"], S[tb]["axial"])]},
                             "parts": pd, "parts_matched_ref": {p: M.delta(S[ta]["sem1"][p], S[tb]["sem1"][p]) for p in M.SEMANTIC},
                             "knowledge": {"status": st, "region": reg, "counts": K.region_counts(diff),
                                           "dimensions": {dd: v["attributes"] for dd, v in diff.items()}}})
    # shuffled-knowledge control: pairs with >= 2 available parts whose knowledge selection is not WORKING_END
    elig = [r for r in rows if r["knowledge"]["status"] == "SELECTED" and r["knowledge"]["region"] != "WORKING_END"
            and sum(v is not None for v in r["parts"].values()) >= 2]
    for n, r in enumerate(elig):
        r["shuffle"] = M.shuffle_distribution([p for p, v in r["parts"].items() if v is not None],
                                              [o["knowledge"]["region"] for m_, o in enumerate(elig) if m_ != n])
    t_e = time.perf_counter() - t0
    out = c.out / "evidence"
    out.mkdir(exist_ok=True)
    write_jsonl(out / "pairs.jsonl", rows)
    h1 = c.kb_hash()
    checks = {"antisymmetric_by_construction": True, "same_query_region_for_both_candidates": True,
              "missing_is_none_not_negative": all((v is None) == (M.win(v) is None) for r in rows for v in r["parts"].values()),
              "pairs_per_record_45": all(n == 45 for n in Counter(r["sample_id"] for r in rows).values()),
              "rows_in_list_order": [r["sample_id"] for r in rows[::45]] == c.ids}
    write_json(out / "manifest.json", {"stage": "p10b3_evidence", "created_at": utc_now(), "git": {kk: v for kk, v in git_info().items() if kk != "dirty_files"},
                                       "ground_truth_read": False, "sideview_read": False, "version": VERSION, "candidates": c.cfg["candidates"],
                                       "pairs": len(rows), "shuffle_eligible_pairs": len(elig), "timing_s": round(t_e, 1), "checks": checks,
                                       "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1},
                                       "inputs": {"parts_manifest": sha256_file(d / "manifest.json"), "knowledge_manifest": sha256_file(kd / "manifest.json")},
                                       "pairs_sha256": sha256_file(out / "pairs.jsonl"), "key": stable_hash({"parts": pman["files"], "cfg": c.cfg})[:16]})
    print(len(rows), "pairs;", Counter(r["knowledge"]["status"] for r in rows), Counter(r["knowledge"]["region"] for r in rows),
          "shuffle-eligible", len(elig), {kk: v for kk, v in checks.items() if not v} or "checks pass")
    return 0 if h0 == h1 and all(checks.values()) else 1


# ---------------------------------------------------------------------------------------------------- tokens (S00 control)
def ustore(n: int, grid: int = 24) -> dict:
    m = grid * grid
    return {"v": np.ones((n, m)), "keep_hard": np.ones((n, m), dtype=bool), "keep_dilated": np.ones((n, m), dtype=bool), "w_soft": np.ones((n, m)),
            "bg": np.zeros((n, m)), "u": np.zeros((n, m)), "geo": np.zeros(n, dtype=bool), "core": np.zeros((n, m), dtype=bool)}


def tokens(a) -> int:
    """Same crops (regenerated from the frozen geometry), frozen encoder, S00 (uniform symmetric NN, 576 tokens) instead of the
    pooled cosine; semantic parts only (M03 / M04). Pooled outputs of this pass are checked against the stored ones."""
    import torch
    from surgir_bench.local_visual_matching import matching_v2 as MV
    c = Ctx(a)
    h0 = c.kb_hash()
    d = c.out / "parts"
    Q, R = read_json(d / "query_parts.json"), read_json(d / "reference_parts.json")
    FT = Feats(d)
    e, pe = c.encoder()
    fkb = c.assets["fkb"]
    jobs = []                                                   # (key, image loader, region geometry, axis, fill, orientation)
    for q in Q:
        if q["axial"]["status"] == "OK" and q["role"]["status"] == "OK":
            for g in PT.REGIONS:
                jobs.append((f"q{q['index']}|axial|{g}|0", ("q", q["index"]), q, g, 0))
    for x in R:
        if x["axial"]["status"] == "OK" and x["role"]["status"] == "OK":
            for g in PT.REGIONS:
                for o in (0, 180):
                    jobs.append((f"r{x['index']}|axial|{g}|{o}", ("r", x["index"]), x, g, o))
    tok = np.lib.format.open_memmap(c.out / "parts" / "tokens_semantic.npy", mode="w+", dtype=np.float16, shape=(len(jobs), 576, 768))
    keys, maxdiff, cache = [], 0.0, {}
    t0 = time.perf_counter()
    for b0 in range(0, len(jobs), 16):
        batch = jobs[b0:b0 + 16]
        ims = []
        for key, (kind, i), p_, g, o in batch:
            if (kind, i) not in cache:
                cache.clear()
                cache[(kind, i)] = IN.load_query_image(c.data_root, c.timgs[i]) if kind == "q" else IN.load_reference(fkb, c.reps[i]).convert("RGB")
            im = cache[(kind, i)]
            cr = PT.affine_crop(im, p_["axial_regions"][g]["center"], p_["axial"]["u"], p_["axial_regions"][g]["side"], p_["fill"])
            ims.append(cr.rotate(180) if o == 180 else cr)
        out = pe.encode(ims)
        tok[b0:b0 + len(batch)] = out["tokens"].astype(np.float16)
        for (key, *_), pv in zip(batch, out["pooled"]):
            maxdiff = max(maxdiff, float(np.abs(pv - FT.get(key)).max()))
            keys.append(key)
    tok.flush()
    t_enc = time.perf_counter() - t0
    pos = {k: i for i, k in enumerate(keys)}
    qrows = [i for i, k in enumerate(keys) if k.startswith("q")]
    rrows = [i for i, k in enumerate(keys) if k.startswith("r")]
    t0 = time.perf_counter()
    S = MV.match_variants(torch, device(), np.asarray(tok[qrows], dtype=np.float32), np.asarray(tok[rrows], dtype=np.float32),
                          ustore(len(qrows)), ustore(len(rrows)), ["S00"], 0.0, 0.0, True, 8, 16, diag=False)["S00"]
    t_m = time.perf_counter() - t0
    qpos = {keys[i]: n for n, i in enumerate(qrows)}
    rpos = {keys[i]: n for n, i in enumerate(rrows)}
    by_type = defaultdict(list)
    for x in R:
        by_type[x["type_id"]].append(x)
    rows = read_jsonl(c.out / "evidence" / "pairs.jsonl")
    base = c.frozen_rankings()[c.cfg["candidates"]["ranking"]]
    k = int(c.cfg["candidates"]["top_k"])
    score = {}
    for i, s in enumerate(c.ids):
        j = int(c.rec2t[i])
        q = Q[j]
        sem = PT.semantic_map(q["role"]) if q["axial"]["status"] == "OK" else {}
        for t in base[s][:k]:
            for p_ in M.SEMANTIC:
                g = sem.get(p_)
                qk = f"q{j}|axial|{g}|0" if g else None
                cols = [rpos[f"r{x['index']}|axial|{PT.semantic_map(x['role']).get(p_)}|{o}"] for x in by_type[t]
                        if x["axial"]["status"] == "OK" and x["role"]["status"] == "OK" and PT.semantic_map(x["role"]).get(p_) for o in (0, 180)]
                score[(s, t, p_)] = float(S[qpos[qk], cols].max()) if qk in qpos and cols else None
    out = []
    for r in rows:
        out.append({"sample_id": r["sample_id"], "a": r["a"], "b": r["b"],
                    "parts": {p_: M.delta(score[(r["sample_id"], r["a"], p_)], score[(r["sample_id"], r["b"], p_)]) for p_ in M.SEMANTIC},
                    "knowledge": r["knowledge"]})
    write_jsonl(c.out / "evidence" / "pairs_tokens.jsonl", out)
    h1 = c.kb_hash()
    write_json(c.out / "evidence" / "tokens_manifest.json", {"stage": "p10b3_tokens", "created_at": utc_now(), "ground_truth_read": False,
               "score": "S00", "match_version": MV.MATCH_VERSION, "crops": len(keys), "pooled_max_abs_diff_vs_stored": maxdiff,
               "timing_s": {"encode": round(t_enc, 1), "match": round(t_m, 1)}, "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1},
               "pairs_sha256": sha256_file(c.out / "evidence" / "pairs_tokens.jsonl")})
    print("token control:", len(keys), "crops; pooled max diff", maxdiff, "; S00", S.shape, round(t_m, 1), "s")
    return 0 if h0 == h1 and maxdiff < 1e-3 else 1


# ---------------------------------------------------------------------------------------------------- timing
def timing(a) -> int:
    """Online path per TopCam image (first 10 images, medians): R03 mask, PCA + crops, encoding of the 3 axial query crops,
    roles, semantic part scores against the references of the F-T02 Top-10 types (reference parts are an offline index)."""
    c = Ctx(a)
    import torch
    pc = c.cfg["parts"]
    gcfg = load_yaml(resolve_path(c.cfg["localization_config"]))["localization"]["R03"]
    e, pe = c.encoder()
    tl = {kk: e.encode_texts([v["working_end"], v["handle"]]) for kk, v in pc["roles"].items()}
    templates = {kk: (v[0], v[1]) for kk, v in tl.items()}
    FT = Feats(c.out / "parts")
    R = read_json(c.out / "parts" / "reference_parts.json")
    base = c.frozen_rankings()[c.cfg["candidates"]["ranking"]]
    TT = defaultdict(list)
    dev = device()
    for j in range(10):                                       # first 10 TopCam images (medians); images without an axis cost 0 here
        im = IN.load_query_image(c.data_root, c.timgs[j])
        t0 = time.perf_counter()
        res, mask, sx, sy = r03_mask(im, gcfg)
        TT["r03_mask"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        prop = propose(im, mask, sx, sy, pc)
        cr = crops_of(im, prop, "axial")
        TT["pca_crops"].append(time.perf_counter() - t0)
        if not cr:                                            # no valid axis: the method keeps F-T02 (no part evidence)
            TT["encode_parts"].append(0.0)
            TT["roles_and_matching"].append(0.0)
            continue
        t0 = time.perf_counter()
        f = pe.encode(list(cr.values()))["pooled"]
        if dev == "mps":
            torch.mps.synchronize()
        TT["encode_parts"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        role = PT.roles(f[0], f[2], templates)
        sem = PT.semantic_map(role)
        head = base[c.ids[int(np.flatnonzero(c.rec2t == j)[0])]][:10]
        for t in head:
            for p, g in sem.items():
                ks = [f"r{x['index']}|axial|{PT.semantic_map(x['role']).get(p)}|{o}" for x in R if x["type_id"] == t for o in (0, 180)]
                M.max_cos(f[list(cr).index(g)], FT.stack(ks))
        TT["roles_and_matching"].append(time.perf_counter() - t0)
    med = {kk: round(float(np.median(v)), 4) for kk, v in TT.items()}
    med["total_online_s"] = round(sum(med.values()), 4)
    res = {"device": dev, "images": 10, "created_at": utc_now(), "median_s": med, "offline": read_json(c.out / "parts" / "manifest.json")["timing_s"]}
    write_json(c.out / "timing.json", res)
    print(res)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["audit", "knowledge", "parts", "evidence", "tokens", "timing"])
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"audit": audit, "knowledge": knowledge, "parts": parts, "evidence": evidence, "tokens": tokens, "timing": timing}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
