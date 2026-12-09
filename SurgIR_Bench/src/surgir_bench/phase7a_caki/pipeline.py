"""Phase 7A inference pipeline (never opens the ground truth; refuses test splits).

Stages (scripts/phase7a_caki.py):
  encode-rotations  frozen SigLIP2, local weights only: both query views at 90 / 180 / 270 degrees (Query Stability baseline)
  evidence          reproduction check, reference metadata + duplicate groups, KB coverage audit, all candidate-pair
                    evidence (every intervention family), per-query reliability signals, pair-intervention availability
  fusion            the experiment matrix on the frozen R14 top-K (only after a GO gate or an explicit, recorded override)
  robustness        the outer KB conditions O0-O5 (same gate)
All outputs go to retrieval/phase7a_caki_dev_v2/ (new directory; nothing historical is touched).
"""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np

from ..common import git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json, write_jsonl
from . import assets as A
from . import evidence as ev
from . import interventions as iv
from . import reference_metadata as rm
from . import scoring, signals
from . import variants as V

OUT = "retrieval/phase7a_caki_dev_v2"
K_PAIRS = 20                                    # evidence is computed for every pair inside the R14 top 20


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 1)


def kb_hash(kb_root: Path) -> dict:
    sys.path.insert(0, str(Path(kb_root) / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    return kb_v1_hash(Path(kb_root) / "data")


def git() -> dict:
    return {k: v for k, v in git_info().items() if k != "dirty_files"}


# ------------------------------------------------------------------------------------------------------ references
def reference_groups(a: A.Assets, cfg: dict, out: Path) -> tuple[np.ndarray, list[dict], dict]:
    """dHash of every reference (cached under out/_cache, keyed by the representatives' hash) -> duplicate components."""
    from PIL import Image
    from ..retrieval.visual import load_fineg_kb
    nd = cfg["reference_metadata"]["near_duplicate"]
    key = a.identity["fineg_kb"]["representatives_sha256"][:16]
    cp = out / "_cache" / f"dhash_{key}.npz"
    if cp.exists():
        bits = np.load(cp)["bits"]
    else:
        fkb = load_fineg_kb(resolve_path(cfg["frozen"]["fineg_kb"]))
        ims = []
        for r in a.refs:
            with Image.open(fkb.root / r["file"]) as im:
                im.load()
                ims.append(im.convert("RGB"))
        bits = rm.dhash_bits(ims)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, bits=bits)
    D = rm.min_rotation_hamming(bits)
    comp, edges = rm.duplicate_groups(a.refs, D, int(nd["max_hamming"]))
    comp200, edges200 = rm.duplicate_groups(a.refs, D, 200)
    iu = np.triu_indices(len(a.refs), 1)
    sens = {"max_hamming_200": {"edges": len(edges200), "groups": int(comp200.max()) + 1,
                                "same_type_edges": sum(e["same_type"] for e in edges200)},
            "hamming_quantiles_nearest": {str(q): float(np.percentile(np.where(np.eye(len(a.refs), dtype=bool), 10 ** 9, D).min(1), q))
                                          for q in (0, 5, 25, 50)},
            "pairs_le": {str(t): int((D[iu] <= t).sum()) for t in (50, 100, 150, 200)}}
    return comp, edges, sens


def galleries(a: A.Assets, meta: list[dict], comp: np.ndarray) -> tuple[iv.Gallery, iv.TextGallery]:
    gal = iv.Gallery(a.S_top, a.S_side, a.ref_type_idx.copy(), np.array([m["manufacturer"] for m in meta]),
                     np.array([m["representation_type"] for m in meta]), comp.copy(), [r["image_id"] for r in a.refs])
    txt = iv.TextGallery(a.Q["topCam"], a.Q["sideView"], a.E, a.text_type_idx.copy(), np.array([x["kind"] for x in a.texts]))
    return gal.with_types(len(a.types)), txt


# ------------------------------------------------------------------------------------------------------ rankings
def rankings_from(s_i2i: np.ndarray, s_i2t: np.ndarray, types: list[str], k: int) -> dict:
    tix = {t: j for j, t in enumerate(types)}
    o1 = [scoring.order(s_i2i[i], types) for i in range(len(s_i2i))]
    o2 = [scoring.order(s_i2t[i], types) for i in range(len(s_i2t))]
    s14 = np.stack([scoring.rrf_scores(x, y, types, k) for x, y in zip(o1, o2)])
    o14 = [scoring.order(s14[i], types) for i in range(len(s14))]
    idx = lambda o: [tix[t] for t in o]  # noqa: E731
    return {"i2i": [idx(o) for o in o1], "i2t": [idx(o) for o in o2], "r14": [idx(o) for o in o14],
            "rank_i2i": np.stack([scoring.rank_vector(o, types) for o in o1]), "rank_i2t": np.stack([scoring.rank_vector(o, types) for o in o2]),
            "s_i2i": s_i2i, "s_i2t": s_i2t, "s_r14": s14}


def needed_pairs(base: dict, k_pairs: int = K_PAIRS) -> dict[int, set]:
    out = {}
    for qi in range(len(base["r14"])):
        need = set()
        top = base["r14"][qi][:k_pairs]
        need |= {(min(x, y), max(x, y)) for i, x in enumerate(top) for y in top[i + 1:]}
        for m in ("i2i", "i2t"):
            o = base[m][qi]
            need |= {(min(o[0], y), max(o[0], y)) for y in o[1:10]}
        a, b = base["i2i"][qi][0], base["i2t"][qi][0]
        if a != b:
            need.add((min(a, b), max(a, b)))
        out[qi] = need
    return out


def compute_evidence(engine: ev.Engine, need: dict[int, set], text: bool = True) -> dict:
    pairs = sorted(set().union(*need.values())) if need else []
    by_pair = {}
    for qi, s in need.items():
        for p in s:
            by_pair.setdefault(p, []).append(qi)
    rows, counts, strict, d0, margins = [], [], [], [], []
    for p in pairs:
        e = engine.pair(p[0], p[1], text=text)
        qs = sorted(by_pair[p])
        rows += [(qi, p[0], p[1]) for qi in qs]
        counts.append(e["counts"][qs])
        strict.append(e["strict"][qs])
        d0.append(e["d0"][qs])
        margins.append(e["margins"][qs])
    E = {"rows": np.array(rows, dtype=np.int32).reshape(-1, 3), "counts": np.concatenate(counts) if counts else np.zeros((0, 7, 7), np.int16),
         "strict": np.concatenate(strict) if strict else np.zeros((0, 7, 7), np.int16),
         "d0": np.concatenate(d0) if d0 else np.zeros((0, 2)), "margins": np.concatenate(margins) if margins else np.zeros((0, 4))}
    order = np.lexsort((E["rows"][:, 2], E["rows"][:, 1], E["rows"][:, 0]))
    E = {k: v[order] for k, v in E.items()}
    E["rnd_match"] = np.array(engine.rnd_match)
    return E


def row_index(E: dict) -> dict:
    return {(int(q), int(a), int(b)): i for i, (q, a, b) in enumerate(E["rows"])}


def save_evidence(E: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **E)
    return sha256_file(path)


def load_evidence(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------------ signals
def rotated_top1(a: A.Assets, cfg: dict, out: Path, gal_types: int) -> dict | None:
    """Top-1 types of the rotated queries from the cached rotated features (None if they were not encoded)."""
    from ..retrieval.frozen_r14 import FeatureCache, siglip2_config
    _, _, enc_key = siglip2_config(cfg["frozen"]["stage3_config"])
    cache = FeatureCache(None, [out / "_cache"])
    angles = list(cfg["signals"]["rotation_angles"])
    res = {"i2i": [[] for _ in a.ids], "i2t": [[] for _ in a.ids]}
    for ang in angles:
        Qr = {}
        for view in ("topCam", "sideView"):
            hit = cache.find(f"siglip2_q_{view}_rot{ang}", rotation_key(enc_key, a, view, ang))
            if hit is None:
                return None
            Qr[view] = hit[0]
        n_ang = len(a.angles)
        S_rot = (Qr["topCam"] @ a.R.reshape(len(a.refs) * n_ang, -1).T).reshape(len(a.ids), len(a.refs), n_ang)
        from ..retrieval import stage2
        S_top, _ = stage2.rotation_max(S_rot)
        S_side = Qr["sideView"] @ a.R[:, a.angles.index(0)].T
        s1 = scoring.i2i_type_scores(S_top, S_side, a.ref_type_idx, gal_types)
        s2 = scoring.i2t_type_scores(Qr["topCam"], Qr["sideView"], a.E, a.text_type_idx, gal_types)
        for i in range(len(a.ids)):
            res["i2i"][i].append(scoring.order(s1[i], a.types)[0])
            res["i2t"][i].append(scoring.order(s2[i], a.types)[0])
    return res


def rotation_key(enc_key: dict, a: A.Assets, view: str, angle: int) -> dict:
    from ..retrieval import stage2
    return {**enc_key, "ids": a.ids, "q": a.identity["questions_sha256"], "view": view, "query_rotation": angle, "v": stage2.ROT_VERSION}


def query_signals(a: A.Assets, base: dict, E: dict, row_of: dict, arrays: dict, rot: dict | None) -> list[dict]:
    """Per query and modality: top-1, top-10 and the eight reliability signals of its top-1 (section 8.1)."""
    out = []
    rel_struct = ev.reliability(E["counts"], V.STRUCT, 2.0, shrink=True)
    rel_rnd = ev.reliability(E["counts"], ["RND"], 2.0, shrink=True)
    rel_txt = ev.reliability(E["counts"], ["TXT"], 2.0, shrink=True)
    src = ev.source_agreement(E["counts"])
    for qi, sid in enumerate(a.ids):
        rec = {"sample_id": sid}
        for m, s in (("i2i", base["s_i2i"]), ("i2t", base["s_i2t"])):
            o = base[m][qi]
            rows = [row_of[(qi, min(o[0], y), max(o[0], y))] for y in o[1:10]]
            rs = rel_struct if m == "i2i" else rel_txt
            r_avail = [rs["R"][i] for i in rows if rs["available"][i]]
            rec[m] = {"top1": a.types[o[0]], "top10": [a.types[t] for t in o[:10]],
                      "max_sim": signals.max_sim(s[qi]), "margin": signals.margin(s[qi]), "confidence": signals.confidence(s[qi]),
                      "rotation": signals.rotation_consistency(a.types[o[0]], rot[m][qi]) if rot else None,
                      "source_agreement": float(np.mean([src[i] if np.isfinite(src[i]) else 0.5 for i in rows])) if m == "i2i" else None,
                      "random_removal": float(np.mean([rel_rnd["R_eff"][i] for i in rows])) if m == "i2i" else None,
                      "intervention_R": float(np.mean(r_avail)) if r_avail else None,
                      "intervention_R_available_pairs": len(r_avail),
                      "coverage_aware": float(np.mean([rs["R_eff"][i] for i in rows])),
                      "signal_source": "structured I2I interventions (MFR, RG, REP, BAL)" if m == "i2i" else "I2T text-field intervention (TXT)"}
        out.append(rec)
    return out


def pair_availability(E: dict, row_of: dict, base: dict, k: int = 10) -> dict:
    """Share of R14 top-k candidate pairs on which each family yields at least one valid intervention (no GT)."""
    rows = [row_of[(qi, min(x, y), max(x, y))] for qi, o in enumerate(base["r14"]) for i, x in enumerate(o[:k]) for y in o[i + 1:k]]
    c = E["counts"][rows]
    out = {"n_pairs": len(rows), "n_queries": len(base["r14"])}
    any_valid = np.zeros(len(rows), bool)
    for f in ("MFR", "RG", "REP", "BAL", "RND", "SRC", "TXT"):
        _, _, Vf, Ef = ev.family_stats(c[:, ev.FAM[f]])
        out[f] = {"valid_share": round(float((Vf > 0).mean()), 6), "eligible_share": round(float((Ef > 0).mean()), 6),
                  "missing_share": round(float((c[:, ev.FAM[f], ev.MIS] > 0).mean()), 6),
                  "noop_only_share": round(float(((c[:, ev.FAM[f], ev.NOP] > 0) & (Ef == 0)).mean()), 6),
                  "states": {s: int(c[:, ev.FAM[f], k2].sum()) for k2, s in enumerate(ev.STATES)}}
        if f in V.STRUCT:
            any_valid |= Vf > 0
    out["any_structured_valid_share"] = round(float(any_valid.mean()), 6)
    out["no_structured_valid_share"] = round(float((~any_valid).mean()), 6)
    return out


def contexts(a: A.Assets, base: dict, rot: dict | None, k: int) -> list[V.QueryContext]:
    out = []
    from .fusion import b_matrix
    for qi in range(len(a.ids)):
        out.append(V.QueryContext(qi=qi, r14=base["r14"][qi], b=b_matrix(base["rank_i2i"][qi], base["rank_i2t"][qi], k),
                                  z=np.stack([scoring.zscores(base["s_i2i"][qi]), scoring.zscores(base["s_i2t"][qi])]),
                                  conf=(signals.confidence(base["s_i2i"][qi]), signals.confidence(base["s_i2t"][qi])),
                                  rot=((signals.rotation_consistency(a.types[base["i2i"][qi][0]], rot["i2i"][qi]),
                                        signals.rotation_consistency(a.types[base["i2t"][qi][0]], rot["i2t"][qi])) if rot
                                       else (float("nan"), float("nan")))))
    return out


def write_rankings(path: Path, ids: list[str], types: list[str], orders: list[list[int]], extra: list[dict] | None = None) -> str:
    rows = []
    for i, sid in enumerate(ids):
        rows.append({"sample_id": sid, "ranking": [types[t] for t in orders[i]], **((extra or [{}] * len(ids))[i])})
    write_jsonl(path, rows)
    return sha256_file(path)


def read_rankings(path: Path) -> dict[str, list[str]]:
    return {r["sample_id"]: r["ranking"] for r in read_jsonl(path)}


def stamp(stage: str, t0: float, extra: dict) -> dict:
    return {"stage": stage, "created_at": utc_now(), "git": git(), "ground_truth_read": False, "vlm_calls": 0, "training": False,
            "elapsed_s": round(time.perf_counter() - t0, 2), "peak_rss_mb": peak_rss_mb(), **extra}


def relpath(p: Path) -> str:
    return rel_to_bench(p)


def frozen_hashes(cfg: dict) -> dict:
    return {name: sha256_file(resolve_path(spec["path"])) == spec["sha256"] for name, spec in cfg["frozen"]["rankings"].items()}


def gate_ok(gate_path: Path | None, override: str | None) -> dict:
    if override:
        return {"decision": "OVERRIDE", "override_reason": override, "gate_file": str(gate_path) if gate_path else None}
    if gate_path is None or not Path(gate_path).exists():
        raise SystemExit("the fusion / robustness stages need the go / no-go decision (--gate reports/phase7a_gate.json) "
                         "or an explicit owner override (--override-gate '<reason>')")
    g = read_json(gate_path)
    if g.get("decision") != "GO":
        raise SystemExit(f"gate decision is {g.get('decision')}: the protocol stops before fusion (use --override-gate only on the owner's decision)")
    return {"decision": "GO", "gate_file": relpath(Path(gate_path)), "gate_sha256": sha256_file(Path(gate_path))}
