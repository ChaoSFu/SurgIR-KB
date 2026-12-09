"""Phase 7A frozen inputs (inference side; never opens the ground truth).

Everything is read from the stage-3 SigLIP2 feature cache and the frozen KB files, exactly as retrieval stage 3 used them:
  * dev query features of both views (cache key: encoder settings, sample ids, questions hash, view);
  * the 373 FineG KB v1 representatives x 0 / 90 / 180 / 270 degrees (lossless rotations);
  * one SigLIP2 embedding per R13 type text (type_text_v1 templates over the KB type cards and verified aliases).
Reference-level similarities are recomputed from these embeddings (never inferred from class rankings):
  S_top[q, r]  = max over the four rotations of the reference of cos(top view, reference)   (R12b top channel)
  S_side[q, r] = cos(side view, reference at 0 degrees)                                    (R12b side channel)
`reproduce` rebuilds R12b, R13 and R14 from them and checks every ranking against the frozen files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, sha256_text
from ..retrieval import stage2, type_text
from ..retrieval.frozen_r14 import SIGLIP2_TEXT_PREPROCESS, FeatureCache, siglip2_config
from ..retrieval.visual import load_fineg_kb
from . import scoring

CONFIG = "configs/phase7a_caki.yaml"


def load_config(path: str | Path = CONFIG) -> dict:
    cfg = load_yaml(resolve_path(path))
    if cfg.get("version") != "phase7a_caki_v1":
        raise SystemExit(f"{path} is not the phase7a_caki_v1 configuration")
    cfg["_sha256"] = sha256_file(resolve_path(path))
    return cfg


def refuse_test(path: Path, sl) -> None:
    name = str(sl.get("name", "")) if isinstance(sl, dict) else ""
    if name.startswith("test") or Path(path).name.startswith("test") or not name.startswith("dev"):
        raise SystemExit(f"{rel_to_bench(Path(path))}: phase 7A runs on the dev split only")


def check_sha(path: Path, want: str, what: str) -> str:
    got = sha256_file(path)
    if got != want:
        raise SystemExit(f"{what} ({rel_to_bench(path)}) sha256 {got[:12]} differs from the frozen {want[:12]}")
    return got


@dataclass
class Assets:
    ids: list[str]
    types: list[str]
    refs: list[dict]                    # FineG representatives (KB metadata only)
    ref_type_idx: np.ndarray            # [n_refs] index into types
    angles: list[int]
    Q: dict[str, np.ndarray]            # view -> [n_q, d]
    R: np.ndarray                       # [n_refs, n_angles, d]
    S_top: np.ndarray                   # [n_q, n_refs] float32
    S_side: np.ndarray                  # [n_q, n_refs] float32
    texts: list[dict]                   # one row per R13 text: {"type", "kind", "attribute"?}; no text bodies kept
    text_type_idx: np.ndarray           # [n_texts]
    E: np.ndarray                       # [n_texts, d] text embeddings (as encoded)
    cards: dict[str, dict]              # type id -> KB type card (family fields only are used)
    identity: dict = field(default_factory=dict)


def load_assets(cfg: dict, kb_root: Path, sample_list: str | None = None) -> Assets:
    sl_path = resolve_path(sample_list or cfg["data"]["split"])
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    if sample_list is None:
        check_sha(sl_path, cfg["data"]["split_sha256"], "dev split")
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    fr = cfg["frozen"]
    check_sha(resolve_path(fr["stage3_config"]), fr["stage3_config_sha256"], "stage-3 configuration")
    fkb = load_fineg_kb(resolve_path(fr["fineg_kb"]))
    if fkb.manifest["content_hash"] != fr["fineg_kb_content_hash"]:
        raise SystemExit("FineG KB v1 content hash differs from the frozen one")
    refs = fkb.reps
    types = sorted({r["type_id"] for r in refs})
    tix = {t: j for j, t in enumerate(types)}
    sig, angles, enc_key = siglip2_config(fr["stage3_config"])
    cache = FeatureCache(None, [resolve_path(fr["feature_cache"])])          # the dev stage-3 cache only
    R, rinfo = cache.get("siglip2_refs", {**enc_key, "refs": sha256_text("\n".join(r["image_id"] for r in refs)), "angles": angles,
                                           "v": stage2.ROT_VERSION})
    R = R.reshape(len(refs), len(angles), -1)
    bm = read_json(resolve_path(cfg["data"]["benchmark_manifest"]))
    qsha = bm["files"]["questions.jsonl"]["sha256"]
    Q, qinfo = {}, {}
    for view in ("topCam", "sideView"):
        Q[view], qinfo[view] = cache.get(f"siglip2_q_{view}", {**enc_key, "ids": ids, "q": qsha, "view": view})
    cards_l = read_jsonl(Path(kb_root) / fr["type_cards"])
    names = read_jsonl(Path(kb_root) / fr["name_dictionary"])
    tt, cov = type_text.build(cards_l, names, types)
    flat = [(t, x) for t in types for x in tt.get(t, [])]
    E, tinfo = cache.get("siglip2_texts", {**enc_key, "texts": sha256_text("\n".join(f"{t}\t{x['text']}" for t, x in flat)),
                                           "v": type_text.TEXT_VERSION, "text_preprocess": SIGLIP2_TEXT_PREPROCESS})
    S_rot = (Q["topCam"] @ R.reshape(len(refs) * len(angles), -1).T).reshape(len(ids), len(refs), len(angles))   # as stage 3
    S_top, _ = stage2.rotation_max(S_rot)
    S_side = Q["sideView"] @ R[:, angles.index(0)].T
    norm = lambda t: t.replace("type.", "type:", 1)  # noqa: E731
    cards = {norm(c["instrument_type_id"]): c for c in cards_l}
    ident = {"config_sha256": cfg.get("_sha256"),
             "sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name") if isinstance(sl, dict) else None, "n": len(ids),
                             "sha256": sha256_file(sl_path)},
             "questions_sha256": qsha, "fineg_kb": {"content_hash": fkb.manifest["content_hash"], "n_refs": len(refs), "n_types": len(types),
                                                   "representatives_sha256": sha256_file(fkb.root / "representatives.jsonl")},
             "siglip2": sig, "angles": angles, "rotation_version": stage2.ROT_VERSION, "type_text_version": type_text.TEXT_VERSION,
             "type_text_coverage": {k: v for k, v in cov.items() if k != "types_name_and_family_only"},
             "type_cards_sha256": sha256_file(Path(kb_root) / fr["type_cards"]),
             "name_dictionary_sha256": sha256_file(Path(kb_root) / fr["name_dictionary"]),
             "features": {"references": {k: rinfo.get(k) for k in ("cache_hit", "key", "shape")},
                          "texts": {k: tinfo.get(k) for k in ("cache_hit", "key", "shape")},
                          **{f"query_{v}": {k: qinfo[v].get(k) for k in ("cache_hit", "key", "shape")} for v in qinfo}}}
    return Assets(ids=ids, types=types, refs=refs, ref_type_idx=np.array([tix[r["type_id"]] for r in refs]), angles=list(angles),
                  Q=Q, R=R, S_top=S_top.astype(np.float32), S_side=S_side.astype(np.float32),
                  texts=[{"type": t, "kind": x["kind"], **({"attribute": x["attribute"]} if "attribute" in x else {})} for t, x in flat],
                  text_type_idx=np.array([tix[t] for t, _ in flat]), E=E, cards=cards, identity=ident)


def reproduce(a: Assets, cfg: dict) -> dict:
    """R12b / R13 / R14 rebuilt from the embeddings and compared with the frozen rankings (sha-checked first)."""
    s_i2i = scoring.i2i_type_scores(a.S_top, a.S_side, a.ref_type_idx, len(a.types))
    s_i2t = scoring.i2t_type_scores(a.Q["topCam"], a.Q["sideView"], a.E, a.text_type_idx, len(a.types))
    ord_i2i = [scoring.order(s_i2i[i], a.types) for i in range(len(a.ids))]
    ord_i2t = [scoring.order(s_i2t[i], a.types) for i in range(len(a.ids))]
    k = int(cfg["frozen"]["rrf_k"])
    s_r14 = np.stack([scoring.rrf_scores(o1, o2, a.types, k) for o1, o2 in zip(ord_i2i, ord_i2t)])
    ord_r14 = [scoring.order(s_r14[i], a.types) for i in range(len(a.ids))]
    out, mine = {}, {"R12b": (ord_i2i, s_i2i), "R13": (ord_i2t, s_i2t), "R14": (ord_r14, s_r14), "B0": (ord_r14, None)}
    for name, spec in cfg["frozen"]["rankings"].items():
        p = resolve_path(spec["path"])
        check_sha(p, spec["sha256"], f"frozen {name} ranking")
        fr = {r["sample_id"]: r for r in read_jsonl(p)}
        orders, scores = mine[name]
        same = sum(fr[s]["ranking"] == orders[i] for i, s in enumerate(a.ids))
        dmax = None
        if scores is not None and all("scores" in fr[s] for s in a.ids):
            pos = {t: j for j, t in enumerate(a.types)}
            dmax = max(abs(float(scores[i, pos[t]]) - v) for i, s in enumerate(a.ids) for t, v in zip(fr[s]["ranking"], fr[s]["scores"]))
        out[name] = {"identical_rankings": same, "n": len(a.ids), "max_abs_score_diff": None if dmax is None else round(dmax, 9),
                     "frozen_sha256": spec["sha256"]}
    if any(v["identical_rankings"] != v["n"] for v in out.values()):
        raise SystemExit(f"the frozen rankings are not reproduced: {out}")
    return {"checks": out, "scores": {"i2i": s_i2i, "i2t": s_i2t, "r14": s_r14},
            "orders": {"i2i": ord_i2i, "i2t": ord_i2t, "r14": ord_r14}}
