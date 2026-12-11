"""Phase 10B.1 shared runner context (docs/phase10b1_protocol.md). dev_v2 only, never reads GT.

Reuses, never re-implements: frozen R12b / R13 / R14 (retrieval/views.py), the Phase 8 T02 texts and cached SigLIP2 embeddings
(scripts/run_phase10b0_test.t02_arm logic, exact cache key), F-T02 (retrieval_mg.rrf), S00 (matching_v2.match_variants),
R12b aggregation (aggregation.record_scores), nested Top-10 RRF (candidates.rrf_topk), P02 (phase10aplus_engine.image_info),
SigLIP2 forward pass (phase10aplus_engine.encode_pixels: pooled + tokens in one pass).
"""
from __future__ import annotations

import importlib.util
import os
import resource
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file, sha256_text, stable_hash  # noqa: E402
from surgir_bench.knowledge_utilization import VERSION as KU_VERSION  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import matching_v2 as MV  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10b1_localization.yaml"
VERSION = "p10b1_v1"
GRID, PATCH = 24, 16
PROTO = {"topCam": views.UFG_VIEW_PROTOCOL["topCam"], "sideView": views.UFG_VIEW_PROTOCOL["sideView"]}
QUERY_ARMS = ("R00", "R01", "R02", "R03", "R04", "R05", "AMC-R03", "AMC-R04", "AMC-R05")


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fname(n: str) -> str:
    return n.replace("@", "__").replace("#", "_only_")


def mem() -> dict:
    o = {"rss_max_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30), 3)}
    try:
        import torch
        if torch.backends.mps.is_available():
            o["mps_driver_GiB"] = round(torch.mps.driver_allocated_memory() / (1 << 30), 3)
    except Exception:  # noqa: BLE001
        pass
    return o


class Ctx:
    def __init__(self, a):
        self.a = a
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.plus = load_yaml(resolve_path(self.cfg["plus_config"]))
        self.sl_path = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(self.sl_path)                       # refuses any test list
        self.kb = resolve_path(a.kb_root)
        self.bench = resolve_path(a.benchmark_root)
        self.data_root = resolve_path(a.dataset_root)
        self.assets = F.load_assets(self.kb, own_cache=None)
        self.types, self.ref_types, self.angles = self.assets["types"], self.assets["ref_types"], self.assets["angles"]
        self.reps = self.assets["fkb"].reps
        self.n_ang = len(self.angles)
        self.a0 = self.angles.index(0)
        self.upright = np.arange(self.a0, len(self.reps) * self.n_ang, self.n_ang)
        self.qidx = IN.query_index(self.bench / "questions.jsonl", self.ids)
        self.qimgs = self.qidx["images"]
        self.top_rows, self.side_rows = self.qidx["top_rows"], self.qidx["side_rows"]
        self.top_q = np.array([i for i, m in enumerate(self.qimgs) if m["view"] == "topCam"])
        self.side_q = np.array([i for i, m in enumerate(self.qimgs) if m["view"] == "sideView"])
        self.out = resolve_path(self.cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.p10 = resolve_path(self.cfg["phase10a_dir"])
        self.p10p = resolve_path(self.cfg["phase10aplus_dir"])
        self.p8 = resolve_path(self.cfg["phase8"]["dir"])

    def kb_hash(self):
        if str(self.kb / "src") not in sys.path:
            sys.path.insert(0, str(self.kb / "src"))
        from surgir_kb.kb_v2.registry import kb_v1_hash
        return kb_v1_hash(self.kb / "data")

    def image_id(self, i: int) -> str:
        m = self.qimgs[i]
        return f"{m['view']}:{m['sha256'][:16]}"

    # ------------------------------------------------------------------------------------------------ frozen stage 1
    def global_query_features(self) -> dict[str, np.ndarray]:
        cache = F.FeatureCache(None, [resolve_path(self.cfg["query_features"])])
        qsha = read_json(self.bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
        sig = self.assets["siglip2_cfg"]
        return {v: cache.get(f"siglip2_q_{v}", {"encoder": "siglip2", "cfg": sig, "ids": self.ids, "q": qsha, "view": v})[0] for v in IN.VIEWS}

    def t02_arm(self) -> tuple[dict, dict, dict]:
        T = read_json(self.p8 / "texts.json")
        uniq = sorted({s.lower() for arm in T.values() for v in arm.values() for s in v})
        from surgir_bench.retrieval.encoders import make_encoder
        sig = self.assets["siglip2_cfg"]
        key = stable_hash({"encoder": "siglip2", "cfg": sig, "texts": sha256_text("\n".join(uniq)), "v": KU_VERSION,
                           "text_preprocess": make_encoder("siglip2", sig).TEXT_PREPROCESS})[:16]
        if key != self.cfg["phase8"]["text_cache_key"]:
            raise SystemExit(f"Phase 8 text cache key {key} differs from the frozen one")
        f = self.p8 / "_cache" / f"siglip2_phase8_texts_{key}.npz"
        V = np.load(f)["V"]
        if V.shape[0] != len(uniq):
            raise SystemExit("Phase 8 text cache does not match its texts")
        arm = {"agg": "mean_embedding", "texts": T[self.cfg["phase8"]["text_arm"]]}
        return arm, dict(zip(uniq, V)), {"key": key, "npz_sha256": sha256_file(f), "texts": len(uniq)}

    def rows_of(self, scores: np.ndarray) -> list[dict]:
        return [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in diag.rankings(scores, self.types, self.ids)]

    # ------------------------------------------------------------------------------------------------ tokens
    def query_tokens(self, arm: str, tokens: bool = True) -> dict:
        if arm == "R00":
            man = read_json(self.p10 / "native" / "manifest.json")
            z = np.load(self.p10 / "native" / f"query_{man['query_key']}.npz")
            return {"pooled": z["pooled"], "tokens": z["tokens"] if tokens else None, "source": "phase10a/native"}
        if arm == "R02":
            d = self.p10p / "prep_P02"
            return {"pooled": np.load(d / "query_pooled.npy"), "tokens": np.load(d / "query_tokens.npy") if tokens else None, "source": "phase10aplus/prep_P02"}
        d = self.out / f"q_{arm}"
        return {"pooled": np.load(d / "query_pooled.npy"), "tokens": np.load(d / "query_tokens.npy") if tokens else None, "source": str(d.name)}

    def reference_tokens(self, ref: str, tokens: bool = True) -> dict:
        if ref == "P00":
            files = sorted(f for f in (self.p10 / "native" / "ref_tokens").glob("tokens_*.npy") if not f.name.endswith(".pooled.npy"))
            tok = np.concatenate([np.load(f) for f in files]) if tokens else None
            pooled = np.load(self.p10 / "native" / "pairs.npz")["ref_pooled"]
        elif ref == "P02":
            d = self.p10p / "prep_P02"
            tok = np.load(d / "ref_tokens.npy", mmap_mode="r") if tokens else None
            pooled = np.load(d / "ref_pooled.npy")
        else:
            d = self.out / f"ref_{ref}"
            tok = np.load(d / "ref_tokens.npy", mmap_mode="r") if tokens else None
            pooled = np.load(d / "ref_pooled.npy")
        if tok is not None and tok.shape[0] != len(self.reps) * self.n_ang:
            raise SystemExit("reference token rows do not match 373 x 4")
        return {"tok": tok, "pooled": pooled}


def uniform_store(n: int) -> dict:
    """S00 needs only the valid share v (= 1 without padding); the other keys are inert placeholders for info_tensors."""
    m = GRID * GRID
    return {"v": np.ones((n, m)), "keep_hard": np.ones((n, m), dtype=bool), "keep_dilated": np.ones((n, m), dtype=bool),
            "w_soft": np.ones((n, m)), "bg": np.zeros((n, m)), "u": np.zeros((n, m)), "geo": np.zeros(n, dtype=bool),
            "core": np.zeros((n, m), dtype=bool)}


def s00_full(c: Ctx, Qtok: np.ndarray, Ptok, q_chunk: int, p_chunk: int, device: str) -> np.ndarray:
    """S00 of every query image against the references: topCam images against all rotations, sideView images against the
    upright references (the frozen protocol); [n_query_images, refs * angles], NaN where not computed."""
    import torch
    nref = Ptok.shape[0]
    pst = uniform_store(nref)
    top = MV.match_variants(torch, device, Qtok[c.top_q], Ptok, uniform_store(len(c.top_q)), pst, ["S00"], 0.0, 0.0, True, q_chunk, p_chunk, diag=False)
    up = c.upright
    side = MV.match_variants(torch, device, Qtok[c.side_q], np.asarray(Ptok[up]), uniform_store(len(c.side_q)), {k: v[up] for k, v in pst.items()},
                             ["S00"], 0.0, 0.0, False, q_chunk, p_chunk, diag=False)
    full = np.full((len(c.qimgs), nref), np.nan)
    full[c.top_q] = top["S00"]
    full[np.ix_(c.side_q, up)] = side["S00"]
    return full


def add_paths(ap) -> None:
    from surgir_bench.common import ENV_OVERRIDES
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
