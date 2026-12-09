"""Experiment runner: config -> benchmark checks -> sample selection -> incremental inference -> metadata
-> (separately loaded) evaluation.

Isolation: the inference phase reads questions.jsonl + benchmark_manifest.json only. Ground truth is
loaded by surgir_bench.evaluation after inference has finished (tests run inference with the GT file
removed). Results: <output_root>/<experiment_id>/<backend>/<model_name>/<run_id>/.

Resume: each run stores run_fingerprint.json (model, prompt, benchmark, generation, method, input mode,
image preprocessing, parser). A run is continued only if the fingerprint AND the sample list are
identical; samples already answered (success or parse_error) are never sent again - only samples with
no record or a service/inference error are (re)tried.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import (BENCH_ROOT, ENV_OVERRIDES, append_jsonl, git_info, load_yaml, read_json, read_jsonl, rel_to_bench,
                     resolve_path, runtime_info, sha256_file, stable_hash, utc_now, write_json)
from .dataset.questions import load_questions, select, verify_images
from .methods.parsing import PARSER_VERSION

log = logging.getLogger("surgir_bench")

SMOKE_TOP_IMAGE = "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7/topCam/09_topCam.png"   # spec-confirmed smoke sample

DEFAULTS = {
    "experiment": {"id": "E1", "method": "zero_shot", "input_mode": "dual_view", "prompt": "prompts/zero_shot_v1.txt",
                   "prompt_version": "v1", "seed": 42},
    "dataset": {"root": "FGVC12_CVPR2025_Datasets", "benchmark_root": "benchmark", "verify_images": True},
    "image": {"max_side": None, "max_pixels": None},
    "model": {},
    "generation": {},
    "output": {"root": "results"},
    "run": {"api_confirm_threshold": 30, "abort_after_consecutive_errors": 10, "progress_every": 1},
    "evaluation": {"aliases": "configs/answer_aliases.json", "run_after_inference": True},
    "knowledge_base_root": "..",
}
METHODS = {"zero_shot": "vlm_zero_shot", "fineg_rag": "fineg_rag", "text_rag": "text_rag", "ad_vrag": "ad_vrag", "candidate_rec": "candidate_rec",
           "candidate_compare": "candidate_compare"}
# generation keys that cannot change model outputs (excluded from the resume fingerprint)
_NON_OUTPUT_KEYS = {"timeout", "max_retries", "concurrency"}


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def apply_sets(cfg: dict, sets: list[str] | None) -> dict:
    """--set a.b=value (value parsed as YAML: 3 -> int, true -> bool, [x, y] -> list). Changes the run fingerprint as usual."""
    import yaml
    for s in sets or []:
        if "=" not in s:
            raise SystemExit(f"--set expects key=value, got {s!r}")
        key, val = s.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise SystemExit(f"--set {key}: {p} is not a section")
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def load_config(path: Path, overrides: dict, sets: list[str] | None = None, overlays: list[str] | None = None) -> dict:
    """DEFAULTS < experiment YAML < overlays (in order, e.g. configs/decoding/*.yaml) < --set < CLI overrides."""
    cfg = deep_merge(DEFAULTS, load_yaml(path))
    applied = []
    for ov in overlays or []:
        op = resolve_path(ov)
        if not op.is_file():
            raise SystemExit(f"overlay not found: {ov}")
        data = load_yaml(op)
        if not isinstance(data, dict):
            raise SystemExit(f"overlay {ov} must be a YAML mapping")
        cfg = deep_merge(cfg, data)
        applied.append({"path": rel_to_bench(op), "sha256": sha256_file(op)})
    cfg = apply_sets(cfg, sets)
    ds = cfg["dataset"]
    if ds.get("questions"):                                # spec-style `dataset.questions: benchmark/questions.jsonl`
        ds["benchmark_root"] = str(Path(ds["questions"]).parent)
    for key, env in ENV_OVERRIDES.items():                 # env < CLI
        if os.environ.get(env):
            overrides.setdefault(key, os.environ[env])
    if overrides.get("dataset_root"):
        ds["root"] = overrides["dataset_root"]
    if overrides.get("benchmark_root"):
        ds["benchmark_root"] = overrides["benchmark_root"]
    if overrides.get("model_path"):
        cfg["model"]["model_path"] = overrides["model_path"]
    if overrides.get("model_name"):
        cfg["model"]["name"] = overrides["model_name"]
    if overrides.get("output_dir"):
        cfg["output"]["root"] = overrides["output_dir"]
    if overrides.get("knowledge_base_root"):
        cfg["knowledge_base_root"] = overrides["knowledge_base_root"]
    if overrides.get("seed") is not None:
        cfg["experiment"]["seed"] = int(overrides["seed"])
    cfg["generation"].setdefault("seed", cfg["experiment"]["seed"])
    if cfg["model"].get("model_path"):
        mp = resolve_path(cfg["model"]["model_path"])
        cfg["model"]["model_path"] = str(mp)
    cfg["_config_file"] = rel_to_bench(path)
    cfg["_overlays"] = applied
    return cfg


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "model"


def gpu_info() -> list[dict] | None:
    if "torch" in sys.modules:
        import torch
        if torch.cuda.is_available():
            return [{"name": torch.cuda.get_device_name(i), "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)}
                    for i in range(torch.cuda.device_count())]
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            return [dict(zip(("name", "memory", "driver"), [x.strip() for x in ln.split(",")])) for ln in out.splitlines() if ln]
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def latest_records(pred_path: Path) -> dict[str, dict]:
    if not pred_path.exists():
        return {}
    out = {}
    for r in read_jsonl(pred_path, tolerant=True):            # last record per sample wins
        out[r["sample_id"]] = r
    return out


def fingerprint_diff(a: dict, b: dict, prefix: str = "") -> list[str]:
    diffs = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs += fingerprint_diff(va, vb, f"{prefix}{k}.")
        elif va != vb:
            diffs.append(f"{prefix}{k}: {va!r} != {vb!r}")
    return diffs


REFERENCE_IMAGE_AUTH_KEYS = ("authorized_by", "date", "scope", "statement")


def check_reference_image_authorization(backend: str, cc: dict) -> dict | None:
    """Manufacturer reference images are recorded in SurgIR-KB as local-research-use-only. Sending them to an external
    API is blocked unless candidate_rec.reference_image_authorization names a record the user wrote (YAML / JSON with
    authorized_by, date, scope including "vendor_reference_images" and "external_api", and a statement). Local and mock
    backends never send images anywhere and are not affected."""
    if backend != "api":
        return None
    path = cc.get("reference_image_authorization")
    if not path or not resolve_path(path).exists():
        raise SystemExit("blocked: candidate reference images are manufacturer images recorded as local-research-use-only; an API run "
                         "that sends them needs candidate_rec.reference_image_authorization pointing to the user's authorization record")
    rec = load_yaml(resolve_path(path))
    scope = rec.get("scope") or []
    if any(not rec.get(k) for k in REFERENCE_IMAGE_AUTH_KEYS) or "vendor_reference_images" not in scope or "external_api" not in scope:
        raise SystemExit(f"blocked: {path} is not a complete authorization record ({', '.join(REFERENCE_IMAGE_AUTH_KEYS)}; "
                         "scope must include vendor_reference_images and external_api)")
    return {"path": str(path), "sha256": sha256_file(resolve_path(path)), "authorized_by": rec.get("authorized_by"), "date": str(rec.get("date"))}


class Runner:
    def __init__(self, cfg: dict, args):
        self.cfg, self.args = cfg, args
        self.dataset_root = resolve_path(cfg["dataset"]["root"])
        self.benchmark_root = resolve_path(cfg["dataset"]["benchmark_root"])
        self.prompt_path = resolve_path(cfg["experiment"]["prompt"])

    # ------------------------------------------------------------------ setup
    def prepare(self):
        from .models.factory import make_client
        exp = self.cfg["experiment"]
        if exp["method"] not in METHODS:
            raise ValueError(f"unknown experiment.method {exp['method']} (available: {sorted(METHODS)})")
        self.questions_all, self.manifest = load_questions(self.benchmark_root)
        self.samples = self._select()
        if not self.samples:
            raise SystemExit("no samples selected")
        if self.cfg["dataset"].get("verify_images", True):
            vr = verify_images(self.samples, self.dataset_root, tuple(self.manifest.get("views") or ("topCam", "sideView")))
            if not vr["ok"]:
                out = resolve_path("reports/benchmark_verification_failed.json")
                write_json(out, {"checked_at": utc_now(), "dataset_root": str(self.dataset_root), **vr})
                raise SystemExit(f"image verification FAILED (missing={len(vr['missing'])}, hash mismatch={len(vr['hash_mismatch'])}, "
                                 f"view order ok={vr['view_order_ok']}) - see {rel_to_bench(out)}; formal runs must not continue")
            self.image_check = vr
        self.prompt_text = self.prompt_path.read_text(encoding="utf-8")
        self.prompt_sha = sha256_file(self.prompt_path)
        gen = dict(self.cfg["generation"])
        self.client = make_client(self.cfg["model"], gen)
        self.method = self._make_method()
        self.fingerprint = {
            "experiment_id": exp["id"], "method": self.method.method_id, "input_mode": exp["input_mode"],
            "prompt_version": exp["prompt_version"], "prompt_sha256": self.prompt_sha,
            "benchmark_id": self.manifest["benchmark_id"], "benchmark_version": self.manifest["benchmark_version"],
            "questions_sha256": self.manifest["files"]["questions.jsonl"]["sha256"],
            "model": self.client.fingerprint(),
            "generation": {k: v for k, v in gen.items() if k not in _NON_OUTPUT_KEYS},
            "image": self.cfg["image"], "parser_version": PARSER_VERSION,
        }
        if self.method.fingerprint_params():              # E1 fingerprints stay unchanged (no extra key)
            self.fingerprint["method_params"] = self.method.fingerprint_params()
        self.sample_ids = [q["sample_id"] for q in self.samples]
        self.model_dir = (resolve_path(self.cfg["output"]["root"]) / exp["id"] / self.client.backend / safe_name(self.client.name))
        self.run_dir = self._resolve_run_dir()
        self.method.run_id = self.run_dir.name
        self.method.run_dir = self.run_dir

    def _make_method(self):
        exp = self.cfg["experiment"]
        common = dict(prompt_version=exp["prompt_version"], prompt_sha256=self.prompt_sha, input_mode=exp["input_mode"],
                      dataset_root=self.dataset_root, image_cfg=self.cfg["image"], experiment_id=exp["id"], run_id="")
        if exp["method"] == "zero_shot":
            from .methods.zero_shot import ZeroShotMethod
            zc = exp.get("inference_cache")             # opt-in input-hash cache (off by default: E1 unchanged)
            self.zero_shot_cache = zc
            return ZeroShotMethod(self.client, self.prompt_text, **common, cache_root=resolve_path(zc) if zc else None)
        if exp["method"] == "text_rag":
            return self._make_text_rag(common)
        if exp["method"] == "ad_vrag":
            return self._make_ad_vrag(common)
        if exp["method"] == "candidate_rec":
            return self._make_candidate_rec(common)
        if exp["method"] == "candidate_compare":
            return self._make_candidate_compare(common)
        from .methods.fineg_rag import FineGRAGMethod
        from .retrieval.visual import load_fineg_kb, load_retrieval
        fc = self.cfg.get("fineg") or {}
        for k in ("knowledge_root", "retrieval_root"):
            if not fc.get(k):
                raise ValueError(f"method fineg_rag needs fineg.{k} in the config")
        kb = load_fineg_kb(resolve_path(fc["knowledge_root"]))
        rm, rr = load_retrieval(resolve_path(fc["retrieval_root"]), kb, self.manifest["files"]["questions.jsonl"]["sha256"])
        missing = [q["sample_id"] for q in self.samples if q["sample_id"] not in rr]
        if missing:
            raise SystemExit(f"{len(missing)} selected samples have no retrieval result (e.g. {missing[:3]})")
        self.fineg_info = {"fineg_kb": {k: kb.manifest[k] for k in ("fineg_kb_id", "builder_version", "params", "encoder", "counts", "content_hash")},
                           "retrieval": {k: rm[k] for k in ("retrieval_id", "retriever_version", "fusion", "content_hash")},
                           "paths": {"knowledge_root": str(resolve_path(fc["knowledge_root"])), "retrieval_root": str(resolve_path(fc["retrieval_root"]))}}
        params = {k: v for k, v in fc.items() if k not in ("knowledge_root", "retrieval_root")}
        return FineGRAGMethod(self.client, self.prompt_path, fineg_cfg=params, kb=kb, retrieval_manifest=rm, retrieval=rr, **common)

    def _make_ad_vrag(self, common: dict):
        """E4: FineG KB (candidate images) + validated query vectors + E4 evidence package; all read-only."""
        from .knowledge.e4_kb import load_e4_kb
        from .methods.ad_vrag import ADVRAGMethod
        from .retrieval.candidates import load_query_vectors
        from .retrieval.part_encoder import make_part_encoder
        from .retrieval.visual import load_fineg_kb
        ac = dict(self.cfg.get("ad_vrag") or {})
        for k in ("fineg_knowledge_root", "query_vectors", "e4_knowledge_root"):
            if not ac.get(k):
                raise ValueError(f"method ad_vrag needs ad_vrag.{k} in the config")
        fkb = load_fineg_kb(resolve_path(ac["fineg_knowledge_root"]))
        qv, qidx, qinfo = load_query_vectors(resolve_path(ac["query_vectors"]), fkb.manifest, self.manifest["files"]["questions.jsonl"]["sha256"])
        missing = [q["sample_id"] for q in self.samples if q["sample_id"] not in qidx]
        if missing:
            raise SystemExit(f"{len(missing)} selected samples have no query vectors (e.g. {missing[:3]})")
        e4 = load_e4_kb(resolve_path(ac["e4_knowledge_root"]))
        for k in ("model_id", "revision", "image_size", "preprocess_version", "feature"):
            if e4.manifest["encoder"].get(k) != fkb.manifest["encoder"].get(k):
                raise RuntimeError(f"E4 package and FineG knowledge database use different encoders ({k})")
        opath = resolve_path(ac.get("observe_prompt", "prompts/e4_observe_v1.yaml"))
        mode, evidence = ac.get("mode", "e4"), ac.get("evidence", "cards")
        enc, enc_info = None, None
        if mode == "e4" and evidence == "cards_parts":
            enc = make_part_encoder(ac.get("part_encoder") or {}, resolve_path(self.cfg.get("knowledge_base_root", "..")),
                                    e4.manifest["encoder"], self.client.backend)
            enc_info = enc.identity()
        self.ad_vrag_info = {
            "fineg_kb": {k: fkb.manifest.get(k) for k in ("fineg_kb_id", "builder_version", "encoder", "content_hash")},
            "query_vectors": qinfo, "e4_kb": {k: e4.manifest.get(k) for k in ("e4_kb_id", "builder_version", "counts", "content_hash", "review_status")},
            "observe_prompt": {"path": rel_to_bench(opath), "sha256": sha256_file(opath)}, "part_encoder": enc_info,
            "mode_label": "cards_parts (local crops + part retrieval)" if enc else ("card mode (no local crops / part retrieval)" if mode == "e4" else mode),
            "paths": {"fineg_knowledge_root": str(resolve_path(ac["fineg_knowledge_root"])), "e4_knowledge_root": str(resolve_path(ac["e4_knowledge_root"])),
                      "query_vectors": str(resolve_path(ac["query_vectors"]))}}
        params = {k: v for k, v in ac.items() if k not in ("fineg_knowledge_root", "query_vectors", "e4_knowledge_root", "observe_prompt", "part_encoder")}
        return ADVRAGMethod(self.client, self.prompt_path, ad_cfg=params, fineg_kb=fkb, query_vectors=qv, qv_index=qidx, qv_info=qinfo, e4kb=e4,
                            observe_path=opath, observe_sha256=sha256_file(opath), part_encoder=enc, encoder_info=enc_info, **common)

    def _make_candidate_rec(self, common: dict):
        """E4-New (phase 2): frozen candidate generator + candidate knowledge package (KB v1) + FineG images; read-only."""
        from .methods.candidate_rec import CandidateRecMethod
        cc = dict(self.cfg.get("candidate_rec") or {})
        for k in ("candidates_root", "generator", "candidate_kb_root", "fineg_knowledge_root"):
            if not cc.get(k):
                raise ValueError(f"method candidate_rec needs candidate_rec.{k} in the config")
        croot, g = resolve_path(cc["candidates_root"]), str(cc["generator"])
        man = read_json(croot / "manifest.json")
        if g not in man["generators"]:
            raise SystemExit(f"generator {g} is not in {rel_to_bench(croot / 'manifest.json')} ({sorted(man['generators'])})")
        proto = None
        if not str(man["sample_list"].get("name", "")).startswith("dev"):     # a test split only under the approved protocol
            from .protocol import check_recorded
            proto = check_recorded(man.get("protocol"), "the frozen candidates")
        cpath = croot / g / "candidates.jsonl"
        csha = sha256_file(cpath)
        if csha != man["generators"][g]["output"]["sha256"]:
            raise SystemExit(f"{rel_to_bench(cpath)} does not match its manifest - re-copy the frozen candidates")
        cands = {r["sample_id"]: r["ranking"] for r in read_jsonl(cpath)}
        missing = [q["sample_id"] for q in self.samples if q["sample_id"] not in cands]
        if missing:
            raise SystemExit(f"{len(missing)} selected samples have no frozen candidates (e.g. {missing[:3]}); only {man['sample_list'].get('name')} is frozen")
        kroot = resolve_path(cc["candidate_kb_root"])
        kman = read_json(kroot / "manifest.json")
        if sha256_file(kroot / "types.jsonl") != kman["files"]["types.jsonl"]:
            raise SystemExit("candidate knowledge package does not match its manifest - rebuild or re-copy it")
        kb = {r["type_id"]: r for r in read_jsonl(kroot / "types.jsonl")}
        froot = resolve_path(cc["fineg_knowledge_root"])
        fman = read_json(froot / "fineg_kb_manifest.json")
        if fman["content_hash"] != kman["inputs"]["fineg_kb"]["content_hash"]:
            raise SystemExit("FineG knowledge database differs from the one the candidate package was built on")
        if cc.get("knowledge") in ("names_text_image", "names_image"):
            self._ref_auth = check_reference_image_authorization(self.client.backend, cc)
            for r in kb.values():
                if r.get("reference") and sha256_file(froot / r["reference"]["file"]) != r["reference"]["sha256"]:
                    raise SystemExit(f"reference image of {r['type_id']} does not match the candidate package")
        gen = {"id": g, "name": man["generators"][g]["name"], "sha256": csha, "exploratory": man["generators"][g]["exploratory"]}
        refsel, refsel_info = None, None
        if cc.get("reference_selection", "fixed") == "query":
            if not cc.get("reference_selection_root"):
                raise ValueError("reference_selection: query needs candidate_rec.reference_selection_root")
            rroot = resolve_path(cc["reference_selection_root"])
            rman = read_json(rroot / "manifest.json")
            rsha = sha256_file(rroot / "refsel.jsonl")
            if rsha != rman["files"]["refsel.jsonl"]:
                raise SystemExit(f"{rel_to_bench(rroot / 'refsel.jsonl')} does not match its manifest - re-copy the reference selection")
            if not str(rman["sample_list"].get("name", "")).startswith("dev"):
                from .protocol import check_recorded
                if check_recorded(rman.get("protocol"), "the reference selection")["sha256"] != (proto or {}).get("sha256"):
                    raise SystemExit("the reference selection and the candidates were made under different protocols")
            if rman["fineg_kb"]["content_hash"] != fman["content_hash"]:
                raise SystemExit("the reference selection was made on another FineG knowledge database")
            refsel = {r["sample_id"]: r["references"] for r in read_jsonl(rroot / "refsel.jsonl")}
            for row in refsel.values():
                for x in row.values():
                    if x.get("reference_image_id") and sha256_file(froot / x["file"]) != x["sha256"]:
                        raise SystemExit(f"query-conditioned reference {x['reference_image_id']} does not match its sha256")
            refsel_info = {"sha256": rsha, "version": rman.get("version"), "rule": rman.get("rule"), "manifest_sha256": sha256_file(rroot / "manifest.json")}
        cache = cc.get("inference_cache", "results/_vlm_input_cache")
        self.candidate_rec_info = {"reference_image_authorization": getattr(self, "_ref_auth", None),
                                   "generator": {**gen, "rule": man["generators"][g]["rule"], "origin": man["generators"][g]["origin"]},
                                   "candidates_manifest_sha256": sha256_file(croot / "manifest.json"), "shared": man.get("shared"),
                                   "candidate_kb": {k: kman.get(k) for k in ("candidate_kb_version", "content_hash", "kb_v1_hash", "reference_rule", "coverage")},
                                   "fineg_kb_content_hash": fman["content_hash"], "inference_cache": cache, "reference_selection": refsel_info,
                                   "test_protocol": proto, "split": man["sample_list"].get("name"),
                                   "protocol": "candidate-assisted open recognition (open-ended E1 task; answers outside the candidates allowed)"}
        params = {k: v for k, v in cc.items() if k in ("knowledge", "top_k", "reference_max_side", "reference_selection")}
        return CandidateRecMethod(self.client, self.prompt_path, cr_cfg=params, candidates=cands, generator=gen, kb_types=kb, kb_manifest=kman,
                                  fineg_root=froot, cache_root=resolve_path(cache) if cache else None, refsel=refsel, refsel_info=refsel_info, **common)

    def _make_candidate_compare(self, common: dict):
        """Next Generation phase 1 (dev_v2 only, exploratory): small-set comparisons over the frozen R14 ranking, names only."""
        from .methods.candidate_compare import MODES, POOL, SWAP_RULE, SWAP_SUBSET, CandidateCompareMethod, swap_subset
        cc = dict(self.cfg.get("candidate_compare") or {})
        for k in ("candidates_root", "generator", "candidate_kb_root", "mode", "final_prompt"):
            if not cc.get(k):
                raise ValueError(f"method candidate_compare needs candidate_compare.{k} in the config")
        if cc["mode"] not in MODES:
            raise ValueError(f"candidate_compare.mode must be one of {sorted(MODES)}")
        from .protocol import is_test
        sl = read_json(resolve_path(self.args.sample_list)) if self.args.sample_list else {}
        croot, g = resolve_path(cc["candidates_root"]), str(cc["generator"])
        man = read_json(croot / "manifest.json")
        split = str(man["sample_list"].get("name", ""))
        if is_test(sl.get("name") if isinstance(sl, dict) else None, self.args.sample_list) or not split.startswith("dev"):
            raise SystemExit("candidate_compare is an exploratory dev_v2-only method: test splits are never read or run")
        if g not in man["generators"]:
            raise SystemExit(f"generator {g} is not in {rel_to_bench(croot / 'manifest.json')} ({sorted(man['generators'])})")
        cpath = croot / g / "candidates.jsonl"
        csha = sha256_file(cpath)
        if csha != man["generators"][g]["output"]["sha256"]:
            raise SystemExit(f"{rel_to_bench(cpath)} does not match its manifest - re-copy the frozen candidates")
        cands = {r["sample_id"]: r["ranking"] for r in read_jsonl(cpath)}
        missing = [q["sample_id"] for q in self.samples if q["sample_id"] not in cands]
        if missing:
            raise SystemExit(f"{len(missing)} selected samples have no frozen candidates (e.g. {missing[:3]}); only {split} is frozen")
        short = [s for s, r in cands.items() if len(r) < POOL[cc["mode"]]]
        if short:
            raise SystemExit(f"{len(short)} frozen rankings are shorter than the {POOL[cc['mode']]} candidates mode {cc['mode']} needs")
        kroot = resolve_path(cc["candidate_kb_root"])
        kman = read_json(kroot / "manifest.json")
        if sha256_file(kroot / "types.jsonl") != kman["files"]["types.jsonl"]:
            raise SystemExit("candidate knowledge package does not match its manifest - rebuild or re-copy it")
        kb = {r["type_id"]: r for r in read_jsonl(kroot / "types.jsonl")}
        unknown = sorted({t for r in cands.values() for t in r[: POOL[cc["mode"]]] if t not in kb})
        if unknown:
            raise SystemExit(f"candidate types without a knowledge card: {unknown[:5]}")
        fpath = resolve_path(cc["final_prompt"])
        final_prompt = {"path": fpath, "sha256": sha256_file(fpath)}
        swap_keys = swap_subset([q for q in self.questions_all if q["sample_id"] in cands], SWAP_SUBSET)   # fixed, not configurable
        gen = {"id": g, "name": man["generators"][g]["name"], "sha256": csha, "exploratory": man["generators"][g]["exploratory"]}
        cache = cc.get("inference_cache", "results/_vlm_input_cache_ng1")
        self.candidate_compare_info = {
            "generator": {**gen, "rule": man["generators"][g]["rule"], "origin": man["generators"][g]["origin"]},
            "candidates_manifest_sha256": sha256_file(croot / "manifest.json"), "split": split, "mode": cc["mode"], "condition": MODES[cc["mode"]],
            "candidate_kb": {k: kman.get(k) for k in ("candidate_kb_version", "content_hash", "kb_v1_hash")},
            "final_prompt": {"path": rel_to_bench(fpath), "sha256": final_prompt["sha256"]},
            "swap_subset": {"rule": SWAP_RULE, "n": len(swap_keys), "pairs": [list(k) for k in swap_keys]} if cc["mode"] == "pairwise" else None,
            "inference_cache": cache, "exploratory": True,
            "protocol": ("candidate-restricted identification (diagnostic)" if cc["mode"] in ("select", "pairwise")
                         else "candidate-assisted open recognition over a compact set")}
        return CandidateCompareMethod(self.client, self.prompt_path, mode=cc["mode"], candidates=cands, generator=gen, kb_types=kb,
                                      kb_manifest=kman, cache_root=resolve_path(cache) if cache else None, final_prompt=final_prompt,
                                      swap_keys=swap_keys, **common)

    def _make_text_rag(self, common: dict):
        """E2: load the released SurgIR-KB Text Knowledge Base (read-only) and its BM25 / dense retriever."""
        from .methods.text_rag import TextRAGMethod
        tc = dict(self.cfg.get("text_rag") or {})
        root = resolve_path(tc.get("text_kb_root", "../data/text_knowledge"))
        index_root = resolve_path(tc.get("index_root", "../indexes/text"))
        kb_root = resolve_path(self.cfg.get("knowledge_base_root", ".."))
        man = root / "knowledge_manifest.json"
        if not man.exists():
            raise SystemExit(f"text knowledge base not found: {man} (build it with scripts/build_text_kb.py or copy data/text_knowledge + indexes/text)")
        m = read_json(man)
        corpus = root / "retrieval_corpus.jsonl"
        csha = sha256_file(corpus)
        if m.get("files", {}).get("retrieval_corpus.jsonl") not in (None, csha):
            raise SystemExit("retrieval_corpus.jsonl does not match knowledge_manifest.json - incomplete copy of the text knowledge base")
        if str(kb_root / "src") not in sys.path:
            sys.path.insert(0, str(kb_root / "src"))
        from surgir_kb.text_kb.retrieval import TextRetriever
        rcfg = {"retrieval": {"backend": tc.get("backend", "bm25"), "deduplicate_by": tc.get("deduplicate_by", "instrument_type"),
                              "default_card_types": tc.get("card_types", ["instrument_type", "instrument_variant"])},
                "embedding": tc.get("embedding") or {"enabled": False}}
        retriever = TextRetriever.from_release(root, index_root, rcfg)
        types = {c["card_id"]: {"canonical_name": c["canonical_name"], "aliases": c.get("aliases") or []}
                 for c in read_jsonl(root / "type_cards.jsonl")}
        dpath = resolve_path(tc.get("describe_prompt", "prompts/e2_describe_v1.txt"))
        dtext = dpath.read_text(encoding="utf-8")
        kb_info = {"knowledge_version": m["knowledge_version"], "corpus_sha256": csha, "facts": m.get("facts"),
                   "llm_extraction": m.get("llm_extraction"), "cards": m.get("cards"), "root": str(root), "index_root": str(index_root),
                   "bm25_index": (index_root / "bm25/bm25.json").exists()}
        self.text_kb_info = {**kb_info, "describe_prompt": {"path": rel_to_bench(dpath), "sha256": sha256_file(dpath)}}
        params = {k: v for k, v in tc.items() if k not in ("text_kb_root", "index_root", "describe_prompt", "embedding")}
        return TextRAGMethod(self.client, self.prompt_path, rag_cfg=params, retriever=retriever, describe_text=dtext,
                             describe_sha256=sha256_file(dpath), kb_info=kb_info, type_names=types, **common)

    def _select(self) -> list[dict]:
        a = self.args
        ids = []
        for s in a.sample_id or []:
            ids += [x for x in s.split(",") if x]
        if a.sample_list:
            sl = read_json(resolve_path(a.sample_list))
            ids += sl["sample_ids"] if isinstance(sl, dict) else list(sl)
        if a.smoke:
            ids += [q["sample_id"] for q in self.questions_all if q["images"][0]["path"] == SMOKE_TOP_IMAGE]
        return select(self.questions_all, sample_ids=ids or None, trays=a.tray, class_names=a.class_name,
                      limit=a.limit, seed=self.cfg["experiment"]["seed"])

    def _resolve_run_dir(self) -> Path:
        a = self.args
        fp_hash = stable_hash(self.fingerprint)[:8]
        candidates = []
        if self.model_dir.exists():
            for d in sorted(self.model_dir.iterdir(), reverse=True):
                f = d / "run_fingerprint.json"
                if f.exists():
                    candidates.append((d, read_json(f)))
        if a.run_id:
            match = [c for c in candidates if c[0].name == a.run_id]
            if not match:
                raise SystemExit(f"--run-id {a.run_id} not found under {rel_to_bench(self.model_dir)}")
            candidates = match
        if a.resume or a.run_id:
            if not candidates:
                raise SystemExit(f"--resume: no previous run under {rel_to_bench(self.model_dir)}")
            d, stored = candidates[0]
            no_selection = not (a.sample_id or a.sample_list or a.smoke or a.tray or a.class_name or a.limit is not None)
            if no_selection:                               # plain --resume: continue the stored sample list
                by_id = {q["sample_id"]: q for q in self.questions_all}
                missing = [s for s in stored["sample_ids"] if s not in by_id]
                if missing:
                    raise SystemExit(f"stored sample ids not in this benchmark: {missing[:5]}")
                self.samples = [by_id[s] for s in stored["sample_ids"]]
                self.sample_ids = list(stored["sample_ids"])
            diffs = fingerprint_diff(stored["fingerprint"], self.fingerprint)
            if stored["sample_ids"] != self.sample_ids:
                diffs.append(f"sample list differs ({len(stored['sample_ids'])} stored vs {len(self.sample_ids)} now)")
            if diffs:
                raise SystemExit("refusing to resume - configuration differs from the stored run:\n  " + "\n  ".join(diffs))
            log.info("resuming run %s", rel_to_bench(d))
            return d
        if not a.new_run:                                  # default: continue an identical run instead of re-calling the model
            for d, stored in candidates:
                if stored["fingerprint"] == self.fingerprint and stored["sample_ids"] == self.sample_ids:
                    log.info("identical configuration + sample list found -> continuing %s (use --new-run for a fresh run)",
                             rel_to_bench(d))
                    return d
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"_{fp_hash}"
        d = self.model_dir / run_id
        d.mkdir(parents=True, exist_ok=False)
        write_json(d / "run_fingerprint.json", {"fingerprint": self.fingerprint, "fingerprint_sha256": stable_hash(self.fingerprint),
                                                "sample_ids": self.sample_ids})
        return d

    # ------------------------------------------------------------------ metadata
    def _write_config_and_metadata(self, status: str, started: str, counts: dict | None = None, ended: str | None = None):
        cfg = {k: v for k, v in self.cfg.items() if not k.startswith("_")}
        write_json(self.run_dir / "experiment_config.json", {
            "config_file": self.cfg.get("_config_file"), "resolved_config": cfg,
            "resolved_paths": {"dataset_root": str(self.dataset_root), "benchmark_root": str(self.benchmark_root),
                               "prompt": str(self.prompt_path), "output_dir": str(self.run_dir),
                               "knowledge_base_root": str(resolve_path(self.cfg.get("knowledge_base_root", "..")))},
            "overlays": self.cfg.get("_overlays") or [], "cli": {k: v for k, v in vars(self.args).items()}})
        mf = self.manifest
        prev = self.run_dir / "experiment_metadata.json"
        sessions = []
        if prev.exists():
            try:
                pm = read_json(prev)
                sessions = pm.get("sessions") or []
                first_started = pm.get("first_started_at") or pm.get("started_at")
            except (ValueError, OSError):
                first_started = started
        else:
            first_started = started
        if not sessions or sessions[-1].get("session_id") != self.session_id:
            sessions.append({"session_id": self.session_id, "started_at": started})
        sessions[-1].update({"status": status, "ended_at": ended, "git_commit": (git_info() or {}).get("commit_sha")})
        meta = {
            "status": status, "first_started_at": first_started, "sessions": sessions, "run_id": self.run_dir.name, "experiment_id": self.cfg["experiment"]["id"],
            "method": self.method.method_id, "input_mode": self.cfg["experiment"]["input_mode"],
            "method_params": self.method.fingerprint_params() or None, "fineg": getattr(self, "fineg_info", None),
            "text_kb": getattr(self, "text_kb_info", None), "ad_vrag": getattr(self, "ad_vrag_info", None),
            "candidate_rec": getattr(self, "candidate_rec_info", None),
            "candidate_compare": getattr(self, "candidate_compare_info", None),
            **({"zero_shot_inference_cache": self.zero_shot_cache} if getattr(self, "zero_shot_cache", None) else {}),
            "started_at": started, "ended_at": ended, "git": git_info(),
            "benchmark": {"benchmark_id": mf["benchmark_id"], "benchmark_version": mf["benchmark_version"],
                          "content_hash": mf["content_hash"], "questions_sha256": mf["files"]["questions.jsonl"]["sha256"],
                          "images_digest": mf["images_digest"], "benchmark_root": str(self.benchmark_root)},
            "ground_truth_version": mf["ground_truth_version"],
            "prompt": {"path": rel_to_bench(self.prompt_path), "version": self.cfg["experiment"]["prompt_version"], "sha256": self.prompt_sha},
            "parser_version": PARSER_VERSION,
            "model": self.client.describe(), "fingerprint_sha256": stable_hash(self.fingerprint),
            "generation": self.cfg["generation"], "image_preprocessing": self.cfg["image"],
            "seed": self.cfg["experiment"]["seed"], "runtime": runtime_info(), "gpu": gpu_info(),
            "image_verification": getattr(self, "image_check", None) and {k: v for k, v in self.image_check.items() if k != "missing"},
            "config_overlays": self.cfg.get("_overlays") or [],
            "n_samples": len(self.sample_ids), "sample_ids": self.sample_ids, "counts": counts,
        }
        write_json(self.run_dir / "experiment_metadata.json", meta)
        write_json(self.run_dir / "sample_list.json", {"selection": {"sample_id": self.args.sample_id, "tray": self.args.tray,
                                                                     "class_name": self.args.class_name, "limit": self.args.limit,
                                                                     "seed": self.cfg["experiment"]["seed"], "smoke": self.args.smoke,
                                                                     "sample_list": self.args.sample_list},
                                                       "benchmark_version": mf["benchmark_version"], "sample_ids": self.sample_ids})

    # ------------------------------------------------------------------ cost gate
    def _cost_gate(self, pending: int):
        if self.client.backend != "api" or pending <= int(self.cfg["run"]["api_confirm_threshold"]) or self.args.yes:
            return
        est = self._estimate_cost(pending)
        n_img = 2 + (int((self.cfg.get("fineg") or {}).get("top_m", 1)) if self.method.method_id == "fineg_rag" else 0)
        if self.method.method_id == "ad_vrag":                 # upper bound per call: answer call (2 + K + part images)
            ac = self.cfg.get("ad_vrag") or {}
            n_img = 2 + int(ac.get("candidates_k", 5)) + int(ac.get("max_part_images", 4))
        if self.method.method_id == "candidate_rec":
            cc = self.cfg.get("candidate_rec") or {}
            n_img = 2 + (int(cc.get("top_k", 5)) if cc.get("knowledge") in ("names_text_image", "names_image") else 0)
        calls = 2 if self.method.method_id in ("text_rag", "ad_vrag") else 1     # ad_vrag: upper bound (observe + answer)
        if self.method.method_id == "candidate_compare":       # upper bound per sample (pairwise: 10 pairs, swapped on the subset)
            calls = {"select": 1, "pairwise": 20, "setwise": 5, "setwise_prior": 5}[(self.cfg.get("candidate_compare") or {}).get("mode")]
        raise SystemExit(f"API run of {pending} samples ({calls * pending} calls, ~{calls * n_img * pending} images) exceeds run.api_confirm_threshold="
                         f"{self.cfg['run']['api_confirm_threshold']}. Estimated cost: {est}. Re-run with --yes after authorising the spend.")

    def _estimate_cost(self, n: int) -> str:
        price = self.cfg["model"].get("pricing") or {}
        toks = []
        for d in self.model_dir.glob("*/predictions.jsonl"):
            toks += [(r.get("input_tokens"), r.get("output_tokens")) for r in read_jsonl(d, tolerant=True)
                     if r.get("input_tokens") is not None and r.get("output_tokens") is not None]
        if not toks:
            return "unknown (run a --limit 1 smoke test first to measure tokens per sample)"
        ain = sum(t[0] for t in toks) / len(toks)
        aout = sum(t[1] for t in toks) / len(toks)
        if price.get("input_per_1m_tokens") is None or price.get("output_per_1m_tokens") is None:
            return f"~{ain:.0f} input + {aout:.0f} output tokens/sample measured; set model.pricing for a USD estimate"
        usd = n * (ain * float(price["input_per_1m_tokens"]) + aout * float(price["output_per_1m_tokens"])) / 1e6
        return f"~USD {usd:.2f} ({ain:.0f} in + {aout:.0f} out tokens/sample from {len(toks)} earlier calls)"

    # ------------------------------------------------------------------ main loop
    def run(self) -> Path:
        started = utc_now()
        self.session_id = uuid.uuid4().hex[:12]
        pred_path = self.run_dir / "predictions.jsonl"
        done = latest_records(pred_path)
        pending = [q for q in self.samples if q["sample_id"] not in done or done[q["sample_id"]]["status"] == "inference_error"]
        kept = len(self.samples) - len(pending)
        print(f"run dir : {rel_to_bench(self.run_dir)}")
        print(f"samples : {len(self.samples)} selected, {kept} already answered (kept), {len(pending)} to run")
        self._cost_gate(len(pending))
        fh = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(fh)
        self._write_config_and_metadata("running", started)
        status = "completed"
        if pending:
            t0 = time.perf_counter()
            self.client.load()                               # weights / session loaded exactly once
            log.info("model loaded: %s", json.dumps(self.client.describe(), default=str)[:2000])
            self._write_config_and_metadata("running", started)
            stats = {"success": 0, "parse_error": 0, "inference_error": 0, "lat": [], "truncated": 0}
            consecutive_err = [0]
            abort_n = int(self.cfg["run"]["abort_after_consecutive_errors"])

            def on_record(rec, i):
                append_jsonl(pred_path, rec)
                stats[rec["status"]] += 1
                stats["truncated"] += (rec.get("extra") or {}).get("finish_reason") in ("length", "max_tokens")
                if rec.get("latency_ms") is not None and rec["status"] != "inference_error":
                    stats["lat"].append(rec["latency_ms"])
                consecutive_err[0] = consecutive_err[0] + 1 if rec["status"] == "inference_error" else 0
                el = time.perf_counter() - t0
                eta = el / i * (len(pending) - i)
                avg = sum(stats["lat"]) / len(stats["lat"]) if stats["lat"] else float("nan")
                msg = (f"[{i}/{len(pending)}] ok={stats['success']} parse_err={stats['parse_error']} "
                       f"inf_err={stats['inference_error']} truncated={stats['truncated']} avg_latency={avg:.0f}ms elapsed={el/60:.1f}min eta={eta/60:.1f}min")
                if i % int(self.cfg["run"]["progress_every"]) == 0 or i == len(pending):
                    print(msg, flush=True)
                log.info("%s %s %s", rec["sample_id"], rec["status"], msg)
                if rec["status"] == "inference_error":
                    log.warning("%s inference_error: %s", rec["sample_id"], rec.get("error"))
                if abort_n and consecutive_err[0] >= abort_n:
                    raise RuntimeError(f"{abort_n} consecutive inference errors (last: {rec.get('error')}) - aborting; "
                                       f"fix the backend and re-run with --resume")

            try:
                i = 0
                if self.client.backend == "api" and int(self.cfg["generation"].get("concurrency", 1)) > 1:
                    with ThreadPoolExecutor(max_workers=int(self.cfg["generation"]["concurrency"])) as ex:
                        futs = {ex.submit(self.method.run_batch, [q]): q for q in pending}
                        for fut in as_completed(futs):
                            i += 1
                            on_record(fut.result()[0], i)
                else:
                    bs = max(1, int(self.cfg["generation"].get("batch_size", 1)))
                    for s in range(0, len(pending), bs):
                        for rec in self.method.run_batch(pending[s: s + bs]):
                            i += 1
                            on_record(rec, i)
            except KeyboardInterrupt:
                status = "interrupted"
                print("\ninterrupted - finished samples are saved; continue with --resume", flush=True)
            except RuntimeError as e:
                status = "aborted"
                print(f"\n{e}", flush=True)
        final = latest_records(pred_path)
        counts = {s: sum(1 for sid in self.sample_ids if final.get(sid, {}).get("status") == s)
                  for s in ("success", "parse_error", "inference_error")}
        counts["missing"] = sum(1 for sid in self.sample_ids if sid not in final)
        if status == "completed" and (counts["missing"] or counts["inference_error"]):
            status = "completed_with_errors"
        self._write_config_and_metadata(status, started, counts, utc_now())
        print(f"status  : {status} {counts}")
        log.removeHandler(fh)
        fh.close()
        return self.run_dir
