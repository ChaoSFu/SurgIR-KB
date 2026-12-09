"""E4-New inference method (phase 2): candidate-assisted recognition over a frozen candidate generator.

One VLM call per sample: the anonymised query images (Image 1 top view, Image 2 side view), the top-K candidate types
of a frozen generator (retrieval/candidates_p2_dev_v2, scripts/freeze_candidates_p2.py) in its ranking order, and the
open-ended E1 task (prompts/e4new_candidates_v1.yaml). The conditions change only the candidate knowledge:
  names             A  canonical name, verified aliases, family
  names_text        B  + the documented visual features of KB v1 (the R13 attribute inventory)
  names_text_image  C  + one fixed whole-instrument catalogue image per candidate (FineG representative rank 0)
  names_image       D0 names + one fixed catalogue image (no feature text)              phase 3
                    D1 the same with the query-conditioned image (reference_selection: query, retrieval/refsel.py)
top_k sets the number of candidates (5; phase 3 A20: 20 names).
Model, query images, output format, candidate order and decoding stay identical. No ADR observations, no evidence
scores, no second call. The task is open-ended: the model may answer outside the candidates (candidate-assisted open
recognition, not closed-set). Inference never reads ground truth.

Inference cache: a response is stored under the hash of everything the model receives (model and generation
fingerprint, every text segment, the pixels of every image). A later request with exactly the same input reuses it
instead of a new call (byte-identical duplicate image pairs, unchanged candidate lists under another generator).
Runs that share a cache and run at the same time (threads, or the conditions of one replicate started together) wait
for each other: an uncached input is locked, across processes, from the cache lookup until its response is stored, so
it is still sent once.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

try:
    import fcntl
except ImportError:                       # not POSIX: no cross-process lock; concurrent runs may repeat a call
    fcntl = None

from ..common import load_yaml, read_json, utc_now, write_json
from ..models.base import PreparedImage, VLMResult, prepare_image
from .zero_shot import INPUT_MODES, ZeroShotMethod, query_parts

KNOWLEDGE = {"names": "A", "names_text": "B", "names_text_image": "C", "names_image": "D"}
SELECTIONS = ("fixed", "query")
NON_OUTPUT_GENERATION = {"timeout", "max_retries", "concurrency", "batch_size"}


def input_key(client, parts: list) -> str:
    """sha256 over the model / generation fingerprint and every part (text, or image size + pixels)."""
    h = hashlib.sha256()
    gen = {k: v for k, v in (client.gen_cfg or {}).items() if k not in NON_OUTPUT_GENERATION}
    h.update(json.dumps({"model": client.fingerprint(), "generation": gen}, sort_keys=True, default=str).encode())
    for p in parts:
        if isinstance(p, str):
            h.update(b"T" + hashlib.sha256(p.encode("utf-8")).digest())
        else:
            h.update(b"I" + repr(tuple(p.image.size)).encode() + hashlib.sha256(p.image.tobytes()).digest())
    return h.hexdigest()


class InferenceCache:
    def __init__(self, root: Path | None):
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if self.root is None or not self._path(key).exists():
            return None
        return read_json(self._path(key))

    @contextlib.contextmanager
    def locked(self, keys):
        """Hold an exclusive lock on every key not yet in the cache (sorted, so concurrent runs cannot deadlock)."""
        fds = []
        try:
            if self.root is not None and fcntl is not None:
                for key in sorted(set(keys)):
                    if self.get(key) is None:
                        lock = self._path(key).with_suffix(".lock")
                        lock.parent.mkdir(parents=True, exist_ok=True)
                        fds.append(os.open(lock, os.O_RDWR | os.O_CREAT, 0o644))
                        fcntl.flock(fds[-1], fcntl.LOCK_EX)
            yield
        finally:
            for fd in fds:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def put(self, key: str, res: VLMResult, meta: dict) -> None:
        if self.root is None or res.status != "success":
            return
        write_json(self._path(key), {"key": key, "created_at": utc_now(), **meta, "result": res.to_dict()})


class CandidateRecMethod(ZeroShotMethod):
    method_id = "candidate_rec"

    def __init__(self, client, prompt_path: Path, prompt_version: str, prompt_sha256: str, input_mode: str, dataset_root: Path,
                 image_cfg: dict, experiment_id: str, run_id: str, cr_cfg: dict, candidates: dict[str, list[str]], generator: dict,
                 kb_types: dict[str, dict], kb_manifest: dict, fineg_root: Path, cache_root: Path | None,
                 refsel: dict[str, dict] | None = None, refsel_info: dict | None = None):
        if input_mode not in ("dual_view", "top_only", "single_view"):
            raise NotImplementedError("E4-New is implemented for dual_view and (with single-view prompts) top_only / single_view input")
        self.tpl = load_yaml(prompt_path)
        if len(self.tpl["query_image_labels"]) != len(INPUT_MODES[input_mode]):
            raise NotImplementedError(f"input_mode={input_mode} needs a prompt with {len(INPUT_MODES[input_mode])} query image label(s)")
        super().__init__(client, "", prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id)
        self.cfg = {"knowledge": "names", "top_k": 5, "reference_max_side": 512, "reference_selection": "fixed", **(cr_cfg or {})}
        if self.cfg["knowledge"] not in KNOWLEDGE:
            raise ValueError(f"candidate_rec.knowledge must be one of {sorted(KNOWLEDGE)}")
        if self.cfg["reference_selection"] not in SELECTIONS:
            raise ValueError(f"candidate_rec.reference_selection must be one of {SELECTIONS}")
        if self.cfg["reference_selection"] == "query" and not refsel:
            raise ValueError("reference_selection: query needs a frozen query-conditioned selection (scripts/build_refsel_p3.py)")
        self.refsel, self.refsel_info = refsel or {}, refsel_info
        if int(self.cfg["top_k"]) < 1:
            raise ValueError("candidate_rec.top_k must be >= 1")
        self.candidates, self.generator, self.kb, self.kb_manifest = candidates, generator, kb_types, kb_manifest
        self.fineg_root, self.cache = fineg_root, InferenceCache(cache_root)
        self._ref_cache: dict[str, PreparedImage] = {}

    @property
    def condition(self) -> str:
        c = KNOWLEDGE[self.cfg["knowledge"]]
        if c == "D":
            c = "D1" if self.cfg["reference_selection"] == "query" else "D0"
        return c

    def fingerprint_params(self) -> dict:
        out = {"generator": self.generator["id"], "generator_name": self.generator["name"], "candidates_sha256": self.generator["sha256"],
               "candidate_kb": self.kb_manifest["content_hash"], "condition": self.condition,
               **{k: self.cfg[k] for k in ("knowledge", "top_k", "reference_max_side")}}
        if self.cfg["reference_selection"] != "fixed":                 # phase-2 fingerprints stay unchanged
            out.update(reference_selection=self.cfg["reference_selection"], refsel_sha256=(self.refsel_info or {}).get("sha256"))
        return out

    def _ref_image(self, rel: str) -> PreparedImage:
        if rel not in self._ref_cache:
            self._ref_cache[rel] = prepare_image(self.fineg_root / rel, max_side=self.cfg["reference_max_side"],
                                                 encode_png=self.client.needs_png_bytes())
        return self._ref_cache[rel]

    def reference_for(self, sample_id: str, type_id: str) -> dict | None:
        """The catalogue image shown for one candidate: the fixed rank-0 representative, or the query-conditioned one
        (falling back to the fixed one, with the reason, when no reference-level score exists)."""
        fixed = self.kb[type_id].get("reference")
        if self.cfg["reference_selection"] == "query":
            s = (self.refsel.get(sample_id) or {}).get(type_id) or {}
            if s.get("reference_image_id"):
                return {"image_id": s["reference_image_id"], "file": s["file"], "selection": "query",
                        "scores": {k: s.get(k) for k in ("topCam_similarity", "sideView_similarity", "matched_rotation", "reference_score",
                                                         "image_type", "product_ids", "source_ids", "rank_in_type", "differs_from_fixed")}}
            if fixed:
                return {"image_id": fixed["image_id"], "file": fixed["file"], "selection": f"fixed_fallback: {s.get('fallback', 'no query-conditioned score')}"}
            return None
        return {"image_id": fixed["image_id"], "file": fixed["file"], "selection": "fixed"} if fixed else None

    def candidate_list(self, sample_id: str) -> list[str]:
        if sample_id not in self.candidates:
            raise KeyError(f"no frozen candidates for {sample_id} (generator {self.generator['id']})")
        return self.candidates[sample_id][: int(self.cfg["top_k"])]

    def build_parts(self, q: dict) -> tuple[list, list[dict], list[dict]]:
        t, kn = self.tpl, self.cfg["knowledge"]
        q_imgs = self.build_images(q)
        parts = [*query_parts(f"{t['intro']}\n\n{t['query_intro']}", t["query_image_labels"], q_imgs), t["candidates_intro"]]
        roles = [{"view": v} for v in INPUT_MODES[self.input_mode]]
        shown = []
        for i, tid in enumerate(self.candidate_list(q["sample_id"]), 1):
            k = self.kb[tid]
            line = t["candidate_label"].format(i=i, name=k["canonical_name"], family=k["family_name"])
            if k["verified_aliases"]:
                line += t["aliases"].format(aliases=", ".join(k["verified_aliases"]))
            info = {"rank": i, "type_id": tid, "n_aliases": len(k["verified_aliases"]), "n_features": None, "reference": None}
            if kn in ("names_text", "names_text_image"):
                feats = [m["text"] for m in k["morphology"]]
                line += t["features"].format(features="; ".join(feats)) if feats else t["no_features"]
                info["n_features"] = len(feats)
            ref = self.reference_for(q["sample_id"], tid) if kn in ("names_text_image", "names_image") else None
            if ref is not None:
                parts.append(line + t["image_label"])
                parts.append(self._ref_image(ref["file"]))
                roles.append({"view": "reference", "type_id": tid, "image_id": ref["image_id"], "selection": ref["selection"]})
                info["reference"] = ref["image_id"]
                info["reference_selection"] = ref["selection"]
                if ref.get("scores"):
                    info["reference_scores"] = ref["scores"]
            else:
                parts.append(line)
            shown.append(info)
        parts.append(t["instruction"] + "\n\n" + t["task"])
        merged = []
        for p in parts:
            if isinstance(p, str) and merged and isinstance(merged[-1], str):
                merged[-1] = merged[-1] + "\n" + p
            else:
                merged.append(p)
        return merged, roles, shown

    def run_batch(self, qs: list[dict]) -> list[dict]:
        built = []
        for q in qs:
            try:
                parts, roles, shown = self.build_parts(q)
                built.append((parts, roles, shown, input_key(self.client, parts)))
            except Exception as e:  # noqa: BLE001 - recorded, not hidden
                built.append(e)
        with self.cache.locked(b[3] for b in built if not isinstance(b, Exception)):
            return self._answer(qs, built)

    def _answer(self, qs: list[dict], built: list) -> list[dict]:
        cached, todo, order = {}, [], {}
        for b in built:
            if isinstance(b, Exception):
                continue
            key = b[3]
            if key in cached or key in order:
                continue
            hit = self.cache.get(key)
            if hit is not None:
                cached[key] = hit
            else:
                order[key] = len(todo)
                todo.append(b[0])
        fresh = self.client.predict_parts_batch(todo) if todo else []
        out, sent = [], set()
        for q, b in zip(qs, built):
            if isinstance(b, Exception):
                out.append(self._record(q, None, None, error=f"prompt construction failed: {type(b).__name__}: {b}"))
                continue
            parts, roles, shown, key = b
            if key in cached:
                res, cache = VLMResult(**cached[key]["result"]), {"hit": True, "source_run": cached[key].get("run_id"),
                                                                    "source_sample": cached[key].get("sample_id")}
            else:
                res = fresh[order[key]]
                first = key not in sent
                sent.add(key)
                cache = {"hit": not first, "source_run": self.run_id if not first else None}
                if first:
                    self.cache.put(key, res, {"run_id": self.run_id, "experiment_id": self.experiment_id, "sample_id": q["sample_id"]})
            images = [p for p in parts if not isinstance(p, str)]
            rec = self._record(q, images, res, roles=roles)
            rec["candidates"] = {"generator": self.generator["id"], "generator_name": self.generator["name"],
                                 "condition": self.condition, "knowledge": self.cfg["knowledge"],
                                 "reference_selection": self.cfg["reference_selection"],
                                 "top_k": int(self.cfg["top_k"]), "types": [s["type_id"] for s in shown], "shown": shown,
                                 "protocol": "candidate-assisted open recognition (answers outside the candidates allowed)"}
            rec["inference_cache"] = {"key": key, **cache}
            rec["vlm_call"] = not cache["hit"]
            out.append(rec)
        return out
