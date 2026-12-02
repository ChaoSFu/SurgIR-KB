"""E4-New inference method (phase 2): candidate-assisted recognition over a frozen candidate generator.

One VLM call per sample: the anonymised query images (Image 1 top view, Image 2 side view), the top-K candidate types
of a frozen generator (retrieval/candidates_p2_dev_v2, scripts/freeze_candidates_p2.py) in its ranking order, and the
open-ended E1 task (prompts/e4new_candidates_v1.yaml). The conditions change only the candidate knowledge:
  names             A  canonical name, verified aliases, family
  names_text        B  + the documented visual features of KB v1 (the R13 attribute inventory)
  names_text_image  C  + one fixed whole-instrument catalogue image per candidate (FineG representative rank 0)
Model, query images, output format, candidate order and decoding stay identical. No ADR observations, no evidence
scores, no second call. The task is open-ended: the model may answer outside the candidates (candidate-assisted open
recognition, not closed-set). Inference never reads ground truth.

Inference cache: a response is stored under the hash of everything the model receives (model and generation
fingerprint, every text segment, the pixels of every image). A later request with exactly the same input reuses it
instead of a new call (byte-identical duplicate image pairs, unchanged candidate lists under another generator).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..common import load_yaml, read_json, utc_now, write_json
from ..models.base import PreparedImage, VLMResult, prepare_image
from .zero_shot import ZeroShotMethod

KNOWLEDGE = {"names": "A", "names_text": "B", "names_text_image": "C"}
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

    def put(self, key: str, res: VLMResult, meta: dict) -> None:
        if self.root is None or res.status != "success":
            return
        write_json(self._path(key), {"key": key, "created_at": utc_now(), **meta, "result": res.to_dict()})


class CandidateRecMethod(ZeroShotMethod):
    method_id = "candidate_rec"

    def __init__(self, client, prompt_path: Path, prompt_version: str, prompt_sha256: str, input_mode: str, dataset_root: Path,
                 image_cfg: dict, experiment_id: str, run_id: str, cr_cfg: dict, candidates: dict[str, list[str]], generator: dict,
                 kb_types: dict[str, dict], kb_manifest: dict, fineg_root: Path, cache_root: Path | None):
        if input_mode != "dual_view":
            raise NotImplementedError("E4-New is implemented for dual_view input")
        self.tpl = load_yaml(prompt_path)
        super().__init__(client, "", prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id)
        self.cfg = {"knowledge": "names", "top_k": 5, "reference_max_side": 512, **(cr_cfg or {})}
        if self.cfg["knowledge"] not in KNOWLEDGE:
            raise ValueError(f"candidate_rec.knowledge must be one of {sorted(KNOWLEDGE)}")
        if int(self.cfg["top_k"]) < 1:
            raise ValueError("candidate_rec.top_k must be >= 1")
        self.candidates, self.generator, self.kb, self.kb_manifest = candidates, generator, kb_types, kb_manifest
        self.fineg_root, self.cache = fineg_root, InferenceCache(cache_root)
        self._ref_cache: dict[str, PreparedImage] = {}

    def fingerprint_params(self) -> dict:
        return {"generator": self.generator["id"], "generator_name": self.generator["name"], "candidates_sha256": self.generator["sha256"],
                "candidate_kb": self.kb_manifest["content_hash"], "condition": KNOWLEDGE[self.cfg["knowledge"]],
                **{k: self.cfg[k] for k in ("knowledge", "top_k", "reference_max_side")}}

    def _ref_image(self, rel: str) -> PreparedImage:
        if rel not in self._ref_cache:
            self._ref_cache[rel] = prepare_image(self.fineg_root / rel, max_side=self.cfg["reference_max_side"],
                                                 encode_png=self.client.needs_png_bytes())
        return self._ref_cache[rel]

    def candidate_list(self, sample_id: str) -> list[str]:
        if sample_id not in self.candidates:
            raise KeyError(f"no frozen candidates for {sample_id} (generator {self.generator['id']})")
        return self.candidates[sample_id][: int(self.cfg["top_k"])]

    def build_parts(self, q: dict) -> tuple[list, list[dict], list[dict]]:
        t, kn = self.tpl, self.cfg["knowledge"]
        q_imgs = self.build_images(q)
        parts = [f"{t['intro']}\n\n{t['query_intro']}\n{t['query_image_labels'][0]}", q_imgs[0], t["query_image_labels"][1], q_imgs[1],
                 t["candidates_intro"]]
        roles = [{"view": "topCam"}, {"view": "sideView"}]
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
            if kn == "names_text_image" and k.get("reference"):
                parts.append(line + t["image_label"])
                parts.append(self._ref_image(k["reference"]["file"]))
                roles.append({"view": "reference", "type_id": tid, "image_id": k["reference"]["image_id"]})
                info["reference"] = k["reference"]["image_id"]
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
                                 "condition": KNOWLEDGE[self.cfg["knowledge"]], "knowledge": self.cfg["knowledge"],
                                 "top_k": int(self.cfg["top_k"]), "types": [s["type_id"] for s in shown], "shown": shown,
                                 "protocol": "candidate-assisted open recognition (answers outside the candidates allowed)"}
            rec["inference_cache"] = {"key": key, **cache}
            rec["vlm_call"] = not cache["hit"]
            out.append(rec)
        return out
