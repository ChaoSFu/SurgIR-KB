"""E1 inference method: VLM zero-shot (no RAG, no candidate list, no few-shot, no external knowledge).

Inputs per sample: the anonymised images of the configured input mode + the fixed prompt text.
Input modes: dual_view (implemented; Image 1 = topCam, Image 2 = sideView), top_only / side_only
(reserved: they need a single-view prompt variant, configured as experiment.prompts.<mode>).
Later methods (text RAG, FineG-RAG, AD-VRAG) subclass this and change only `build_prompt` /
`build_images`; data, clients, parsing and evaluation stay identical.

Optional input-hash cache (`experiment.inference_cache`, off by default): a response is stored under the hash of
everything the model receives (model fingerprint, output-relevant generation settings, both images' pixels and the prompt
text; candidate_rec.input_key). Identical inputs - duplicate image pairs, or an earlier run of exactly the same request -
are sent once, also when runs sharing the cache run at the same time; the request itself is unchanged. Without the
setting E1 behaves exactly as before.
"""
from __future__ import annotations

from pathlib import Path

from ..common import utc_now
from ..models.base import BaseVLMClient, prepare_image
from .parsing import parse_response

INPUT_MODES = {"dual_view": ("topCam", "sideView"), "top_only": ("topCam",), "side_only": ("sideView",),
               "single_view": ("image",)}           # single_view: one image of an external single-image benchmark (HOSPI)
SINGLE_VIEW_CAPABLE = ("dual_view", "top_only", "single_view")


def query_parts(head: str, labels: list[str], images: list) -> list:
    """[head + newline + label 1, image 1, label 2, image 2, ...]: the query block of E3 / E4-New for any number of
    views (for two views exactly the original dual-view sequence)."""
    if len(labels) != len(images):
        raise ValueError(f"{len(images)} query images but {len(labels)} image labels in the prompt template")
    out = [f"{head}\n{labels[0]}", images[0]]
    for lab, im in zip(labels[1:], images[1:]):
        out += [lab, im]
    return out


def check_single_view_texts(input_mode: str, *texts: str) -> None:
    """A single-view input mode needs prompt texts written for one image (no reference to a second image)."""
    if input_mode != "dual_view":
        bad = [t[:60] for t in texts if "Image 2" in t or "two images" in t]
        if bad:
            raise NotImplementedError(f"input_mode={input_mode} needs single-view prompt variants; dual-view text found: {bad}")


class ZeroShotMethod:
    method_id = "vlm_zero_shot"

    def __init__(self, client: BaseVLMClient, prompt_text: str, prompt_version: str, prompt_sha256: str,
                 input_mode: str, dataset_root: Path, image_cfg: dict, experiment_id: str, run_id: str,
                 cache_root: Path | None = None):
        if input_mode not in INPUT_MODES:
            raise ValueError(f"unknown input_mode {input_mode} ({sorted(INPUT_MODES)})")
        if input_mode != "dual_view" and "Image 2" in prompt_text:
            raise NotImplementedError(f"input_mode={input_mode} needs a single-view prompt variant; only dual_view is part of E1")
        self.client, self.prompt, self.prompt_version, self.prompt_sha256 = client, prompt_text, prompt_version, prompt_sha256
        self.input_mode, self.dataset_root, self.image_cfg = input_mode, dataset_root, image_cfg or {}
        self.experiment_id, self.run_id = experiment_id, run_id
        self.cache_root = cache_root

    def build_prompt(self, q: dict) -> str:
        return self.prompt                       # identical for every sample; nothing sample-specific

    def build_images(self, q: dict):
        by_view = {im["view"]: im for im in q["images"]}
        out = []
        for v in INPUT_MODES[self.input_mode]:
            out.append(prepare_image(self.dataset_root / by_view[v]["path"], max_side=self.image_cfg.get("max_side"),
                                     max_pixels=self.image_cfg.get("max_pixels"), encode_png=self.client.needs_png_bytes()))
        return out

    def run_batch(self, qs: list[dict]) -> list[dict]:
        prepared = []
        for q in qs:
            try:
                prepared.append((self.build_images(q), self.build_prompt(q)))
            except Exception as e:  # noqa: BLE001 - unreadable image -> recorded, not hidden
                prepared.append(e)
        if self.cache_root is not None:
            return self._run_cached(qs, prepared)
        todo = [p for p in prepared if not isinstance(p, Exception)]
        results = iter(self.client.predict_batch(todo) if todo else [])
        out = []
        for q, p in zip(qs, prepared):
            if isinstance(p, Exception):
                out.append(self._record(q, None, None, error=f"image preparation failed: {type(p).__name__}: {p}"))
            else:
                out.append(self._record(q, p[0], next(results)))
        return out

    def _run_cached(self, qs: list[dict], prepared: list) -> list[dict]:
        from .candidate_rec import InferenceCache, input_key
        cache = InferenceCache(Path(self.cache_root))
        keys = [None if isinstance(p, Exception) else input_key(self.client, [*p[0], p[1]]) for p in prepared]
        with cache.locked(k for k in keys if k is not None):
            return self._answer_cached(qs, prepared, keys, cache)

    def _answer_cached(self, qs: list[dict], prepared: list, keys: list, cache) -> list[dict]:
        from ..models.base import VLMResult
        stored, order, todo = {}, {}, []
        for p, key in zip(prepared, keys):
            if key is None or key in stored or key in order:
                continue
            hit = cache.get(key)
            if hit is not None:
                stored[key] = hit
            else:
                order[key] = len(todo)
                todo.append(p)
        fresh = self.client.predict_batch(todo) if todo else []
        out, sent = [], set()
        for q, p, key in zip(qs, prepared, keys):
            if key is None:
                out.append(self._record(q, None, None, error=f"image preparation failed: {type(p).__name__}: {p}"))
                continue
            if key in stored:
                res = VLMResult(**stored[key]["result"])
                info = {"hit": True, "source_run": stored[key].get("run_id"), "source_sample": stored[key].get("sample_id")}
            else:
                res = fresh[order[key]]
                first = key not in sent
                sent.add(key)
                info = {"hit": not first, "source_run": self.run_id if not first else None}
                if first:
                    cache.put(key, res, {"run_id": self.run_id, "experiment_id": self.experiment_id, "sample_id": q["sample_id"]})
            rec = self._record(q, p[0], res)
            rec["inference_cache"] = {"key": key, **info}
            rec["vlm_call"] = not info["hit"]
            out.append(rec)
        return out

    def fingerprint_params(self) -> dict:
        """Method-specific settings that change model inputs (empty for E1 zero-shot)."""
        return {}

    def _record(self, q: dict, images, res, error: str | None = None, roles: list[dict] | None = None) -> dict:
        rec = {"sample_id": q["sample_id"], "experiment_id": self.experiment_id, "method": self.method_id,
               "input_mode": self.input_mode, "backend": self.client.backend, "model": self.client.name, "run_id": self.run_id,
               "prompt_version": self.prompt_version, "prompt_sha256": self.prompt_sha256, "timestamp": utc_now()}
        if res is None:
            rec.update(status="inference_error", error=error, error_type="ImagePreparation", prediction=None, raw_response=None,
                       parse=None, latency_ms=None, input_tokens=None, output_tokens=None, reasoning_tokens=None, cost_usd=None)
            return rec
        r = res.to_dict()
        rec.update({k: r[k] for k in ("raw_response", "error", "error_type", "latency_ms", "input_tokens", "output_tokens",
                                      "reasoning_tokens", "cost_usd", "model_version", "attempts", "model_input_resolution", "extra")})
        roles = roles or [{"view": v} for v in INPUT_MODES[self.input_mode]]
        rec["images_sent"] = [{**r, **im.describe()} for r, im in zip(roles, images)]
        if res.status != "success":
            rec.update(status="inference_error", prediction=None, parse=None)
            return rec
        parsed = parse_response(res.raw_response)
        rec["parse"] = {k: parsed[k] for k in ("parser_version", "status", "format_compliant", "thinking_stripped", "error")}
        rec["prediction"] = parsed["prediction"]
        rec["status"] = "success" if parsed["status"] in ("ok", "partial") else "parse_error"
        return rec
