"""Local backend: Qwen3.5-9B (multimodal) via PyTorch + Transformers, loaded once from a local path.

Verified against transformers 5.x sources:
  * model_type `qwen3_5` -> `Qwen3_5ForConditionalGeneration` through AutoModelForImageTextToText
    (AutoModelForCausalLM would load the text-only `Qwen3_5ForCausalLM` - never used here);
  * processor `Qwen3VLProcessor` (image processor `Qwen2VLImageProcessor`), several images per message;
  * `enable_thinking` is a chat-template variable (not a model argument): it is passed only if the
    checkpoint's chat template references it, and the effective state is read back from the rendered
    prompt and recorded.
  * thinking on: the generated ids are split at the last `</think>` token (by id, so it works whether or not the
    tokenizer treats the tag as special); `raw_response` is the answer after it, the thought goes to
    extra["reasoning"] / reasoning_tokens. A thought that never closes (token limit) gives an empty answer - its
    text is never scored as an answer;
  * sampling (do_sample): every call is seeded from generation.seed and its own input (text + pixels), so a
    sampled output does not depend on sample order, batch neighbours (use batch_size 1) or resume.
Heavy imports (torch, transformers) are lazy so the API / mock backends never need them.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from pathlib import Path

from ..common import sha256_file
from .base import BaseVLMClient, PreparedImage, VLMResult

_DTYPES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16", "half": "float16",
           "float32": "float32", "fp32": "float32", "auto": "auto"}


class LocalModelError(RuntimeError):
    pass


SAMPLING_KEYS = ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
SEED_POLICY = "per_input_v1"


def split_thinking(ids: list[int], think_end: int | None, thinking_on: bool | None) -> tuple[list[int], list[int] | None, bool | None]:
    """-> (answer ids, thought ids or None, thought closed). Thinking off: unchanged (ids, None, None)."""
    if thinking_on is False:
        return ids, None, None
    if think_end is not None and think_end in ids:
        k = len(ids) - 1 - ids[::-1].index(think_end)
        return ids[k + 1:], ids[:k + 1], True
    if thinking_on:
        return [], ids, False                     # the thought never ended: there is no answer
    return ids, None, None


def input_seed(base: int, parts: list) -> int:
    """Deterministic per-input sampling seed (independent of sample order, batching and resume)."""
    h = hashlib.sha256(str(int(base)).encode())
    for p in parts:
        if isinstance(p, PreparedImage):
            h.update(b"img:" + (p.png_bytes or p.image.convert("RGB").tobytes()))
        else:
            h.update(b"txt:" + str(p).encode("utf-8"))
    return int(h.hexdigest()[:8], 16) % (2 ** 31)


def decoding_warnings(model_cfg: dict, gen_cfg: dict) -> list[str]:
    w = []
    do_sample = bool(gen_cfg.get("do_sample", False))
    if model_cfg.get("enable_thinking") and not do_sample:
        w.append("enable_thinking with greedy decoding: the vendor advises sampling in thinking mode (endless repetition risk); "
                 "use configs/decoding/thinking_local_qwen.yaml")
    if do_sample and int(gen_cfg.get("batch_size", 1)) > 1:
        w.append("do_sample with batch_size > 1: a sampled output then depends on its batch neighbours; use batch_size 1")
    if model_cfg.get("enable_thinking") and int(gen_cfg.get("max_new_tokens", 512)) < 2048:
        w.append(f"enable_thinking with max_new_tokens={gen_cfg.get('max_new_tokens', 512)}: most thoughts will be cut off "
                 f"(no answer); use >= 8192")
    return w


def torchvision_install_hint() -> str:
    """Exact install command for a torchvision that matches the installed torch (pip wheels) - never upgrades torch."""
    try:
        import torch
        ver = torch.__version__
    except ImportError:
        return "install torch first (requirements-local.txt)"
    base, _, tag = ver.partition("+")
    if tag.startswith("cu") or tag == "cpu":
        return f'pip install "torch=={base}" torchvision --index-url https://download.pytorch.org/whl/{tag}'
    return (f'pip install "torch=={base}" torchvision   (or, in a conda env: conda install torchvision -c pytorch -c nvidia, '
            f'matching torch {ver})')


TESTED_TRANSFORMERS = (5, 24, 1)       # version the local backend was verified with (requirements-local.txt)


def _version_tuple(v: str | None) -> tuple:
    import re
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3]) if v else ()


def runtime_versions() -> dict:
    """Library versions that can change generated text; part of the local-backend fingerprint."""
    from importlib import metadata
    out = {}
    for n in ("transformers", "torch", "accelerate"):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def version_warning() -> str | None:
    v = runtime_versions().get("transformers")
    if v and _version_tuple(v) < TESTED_TRANSFORMERS:
        return (f"transformers {v} is older than the tested {'.'.join(map(str, TESTED_TRANSFORMERS))} (requirements-local.txt); "
                f"outputs can differ between library versions - run all formal experiments in ONE environment")
    return None


def require_torchvision() -> None:
    import importlib.util
    if importlib.util.find_spec("torchvision") is None:
        raise LocalModelError("torchvision is not installed, but the Qwen3.5 processor needs it (Qwen3VLVideoProcessor). "
                              f"Install a build matching your torch: {torchvision_install_hint()}")


def _jsonable(v):
    """SizeDict and similar config objects -> plain dict / str for metadata JSON."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    try:
        return {k: x for k, x in dict(v).items() if x is not None}
    except (TypeError, ValueError):
        return str(v)


def inspect_checkpoint(model_path: Path) -> dict:
    """Read config.json and fail early (clear message) for a missing / wrong / text-only checkpoint."""
    if not model_path.exists():
        raise LocalModelError(f"model_path does not exist: {model_path}  (set model.model_path in the server config, "
                              f"--model-path, or SURGIR_MODEL_PATH)")
    cfg_file = model_path / "config.json"
    if not cfg_file.is_file():
        raise LocalModelError(f"no config.json in {model_path} - point model_path at the downloaded Qwen3.5-9B folder")
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    archs = cfg.get("architectures") or []
    info = {"model_type": cfg.get("model_type"), "architectures": archs, "has_vision_config": "vision_config" in cfg,
            "config_transformers_version": cfg.get("transformers_version"), "config_sha256": sha256_file(cfg_file)}
    if cfg.get("model_type") != "qwen3_5" or not info["has_vision_config"]:
        raise LocalModelError(f"{model_path} is not a multimodal Qwen3.5 checkpoint (model_type={cfg.get('model_type')}, "
                              f"architectures={archs}, vision_config={'yes' if info['has_vision_config'] else 'no'}). "
                              f"A text-only checkpoint cannot be used for E1.")
    for fname in ("model.safetensors.index.json", "model.safetensors"):
        if (model_path / fname).is_file():
            info["weights_index"] = fname
            info["weights_index_sha256"] = sha256_file(model_path / fname) if fname.endswith(".json") else None
            break
    shards = sorted(model_path.glob("*.safetensors"))
    info["weight_shards"] = [{"file": s.name, "bytes": s.stat().st_size} for s in shards]
    if not shards:
        raise LocalModelError(f"no *.safetensors weights found in {model_path}")
    if not any((model_path / f).is_file() for f in ("preprocessor_config.json", "processor_config.json")):
        raise LocalModelError(f"no preprocessor/processor config in {model_path} - the multimodal processor cannot be built")
    m = re.search(r"snapshots/([0-9a-f]{40})", model_path.resolve().as_posix())
    info["hf_snapshot_commit"] = m.group(1) if m else None
    gfile = model_path / "generation_config.json"                  # the vendor's recommended sampling defaults
    if gfile.is_file():
        try:
            gc = json.loads(gfile.read_text(encoding="utf-8"))
        except ValueError:
            gc = {}
        info["generation_config_sha256"] = sha256_file(gfile)
        info["generation_defaults"] = {k: gc.get(k) for k in SAMPLING_KEYS}
    else:
        info["generation_config_sha256"], info["generation_defaults"] = None, None
    return info


class LocalQwenClient(BaseVLMClient):
    backend = "local"

    def __init__(self, model_cfg: dict, gen_cfg: dict):
        super().__init__(model_cfg, gen_cfg)
        self.model = None
        self.processor = None
        self.ckpt: dict = {}
        self.thinking: dict = {}
        self.runtime: dict = {}
        self._think_end: int | None = None

    # ------------------------------------------------------------------ loading (once)
    def load(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:
            raise LocalModelError(f"local backend needs torch + transformers (pip install -r requirements-local.txt): {e}") from e
        from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
        if "qwen3_5" not in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
            raise LocalModelError(f"transformers {transformers.__version__} has no multimodal Qwen3.5 support - "
                                  f"install a version listed in requirements-local.txt")
        require_torchvision()
        w = version_warning()
        if w:
            import logging
            logging.getLogger("surgir_bench").warning(w)
            print(f"WARNING: {w}", flush=True)
        mc = self.model_cfg
        path = Path(str(mc.get("model_path") or ""))
        if not str(mc.get("model_path") or "").strip() or str(mc.get("model_path")).startswith("/path/to"):
            raise LocalModelError("model.model_path is a placeholder - set it in configs/*.server.yaml or pass --model-path")
        self.ckpt = inspect_checkpoint(path)
        seed = int(self.gen_cfg.get("seed", 42))
        torch.manual_seed(seed)
        dtype_name = _DTYPES.get(str(mc.get("torch_dtype", "bfloat16")).lower())
        if dtype_name is None:
            raise LocalModelError(f"unsupported torch_dtype {mc.get('torch_dtype')}")
        dtype = "auto" if dtype_name == "auto" else getattr(torch, dtype_name)
        device = mc.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise LocalModelError("device=cuda requested but torch.cuda.is_available() is False (check the CUDA build of torch / drivers)")
        load_kw = {"dtype": dtype, "local_files_only": bool(mc.get("local_files_only", True))}
        if mc.get("attn_implementation"):
            load_kw["attn_implementation"] = mc["attn_implementation"]
        device_map = mc.get("device_map")
        if device_map:
            load_kw["device_map"] = device_map
        proc_kw = {"local_files_only": bool(mc.get("local_files_only", True))}
        for k in ("min_pixels", "max_pixels"):
            if mc.get(f"processor_{k}"):
                proc_kw[k] = int(mc[f"processor_{k}"])
        t0 = time.perf_counter()
        try:
            self.processor = AutoProcessor.from_pretrained(str(path), **proc_kw)
            self.model = AutoModelForImageTextToText.from_pretrained(str(path), **load_kw)
        except torch.cuda.OutOfMemoryError as e:
            raise LocalModelError(f"CUDA out of memory while loading the model ({e}). Use a larger GPU, "
                                  f"torch_dtype bfloat16, or device_map auto across GPUs.") from e
        except OSError as e:
            raise LocalModelError(f"could not load model/processor from {path} with local_files_only="
                                  f"{load_kw['local_files_only']}: {e}") from e
        except ImportError as e:
            raise LocalModelError(f"missing dependency while building the Qwen3.5 processor / model: {e}. "
                                  f"torchvision: {torchvision_install_hint()}") from e
        cls = type(self.model).__name__
        if cls != "Qwen3_5ForConditionalGeneration":
            raise LocalModelError(f"loaded {cls}, expected Qwen3_5ForConditionalGeneration (multimodal)")
        if not device_map:
            self.model.to(device)
        self.model.eval()
        tok = self.processor.tokenizer
        tok.padding_side = "left"                       # required for batched generation
        te = tok.convert_tokens_to_ids("</think>")
        self._think_end = te if isinstance(te, int) and te != tok.unk_token_id else None
        for w in decoding_warnings(mc, self.gen_cfg):
            import logging
            logging.getLogger("surgir_bench").warning(w)
            print(f"WARNING: {w}", flush=True)
        self.runtime = {"model_class": cls, "processor_class": type(self.processor).__name__,
                        "image_processor_class": type(self.processor.image_processor).__name__,
                        "image_processor_size": _jsonable(getattr(self.processor.image_processor, "size", None)),
                        "patch_size": getattr(self.processor.image_processor, "patch_size", None),
                        "merge_size": getattr(self.processor.image_processor, "merge_size", None),
                        "dtype": str(next(self.model.parameters()).dtype), "device": str(self.model.device),
                        "hf_device_map": {k: str(v) for k, v in (getattr(self.model, "hf_device_map", None) or {}).items()} or None,
                        "load_seconds": round(time.perf_counter() - t0, 1)}
        self._resolve_thinking()

    def _resolve_thinking(self) -> None:
        want = bool(self.model_cfg.get("enable_thinking", False))
        template = getattr(self.processor, "chat_template", None) or getattr(self.processor.tokenizer, "chat_template", None) or ""
        supported = "enable_thinking" in template
        probe = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
        kw = {"enable_thinking": want} if supported else {}
        rendered = self.processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, **kw)
        tail = rendered[-80:]
        if re.search(r"<think>\s*</think>\s*$", rendered):
            effective = False
        elif re.search(r"<think>\s*$", rendered):
            effective = True
        elif "<think>" not in template:
            effective = False                     # template has no thinking mechanism at all
        else:
            effective = None                      # cannot be determined from the rendered prompt
        self.thinking = {"requested": want, "template_supports_enable_thinking": supported,
                         "effective": effective, "generation_prompt_tail": tail}
        self._template_kwargs = kw

    # ------------------------------------------------------------------ inference
    def _messages(self, parts: list) -> list[dict]:
        content = [{"type": "image", "image": p.image} if isinstance(p, PreparedImage) else {"type": "text", "text": p}
                   for p in parts]
        return [{"role": "user", "content": content}]

    def _generation_config(self):
        g = copy.deepcopy(self.model.generation_config)
        gc = self.gen_cfg
        g.max_new_tokens = int(gc.get("max_new_tokens", 512))
        g.do_sample = bool(gc.get("do_sample", False))
        if g.do_sample:
            for k in ("temperature", "top_p", "top_k"):
                if gc.get(k) is not None:
                    setattr(g, k, gc[k])
        else:                                   # greedy: unset sampling knobs from the checkpoint defaults
            g.temperature, g.top_p, g.top_k = None, None, None
        if gc.get("repetition_penalty") is not None:
            g.repetition_penalty = gc["repetition_penalty"]
        return g

    def effective_generation_config(self) -> dict:
        if self.model is None:
            return {}
        g = self._generation_config()
        return {k: getattr(g, k, None) for k in ("max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "min_p",
                                                    "repetition_penalty", "num_beams")} | \
            ({"seed_policy": SEED_POLICY, "seed": int(self.gen_cfg.get("seed", 42))} if g.do_sample else {})

    def predict_parts(self, parts: list) -> VLMResult:
        return self.predict_parts_batch([parts])[0]

    def predict_parts_batch(self, batch: list[list]) -> list[VLMResult]:
        import torch
        self.load()
        convs = [self._messages(parts) for parts in batch]
        t0 = time.perf_counter()
        try:
            extra = {"processor_kwargs": {"padding": True}} if len(convs) > 1 else {}       # only when batching
            inputs = self.processor.apply_chat_template(
                convs if len(convs) > 1 else convs[0], tokenize=True, add_generation_prompt=True, return_dict=True,
                return_tensors="pt", **extra, **self._template_kwargs)
            inputs = inputs.to(self.model.device)
            gcfg = self._generation_config()
            seed = None
            if gcfg.do_sample:                          # seeded from the input(s), not from the position in the run
                seed = input_seed(int(self.gen_cfg.get("seed", 42)), [x for parts in batch for x in parts])
                torch.manual_seed(seed)
            with torch.inference_mode():
                out = self.model.generate(**inputs, generation_config=gcfg)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            return [VLMResult(raw_response=None, status="inference_error", error=f"CUDA OOM: {e}", error_type="OutOfMemory")
                    for _ in batch]
        except Exception as e:  # noqa: BLE001 - recorded per sample, never hidden
            return [VLMResult(raw_response=None, status="inference_error", error=f"{type(e).__name__}: {e}",
                              error_type=type(e).__name__) for _ in batch]
        latency = (time.perf_counter() - t0) * 1000.0 / len(batch)
        n_in = inputs["input_ids"].shape[1]
        gen = out[:, n_in:]
        dec = lambda x: self.processor.tokenizer.decode(x, skip_special_tokens=True, clean_up_tokenization_spaces=False)  # noqa: E731
        texts = self.processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pad_id = self.processor.tokenizer.pad_token_id
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
        grid = inputs.get("image_grid_thw")
        patch = self.runtime.get("patch_size") or 16
        res = []
        limit = int(self.gen_cfg.get("max_new_tokens", 512))
        n_imgs = [sum(isinstance(x, PreparedImage) for x in parts) for parts in batch]
        offset = 0
        for i, text in enumerate(texts):
            ids = gen[i].tolist()
            n_out = sum(1 for t in ids if t != pad_id and t not in eos_ids)
            answer_ids, thought_ids, closed = split_thinking(ids, self._think_end, self.thinking.get("effective"))
            reasoning, n_reason = None, None
            if thought_ids is not None:
                text = dec(answer_ids)
                reasoning = dec(thought_ids)
                n_reason = sum(1 for t in thought_ids if t != pad_id and t not in eos_ids)
            mask = inputs["attention_mask"][i]
            sizes = None
            if grid is not None:
                rows = grid[offset: offset + n_imgs[i]].tolist()
                sizes = [[int(w) * patch, int(h) * patch] for _, h, w in rows]      # [width, height] seen by the vision tower
            offset += n_imgs[i]
            extra = {"finish_reason": "stop" if eos_ids & set(ids) or n_out < limit else "length",
                     "thinking_effective": self.thinking.get("effective"),
                     "contains_think_tag": "<think>" in text or "</think>" in text}
            if thought_ids is not None:
                extra.update({"thought_closed": closed, "reasoning": reasoning})
            if seed is not None:
                extra["sampling_seed"] = seed
            res.append(VLMResult(raw_response=text, latency_ms=latency, input_tokens=int(mask.sum()), output_tokens=n_out,
                                 reasoning_tokens=n_reason,
                                 model_version=self.ckpt.get("hf_snapshot_commit") or self.ckpt.get("config_sha256", "")[:12],
                                 model_input_resolution=sizes, extra=extra))
        return res

    # ------------------------------------------------------------------ provenance
    def describe(self) -> dict:
        mc = self.model_cfg
        return {"backend": self.backend, "name": self.name, "model_path": str(mc.get("model_path")),
                "device": mc.get("device"), "device_map": mc.get("device_map"), "torch_dtype": mc.get("torch_dtype"),
                "local_files_only": bool(mc.get("local_files_only", True)), "attn_implementation": mc.get("attn_implementation"),
                "checkpoint": self.ckpt, "runtime": self.runtime, "thinking": self.thinking,
                "effective_generation_config": self.effective_generation_config()}

    def fingerprint(self) -> dict:
        mc = self.model_cfg
        if not self.ckpt:
            self.ckpt = inspect_checkpoint(Path(str(mc.get("model_path") or "")))     # cheap: config files only
        return {"backend": self.backend, "name": self.name,
                "checkpoint": {k: self.ckpt.get(k) for k in ("config_sha256", "weights_index_sha256", "hf_snapshot_commit")},
                "torch_dtype": mc.get("torch_dtype"), "enable_thinking": bool(mc.get("enable_thinking", False)),
                "processor_min_pixels": mc.get("processor_min_pixels"), "processor_max_pixels": mc.get("processor_max_pixels"),
                # different library versions can change greedy outputs (observed: 3/30 dev samples) -> never mix them in one run
                "runtime_versions": runtime_versions(),
                # sampled runs also depend on the checkpoint's sampling defaults and the seeding scheme (greedy fingerprints unchanged)
                **({"generation_config_sha256": self.ckpt.get("generation_config_sha256"), "seed_policy": SEED_POLICY}
                   if self.gen_cfg.get("do_sample") else {})}
