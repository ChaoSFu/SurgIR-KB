"""G2D decoding adapter: trie-constrained beam-search re-generation on the local Qwen3.5 backend (B17, stage 3 of the
G2D label projection). LocalQwenClient is not changed - this class only reuses a loaded client (its model, processor,
chat template with thinking off, greedy generation config) - so SurgIR inference stays byte-identical.

Official reference: github.com/Harzva/G2D @ 74a6e9a4, qwen3vl/v5_adaptive_eval_qwen35.py trie_fallback():
  * the same request (images + prompt) is re-generated with model.generate(do_sample=False, num_beams=5,
    max_new_tokens=50, prefix_allowed_tokens_fn=...);
  * the trie holds tokenizer.encode(label, add_special_tokens=False) of every valid label; a completed label forces EOS,
    the EOS id is <|im_end|> when the tokenizer has it (else tokenizer.eos_token_id);
  * the generated ids are decoded with skip_special_tokens=True and stripped.
transformers PrefixConstrainedLogitsProcessor masks every token outside the returned list at every beam step, so each
finished beam is a label of the trie (or was cut by max_new_tokens, recorded as complete_label = None).
"""
from __future__ import annotations

import time

from ..methods.g2d import TokenTrie, build_trie, prefix_allowed_tokens

ADAPTER_VERSION = "g2d_trie_decoder_v1"


class TrieConstrainedDecoder:
    def __init__(self, client, num_beams: int = 5, max_new_tokens: int = 50):
        self.client, self.num_beams, self.max_new_tokens = client, int(num_beams), int(max_new_tokens)

    @property
    def tokenizer(self):
        self.client.load()
        return self.client.processor.tokenizer

    def eos_id(self) -> int:
        tok = self.tokenizer
        eos = tok.eos_token_id
        try:
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end != tok.unk_token_id:
                eos = im_end
        except Exception:  # noqa: BLE001 - official: keep tokenizer.eos_token_id
            pass
        return eos

    def encode(self, s: str) -> list[int]:
        return self.tokenizer.encode(s, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def describe(self) -> dict:
        return {"adapter": ADAPTER_VERSION, "num_beams": self.num_beams, "max_new_tokens": self.max_new_tokens, "do_sample": False,
                "eos_id": self.eos_id(), "eos_token": self.tokenizer.convert_ids_to_tokens(self.eos_id()),
                "trie_encoding": "tokenizer.encode(label, add_special_tokens=False), no leading space (official)"}

    def generate(self, parts: list, names: list[str]) -> tuple[str | None, dict]:
        """-> (decoded label text or None on an inference error, info)."""
        import torch
        c = self.client
        c.load()
        trie, enc = build_trie(names, self.encode)
        eos = self.eos_id()
        t0 = time.perf_counter()
        if len(enc) != len(names):                        # a label the tokenizer cannot encode could never be generated
            return None, {"status": "inference_error", "error": f"labels without tokens: {[n for n in names if n not in enc]}", "latency_ms": 0.0}
        try:
            inputs = c.processor.apply_chat_template(c._messages(parts), tokenize=True, add_generation_prompt=True, return_dict=True,
                                                     return_tensors="pt", **c._template_kwargs).to(c.model.device)
            n_in = inputs["input_ids"].shape[1]
            g = c._generation_config()                  # greedy knobs from the client, sampling knobs unset
            g.max_new_tokens, g.num_beams, g.do_sample, g.num_return_sequences = self.max_new_tokens, self.num_beams, False, 1
            with torch.inference_mode():
                out = c.model.generate(**inputs, generation_config=g, prefix_allowed_tokens_fn=prefix_allowed_tokens(trie, n_in, eos))
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            return None, {"status": "inference_error", "error": f"CUDA OOM: {e}", "latency_ms": (time.perf_counter() - t0) * 1000.0}
        except Exception as e:  # noqa: BLE001 - recorded per sample, never hidden
            return None, {"status": "inference_error", "error": f"{type(e).__name__}: {e}", "latency_ms": (time.perf_counter() - t0) * 1000.0}
        ids = out[0, n_in:].tolist()
        label_ids = ids[: ids.index(eos)] if eos in ids else ids
        text = self.decode(ids).strip()
        return text, {"status": "success", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "input_tokens": int(n_in),
                      "generated_tokens": len(label_ids), "ended_with_eos": eos in ids, "complete_label": trie.is_complete(label_ids),
                      "num_beams": self.num_beams, "max_new_tokens": self.max_new_tokens}


def check_constraint(trie: TokenTrie, ids: list[int], eos: int) -> bool:
    """True when every generated token was allowed by the trie (test helper)."""
    for i in range(len(ids)):
        prefix = ids[:i]
        allowed = [eos] if trie.is_complete(prefix) is not None else (trie.get_valid_tokens(prefix) or [eos])
        if ids[i] not in allowed:
            return False
        if ids[i] == eos:
            return True
    return True
