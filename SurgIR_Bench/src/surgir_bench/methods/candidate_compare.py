"""Next Generation phase 1: small-set candidate comparison over the frozen R14 ranking (dev_v2 only, exploratory).

The frozen R14 ranking (generator B0 of retrieval/candidates_p2_dev_v2) is split into small comparison tasks so that a
wide candidate pool can be kept while the model compares only a few candidates at a time. Every candidate is shown
exactly as in condition A (canonical name, verified aliases, family, R14 order); no feature text, no reference images.
Modes (candidate_compare.mode), all fixed before any run (prompts/ng1_compare_v1.yaml):

  select         P2  one call: query images + R14 top 5 -> a candidate number or "Unknown". Candidate-restricted
                     diagnostic: the chosen type is rendered as the benchmark answer {"L1": family, "L2": canonical
                     name, "L3": "Unknown"} so that the standard scorer applies; "Unknown" is rendered as Unknown at every
                     level; an unusable answer is a parse error. The model's own responses are kept under `calls`.
  pairwise       P3  the 10 unordered pairs of the R14 top 5, one call each, the better-ranked candidate shown as A;
                     answers A / B / Neither / Uncertain. Aggregation: one point per decisive win (A or B); most points
                     wins, ties go to the better R14 rank; Neither / Uncertain / unusable answers give no evidence; no
                     decisive answer at all keeps the R14 top 1. On a fixed diagnostic subset of unique image pairs (the
                     SWAP_SUBSET pairs with the smallest sha256("ng1_swap_v1|<top sha>|<side sha>"), no ground truth)
                     every pair is asked again in swapped order: consistency only, never aggregated. Rendered like P2.
  setwise        P4  R14 top 20 split by rank into 4 groups of 5 (1-5, 6-10, 11-15, 16-20); each group is a select call
                     (group 1 has exactly the P2 input). The usable group winners (not "Unknown") form the final set in
                     R14 order (at most 4), answered with the unchanged open recognition prompt (e4new_candidates_v1,
                     names). No group winner at all -> the R14 top 5, i.e. the P0 input.
  setwise_prior  P5  the P4 group calls (identical inputs, served by the input cache) + the R14 top 1 kept as a
                     protected candidate (at most 5 in R14 order); otherwise identical to P4.

Every call goes through the input-hash cache of E4-New (identical inputs are sent once, across samples and runs).
Inference never reads ground truth. Test splits are refused by the runner.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
from pathlib import Path

from ..common import load_yaml
from ..models.base import VLMResult
from .candidate_rec import CandidateRecMethod, input_key
from .parsing import _balanced_objects, strip_thinking

MODES = {"select": "P2", "pairwise": "P3", "setwise": "P4", "setwise_prior": "P5"}
POOL = {"select": 5, "pairwise": 5, "setwise": 20, "setwise_prior": 20}
RENDERED = ("select", "pairwise")
GROUP_SIZE, N_GROUPS = 5, 4
SWAP_RULE, SWAP_SUBSET = "ng1_swap_v1", 20
UNKNOWN_ANSWER = json.dumps({"L1": "Unknown", "L2": "Unknown", "L3": "Unknown"})
PAIR_ANSWERS = {"a": "A", "b": "B", "neither": "Neither", "uncertain": "Uncertain"}
_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*(.*?)\s*```\s*$", re.S)


class CallFailed(Exception):
    def __init__(self, res: VLMResult):
        super().__init__(res.error)
        self.res = res


def _field(text: str | None, key: str):
    """The value of `key` in the first JSON object of the response that has it (thinking stripped, fence allowed)."""
    if text is None:
        return None, "no response text"
    body, _ = strip_thinking(text)
    fm = _FENCE.match(body)
    for c in [fm.group(1) if fm else body, *_balanced_objects(body)]:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).strip().lower() == key:
                    return v, None
    return None, f'no JSON object with a "{key}" key'


def parse_selection(text: str | None, n: int) -> dict:
    """-> {status: ok | unknown | invalid, choice: 1..n or None, error}."""
    v, err = _field(text, "candidate")
    if err:
        return {"status": "invalid", "choice": None, "error": err}
    i = None
    if isinstance(v, bool):
        pass
    elif isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        i = int(v)
    elif isinstance(v, str):
        s = v.strip().lower()
        if s in ("unknown", "none"):
            return {"status": "unknown", "choice": None, "error": None}
        m = re.fullmatch(r"(?:candidate\s*)?(\d+)", s)
        i = int(m.group(1)) if m else None
    if i is None:
        return {"status": "invalid", "choice": None, "error": f"unusable candidate value {v!r}"}
    if not 1 <= i <= n:
        return {"status": "invalid", "choice": None, "error": f"candidate {i} outside 1..{n}"}
    return {"status": "ok", "choice": i, "error": None}


def parse_pairwise(text: str | None) -> dict:
    """-> {status: ok | invalid, answer: A | B | Neither | Uncertain | None, error}."""
    v, err = _field(text, "answer")
    if err:
        return {"status": "invalid", "answer": None, "error": err}
    s = re.sub(r"^candidate\s+", "", v.strip().lower()) if isinstance(v, str) else None
    if s not in PAIR_ANSWERS:
        return {"status": "invalid", "answer": None, "error": f"unusable answer {v!r}"}
    return {"status": "ok", "answer": PAIR_ANSWERS[s], "error": None}


def _identity(answer: str | None, a: int, b: int):
    return {"A": a, "B": b}.get(answer, answer or "invalid")


def aggregate_pairwise(n: int, comparisons: list[dict]) -> dict:
    """comparisons: {i, j, answer} with candidate i shown as A (R14 indices, 0-based). -> the winner and diagnostics."""
    points, beats = [0] * n, set()
    for c in comparisons:
        w = _identity(c["answer"], c["i"], c["j"])
        if isinstance(w, int):
            loser = c["j"] if w == c["i"] else c["i"]
            points[w] += 1
            beats.add((w, loser))
    decisive = len(beats)
    cycles = sum(1 for x, y, z in itertools.combinations(range(n), 3)
                 if {(x, y), (y, z), (z, x)} <= beats or {(y, x), (z, y), (x, z)} <= beats)
    if not decisive:
        return {"winner": 0, "points": points, "decisive": 0, "prior_fallback": True, "tie_broken_by_rank": False, "cycles": 0}
    top = [k for k in range(n) if points[k] == max(points)]
    return {"winner": top[0], "points": points, "decisive": decisive, "prior_fallback": False, "tie_broken_by_rank": len(top) > 1,
            "cycles": cycles}


def pair_key(q: dict) -> tuple[str, str]:
    by = {im["view"]: im for im in q["images"]}
    return by["topCam"]["sha256"], by["sideView"]["sha256"]


def swap_subset(questions: list[dict], n: int = SWAP_SUBSET) -> list[tuple[str, str]]:
    """The fixed diagnostic subset of unique query image pairs (no ground truth): smallest sha256 of the rule + pair."""
    keys = sorted({pair_key(q) for q in questions}, key=lambda k: hashlib.sha256(f"{SWAP_RULE}|{k[0]}|{k[1]}".encode()).hexdigest())
    return keys[:n]


def _merge(parts: list) -> list:
    out = []
    for p in parts:
        if isinstance(p, str) and out and isinstance(out[-1], str):
            out[-1] = out[-1] + "\n" + p
        else:
            out.append(p)
    return out


class CandidateCompareMethod(CandidateRecMethod):
    method_id = "candidate_compare"

    def __init__(self, client, prompt_path: Path, prompt_version: str, prompt_sha256: str, input_mode: str, dataset_root: Path,
                 image_cfg: dict, experiment_id: str, run_id: str, mode: str, candidates: dict[str, list[str]], generator: dict,
                 kb_types: dict[str, dict], kb_manifest: dict, cache_root: Path | None, final_prompt: dict,
                 swap_keys: list[tuple[str, str]]):
        if mode not in MODES:
            raise ValueError(f"candidate_compare.mode must be one of {sorted(MODES)}")
        super().__init__(client, prompt_path, prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id,
                         cr_cfg={"knowledge": "names", "top_k": POOL[mode]}, candidates=candidates, generator=generator,
                         kb_types=kb_types, kb_manifest=kb_manifest, fineg_root=None, cache_root=cache_root)
        self.mode, self.final_prompt = mode, final_prompt
        self.final_tpl = load_yaml(final_prompt["path"])
        self.swap_keys = set(swap_keys) if mode == "pairwise" else set()
        self.swap_sha256 = hashlib.sha256(json.dumps(sorted(swap_keys)).encode()).hexdigest()

    @property
    def condition(self) -> str:
        return MODES[self.mode]

    def fingerprint_params(self) -> dict:
        out = {"generator": self.generator["id"], "generator_name": self.generator["name"], "candidates_sha256": self.generator["sha256"],
               "candidate_kb": self.kb_manifest["content_hash"], "condition": self.condition, "mode": self.mode, "pool": POOL[self.mode],
               "knowledge": "names"}
        if self.mode == "pairwise":
            out.update(swap_rule=SWAP_RULE, swap_subset=len(self.swap_keys), swap_subset_sha256=self.swap_sha256)
        if self.mode.startswith("setwise"):
            out.update(group_size=GROUP_SIZE, groups=N_GROUPS, final_prompt_sha256=self.final_prompt["sha256"])
        return out

    # ---------------------------------------------------------------- prompts
    def _line(self, label: str, aliases: str, i, tid: str) -> str:
        k = self.kb[tid]
        line = label.format(i=i, name=k["canonical_name"], family=k["family_name"])
        return line + (aliases.format(aliases=", ".join(k["verified_aliases"])) if k["verified_aliases"] else "")

    def _query(self, t: dict, imgs: list) -> list:
        return [f"{t['intro']}\n\n{t['query_intro']}\n{t['query_image_labels'][0]}", imgs[0], t["query_image_labels"][1], imgs[1]]

    def select_parts(self, imgs: list, types: list[str]) -> list:
        t, s = self.tpl, self.tpl["select"]
        return _merge(self._query(t, imgs) + [s["candidates_intro"]]
                      + [self._line(s["candidate_label"], t["aliases"], i, tid) for i, tid in enumerate(types, 1)] + [s["instruction"]])

    def pair_parts(self, imgs: list, a: str, b: str) -> list:
        t, s = self.tpl, self.tpl["pairwise"]
        return _merge(self._query(t, imgs) + [s["candidates_intro"], self._line(s["candidate_label"], t["aliases"], "A", a),
                                               self._line(s["candidate_label"], t["aliases"], "B", b), s["instruction"]])

    def final_parts(self, imgs: list, types: list[str]) -> list:
        """The E4-New open recognition input of condition A for these candidates (same text as CandidateRecMethod)."""
        t = self.final_tpl
        return _merge(self._query(t, imgs) + [t["candidates_intro"]]
                      + [self._line(t["candidate_label"], t["aliases"], i, tid) for i, tid in enumerate(types, 1)]
                      + [t["instruction"] + "\n\n" + t["task"]])

    # ---------------------------------------------------------------- calls
    def _call(self, parts: list, q: dict, kind: str, calls: list) -> VLMResult:
        key = input_key(self.client, parts)
        hit = self.cache.get(key)
        if hit is not None:
            res, info = VLMResult(**hit["result"]), {"hit": True, "source_run": hit.get("run_id"), "source_sample": hit.get("sample_id")}
        else:
            res, info = self.client.predict_parts_batch([parts])[0], {"hit": False}
            self.cache.put(key, res, {"run_id": self.run_id, "experiment_id": self.experiment_id, "sample_id": q["sample_id"], "kind": kind})
        calls.append({"kind": kind, "key": key, **info, "status": res.status, "latency_ms": res.latency_ms, "input_tokens": res.input_tokens,
                      "output_tokens": res.output_tokens, "finish_reason": (res.extra or {}).get("finish_reason"),
                      "raw_response": res.raw_response, "error": res.error})
        if res.status != "success":
            raise CallFailed(res)
        return res

    def _render(self, tid: str | None) -> str:
        if tid is None:
            return UNKNOWN_ANSWER
        k = self.kb[tid]
        return json.dumps({"L1": k["family_name"], "L2": k["canonical_name"], "L3": "Unknown"})

    def _select(self, q, imgs, types, kind, calls) -> dict:
        res = self._call(self.select_parts(imgs, types), q, kind, calls)
        sel = parse_selection(res.raw_response, len(types))
        return {"types": types, "answer": sel, "winner": types[sel["choice"] - 1] if sel["status"] == "ok" else None}

    def _pairwise(self, q, imgs, types, calls) -> dict:
        swap = pair_key(q) in self.swap_keys
        pairs = []
        for i, j in itertools.combinations(range(len(types)), 2):
            p = parse_pairwise(self._call(self.pair_parts(imgs, types[i], types[j]), q, f"pair {i + 1}-{j + 1}", calls).raw_response)
            e = {"i": i, "j": j, "answer": p["answer"], "status": p["status"]}
            if swap:
                p2 = parse_pairwise(self._call(self.pair_parts(imgs, types[j], types[i]), q, f"pair {j + 1}-{i + 1} (swapped)", calls).raw_response)
                a, b = _identity(e["answer"], i, j), _identity(p2["answer"], j, i)
                e.update(swapped_answer=p2["answer"], swapped_status=p2["status"], consistent=a == b,
                         decisive_flip=isinstance(a, int) and isinstance(b, int) and a != b)
            pairs.append(e)
        agg = aggregate_pairwise(len(types), pairs)
        return {"types": types, "pairs": pairs, "swap_checked": swap, **agg, "winner_type": types[agg["winner"]]}

    def _one(self, q: dict) -> dict:
        try:
            imgs = self.build_images(q)
        except Exception as e:  # noqa: BLE001 - recorded, not hidden
            return self._record(q, None, None, error=f"image preparation failed: {type(e).__name__}: {e}")
        ranking, calls, comp = self.candidates[q["sample_id"]], [], {"mode": self.mode, "condition": self.condition}
        pool = ranking[: POOL[self.mode]]
        final_set, final_res, rendered_from = None, None, None
        try:
            if self.mode == "select":
                s = self._select(q, imgs, pool, "select", calls)
                comp.update(answer=s["answer"], selected_type=s["winner"])
                rendered_from = s["winner"]
            elif self.mode == "pairwise":
                comp.update(self._pairwise(q, imgs, pool, calls))
                rendered_from = comp["winner_type"]
            else:
                groups = []
                for g in range(N_GROUPS):
                    s = self._select(q, imgs, pool[g * GROUP_SIZE:(g + 1) * GROUP_SIZE], f"group {g + 1}", calls)
                    groups.append({"group": g + 1, "ranks": [g * GROUP_SIZE + 1, (g + 1) * GROUP_SIZE], **s})
                winners = [x["winner"] for x in groups if x["winner"]]
                final_set, fallback = sorted(set(winners), key=ranking.index), None
                if not final_set:
                    final_set, fallback = ranking[:GROUP_SIZE], "no group winner: R14 top 5 (the P0 input)"
                elif self.mode == "setwise_prior" and ranking[0] not in final_set:
                    final_set = sorted([ranking[0], *final_set], key=ranking.index)
                comp.update(groups=groups, winners=winners, final_set=final_set, fallback=fallback,
                            protected_top1=self.mode == "setwise_prior")
                final_res = self._call(self.final_parts(imgs, final_set), q, "final", calls)
        except CallFailed as e:
            rec = self._record(q, imgs, e.res)
            rec.update(comparison=comp, calls=calls, vlm_calls=sum(not c["hit"] for c in calls))
            return rec
        fresh = [c for c in calls if not c["hit"]]
        total = lambda k: sum(c[k] or 0 for c in fresh) if fresh and all(c[k] is not None for c in fresh) else None  # noqa: E731
        last = final_res or VLMResult(raw_response=None)
        if self.mode in RENDERED:
            unusable = self.mode == "select" and comp["answer"]["status"] == "invalid"
            raw = None if unusable else self._render(rendered_from)
            extra = {"answer_rendering": "candidate_id"}
        else:
            raw, extra = last.raw_response, last.extra
        res = VLMResult(raw_response=raw, latency_ms=total("latency_ms"), input_tokens=total("input_tokens"), output_tokens=total("output_tokens"),
                        model_version=last.model_version, model_input_resolution=last.model_input_resolution, extra=extra)
        rec = self._record(q, imgs, res)
        rec["candidates"] = {"generator": self.generator["id"], "generator_name": self.generator["name"], "condition": self.condition,
                             "mode": self.mode, "knowledge": "names", "pool": pool, "final_set": final_set,
                             "protocol": ("candidate-restricted identification (diagnostic; the chosen candidate is rendered as the answer)"
                                          if self.mode in RENDERED else
                                          "candidate-assisted open recognition over a compact set (answers outside the candidates allowed)")}
        if self.mode in RENDERED:
            rec["rendered_from"] = {"type_id": rendered_from, "rule": "chosen candidate -> {L1: family, L2: canonical name, L3: Unknown}"}
        rec.update(comparison=comp, calls=calls, vlm_calls=len(fresh), vlm_call=bool(fresh))
        return rec

    def run_batch(self, qs: list[dict]) -> list[dict]:
        return [self._one(q) for q in qs]
