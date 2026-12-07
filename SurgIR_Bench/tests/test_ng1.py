"""Next Generation phase 1, small-set candidate comparison (offline: mock VLM, synthetic benchmark and packages): the
selection / pairwise parsers and the fixed aggregation, the GT-free swap subset, P4 group 1 = the P2 input, the P4
no-winner fallback = the P0 input, the protected R14 top 1 of P5 and its reuse of the P4 group calls, rendering of
candidate-restricted answers for the standard scorer, and the dev-only gate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import read_jsonl, sha256_file, write_json, write_jsonl
from surgir_bench.methods.candidate_compare import (SWAP_SUBSET, aggregate_pairwise, pair_key, parse_pairwise, parse_selection,
                                                    swap_subset)
from surgir_bench.methods.candidate_rec import input_key

TYPES = [f"type:t{i:02d}" for i in range(1, 23)]
FINAL = '{"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved"}'


def _packages(built, tmp: Path, split: str = "dev_v2", reverse_second: bool = False) -> tuple[Path, Path, Path]:
    kroot, croot, fineg = tmp / "ckb", tmp / "cands", tmp / "fineg"
    rows = [{"type_id": t, "canonical_name": f"Type {t[-2:]}", "verified_aliases": ["Alias 03"] if t == "type:t03" else [],
             "family": "scissors" if i % 2 else "needle_holders", "family_name": "Scissors" if i % 2 else "Needle Holders",
             "review_status": "test", "morphology": [{"attribute": "x", "text": "secret feature text"}], "reference": None}
            for i, t in enumerate(TYPES)]
    write_jsonl(kroot / "types.jsonl", rows)
    write_json(kroot / "manifest.json", {"candidate_kb_version": "candidate_kb_v1", "content_hash": "ckb-hash", "kb_v1_hash": None,
                                         "reference_rule": "-", "coverage": {}, "inputs": {"fineg_kb": {"content_hash": "fineg-hash"}},
                                         "files": {"types.jsonl": sha256_file(kroot / "types.jsonl")}})
    write_json(fineg / "fineg_kb_manifest.json", {"content_hash": "fineg-hash", "files": {}})
    ids = [q["sample_id"] for q in read_jsonl(built.benchmark / "questions.jsonl")]
    order = {s: (TYPES[::-1] if reverse_second and n % 2 else TYPES) for n, s in enumerate(ids)}
    write_jsonl(croot / "B0" / "candidates.jsonl", [{"sample_id": s, "ranking": order[s]} for s in ids])
    write_json(croot / "manifest.json", {"sample_list": {"name": split}, "generators": {"B0": {
        "name": "R14", "rule": "x", "origin": "test", "exploratory": False, "output": {"sha256": sha256_file(croot / "B0" / "candidates.jsonl")}}}})
    return croot, kroot, fineg


def _cfg(built, tmp, mode, rules=None, split="dev_v2", out="res", reverse_second=False):
    croot, kroot, _ = _packages(built, tmp, split, reverse_second) if not (tmp / "cands").exists() else (tmp / "cands", tmp / "ckb", None)
    cfg = mock_cfg(built, tmp / out, responses=[FINAL], prompt_rules=rules or [])
    cfg["experiment"].update(id=f"NG1{mode}", method="candidate_compare", prompt=str(BENCH / "prompts/ng1_compare_v1.yaml"),
                             prompt_version="ng1_compare_v1")
    cfg["candidate_compare"] = {"candidates_root": str(croot), "generator": "B0", "candidate_kb_root": str(kroot), "mode": mode,
                                "final_prompt": str(BENCH / "prompts/e4new_candidates_v1.yaml"), "inference_cache": str(tmp / "cache")}
    return cfg


def _runner(cfg, **args):
    from surgir_bench.runner import Runner
    r = Runner(cfg, make_args(**args))
    r.prepare()
    return r


def _group_rule(first: int, response: str) -> dict:
    """Answers the select call whose candidate list starts with Type <first> followed by Type <first + 1>."""
    return {"contains": f"Candidate 1: Type {first:02d} (family: {'Scissors' if (first - 1) % 2 else 'Needle Holders'}).\n"
                        f"Candidate 2: Type {first + 1:02d}", "response": response}


def test_parsers():
    assert parse_selection('{"candidate": 3}', 5)["choice"] == 3
    assert parse_selection('```json\n{"candidate": "2"}\n```', 5)["choice"] == 2
    assert parse_selection('<think>x</think>{"Candidate": "Candidate 4"}', 5)["choice"] == 4
    assert parse_selection('{"candidate": "Unknown"}', 5)["status"] == "unknown"
    for bad in ('{"candidate": 6}', '{"candidate": 0}', '{"candidate": true}', '{"candidate": "Kelly"}', "candidate 2", None):
        assert parse_selection(bad, 5)["status"] == "invalid"
    assert [parse_pairwise(f'{{"answer": "{x}"}}')["answer"] for x in ("A", "b", "Candidate B", "neither", "Uncertain")] == \
        ["A", "B", "B", "Neither", "Uncertain"]
    assert parse_pairwise('{"answer": "both"}')["status"] == "invalid" and parse_pairwise("A")["status"] == "invalid"


def test_pairwise_aggregation():
    pairs = lambda answers: [{"i": i, "j": j, "answer": a} for (i, j), a in zip([(0, 1), (0, 2), (1, 2)], answers)]  # noqa: E731
    r = aggregate_pairwise(3, pairs(["B", "B", "A"]))
    assert r["winner"] == 1 and r["points"] == [0, 2, 1] and not r["prior_fallback"] and r["cycles"] == 0
    r = aggregate_pairwise(3, pairs(["A", "B", "A"]))                 # 0>1, 2>0, 1>2: a cycle, a tie -> the better rank
    assert r["cycles"] == 1 and r["tie_broken_by_rank"] and r["winner"] == 0
    r = aggregate_pairwise(3, pairs(["Neither", "Uncertain", None]))  # no decisive answer -> the R14 top 1
    assert r["prior_fallback"] and r["winner"] == 0 and r["decisive"] == 0
    r = aggregate_pairwise(3, pairs(["Neither", "B", "Uncertain"]))   # only decisive answers count
    assert r["winner"] == 2 and r["decisive"] == 1


def test_swap_subset_is_fixed_and_label_free(built):
    qs = read_jsonl(built.benchmark / "questions.jsonl")
    a = swap_subset(qs, 2)
    assert a == swap_subset(list(reversed(qs)), 2) and len(a) == 2       # order-free, from image hashes only
    relabelled = [{**q, "sample_id": "x" + q["sample_id"], "question": "?"} for q in qs]
    assert swap_subset(relabelled, 2) == a
    assert len(swap_subset(qs, SWAP_SUBSET)) == len({pair_key(q) for q in qs})


def test_prompts_names_only_and_shared_inputs(built, tmp_path):
    r2 = _runner(_cfg(built, tmp_path, "select"))
    r4 = _runner(_cfg(built, tmp_path, "setwise"))
    r3 = _runner(_cfg(built, tmp_path, "pairwise"))
    q = r2.samples[0]
    imgs = r2.method.build_images(q)
    p2 = r2.method.select_parts(imgs, TYPES[:5])
    assert input_key(r2.client, p2) == input_key(r4.client, r4.method.select_parts(r4.method.build_images(q), TYPES[:5]))   # P4 group 1 = P2
    for parts in (p2, r3.method.pair_parts(imgs, TYPES[0], TYPES[1]), r4.method.final_parts(imgs, TYPES[:3])):
        text = "\n".join(p for p in parts if isinstance(p, str))
        assert len([p for p in parts if not isinstance(p, str)]) == 2           # the two query images only
        assert "secret feature text" not in text and "Catalogue image" not in text and "ufg_" not in text
    assert "Candidate 3: Type 03 (family: Needle Holders). Also called: Alias 03." in "\n".join(p for p in p2 if isinstance(p, str))
    pair_text = "\n".join(p for p in r3.method.pair_parts(imgs, TYPES[0], TYPES[1]) if isinstance(p, str))
    assert "Candidate A: Type 01" in pair_text and "Candidate B: Type 02" in pair_text
    # the final open recognition with the R14 top 5 is exactly the P0 input (condition A of E4-New)
    cfg = mock_cfg(built, tmp_path / "p0", responses=[FINAL])
    cfg["experiment"].update(id="P0", method="candidate_rec", prompt=str(BENCH / "prompts/e4new_candidates_v1.yaml"),
                             prompt_version="e4new_candidates_v1")
    cfg["candidate_rec"] = {"candidates_root": str(tmp_path / "cands"), "generator": "B0", "candidate_kb_root": str(tmp_path / "ckb"),
                            "fineg_knowledge_root": str(tmp_path / "fineg"), "knowledge": "names", "top_k": 5}
    p0 = _runner(cfg)
    assert input_key(p0.client, p0.method.build_parts(q)[0]) == input_key(r4.client, r4.method.final_parts(imgs, TYPES[:5]))


def test_setwise_groups_final_set_and_protected_top1(built, tmp_path):
    rules = [_group_rule(1, '{"candidate": 3}'), _group_rule(6, '{"candidate": "Unknown"}'), _group_rule(11, '{"candidate": 2}'),
             _group_rule(16, "candidate seven")]
    r4 = _runner(_cfg(built, tmp_path, "setwise", rules), sample_id=None, limit=1)
    recs = read_jsonl(r4.run() / "predictions.jsonl")
    c = recs[0]["comparison"]
    assert [g["winner"] for g in c["groups"]] == ["type:t03", None, "type:t12", None]
    assert [g["answer"]["status"] for g in c["groups"]] == ["ok", "unknown", "ok", "invalid"]
    assert c["final_set"] == ["type:t03", "type:t12"] and c["fallback"] is None
    assert recs[0]["raw_response"] == FINAL and recs[0]["vlm_calls"] == 5 and recs[0]["status"] == "success"
    r5 = _runner(_cfg(built, tmp_path, "setwise_prior", rules, out="res5"), limit=1)
    rec5 = read_jsonl(r5.run() / "predictions.jsonl")[0]
    assert rec5["comparison"]["final_set"] == ["type:t01", "type:t03", "type:t12"]           # R14 top 1 protected, R14 order
    assert [x["hit"] for x in rec5["calls"]] == [True] * 4 + [False] and r5.client.calls == 1  # P4 group calls reused
    assert "Candidate 3: Type 12" in r5.client.received[-1]["prompt"]


def test_setwise_without_winner_falls_back_to_the_p0_input(built, tmp_path):
    rules = [{"contains": '{"candidate":', "response": '{"candidate": "Unknown"}'}]
    r = _runner(_cfg(built, tmp_path, "setwise", rules), limit=1)
    rec = read_jsonl(r.run() / "predictions.jsonl")[0]
    assert rec["comparison"]["winners"] == [] and rec["comparison"]["final_set"] == TYPES[:5]
    assert rec["comparison"]["fallback"].startswith("no group winner")


def test_select_rendering_and_scoring(built, tmp_path):
    rules = [{"contains": '{"candidate":', "response": '{"candidate": 2}'}]
    d = _runner(_cfg(built, tmp_path, "select", rules), limit=2).run()
    rec = read_jsonl(d / "predictions.jsonl")[0]
    assert rec["comparison"]["selected_type"] == "type:t02" and rec["rendered_from"]["type_id"] == "type:t02"
    assert json.loads(rec["raw_response"]) == {"L1": "Scissors", "L2": "Type 02", "L3": "Unknown"}
    assert rec["calls"][0]["raw_response"] == '{"candidate": 2}' and rec["prediction"]["L2"] == "Type 02"
    from surgir_bench.evaluation.evaluate import evaluate_run
    evaluate_run(d, built.benchmark, BENCH / "configs/answer_aliases.json")
    ev = read_jsonl(d / "evaluated_results.jsonl")
    assert ev[0]["valid"] and ev[0]["prediction"]["L2"] == "Type 02"                    # the standard scorer applies
    bad = _runner(_cfg(built, tmp_path, "select", [{"contains": '{"candidate":', "response": "the second one"}], out="bad"), limit=1)
    rec = read_jsonl(bad.run() / "predictions.jsonl")[0]
    assert rec["status"] == "parse_error" and rec["raw_response"] is None and rec["calls"][0]["raw_response"] == "the second one"
    unk = _runner(_cfg(built, tmp_path, "select", [{"contains": '{"candidate":', "response": '{"candidate": "Unknown"}'}], out="unk"), limit=1)
    assert json.loads(read_jsonl(unk.run() / "predictions.jsonl")[0]["raw_response"])["L2"] == "Unknown"


def test_pairwise_calls_swaps_and_fallback(built, tmp_path):
    rules = [{"contains": '{"answer":', "response": '{"answer": "B"}'}]
    r = _runner(_cfg(built, tmp_path, "pairwise", rules), limit=1)
    rec = read_jsonl(r.run() / "predictions.jsonl")[0]
    c = rec["comparison"]
    assert c["swap_checked"] and rec["vlm_calls"] == 20 and len(c["pairs"]) == 10      # small benchmark: every pair is in the subset
    assert c["points"] == [0, 1, 2, 3, 4] and c["winner_type"] == "type:t05"           # "B" (the worse-ranked) always wins
    assert all(p["decisive_flip"] and not p["consistent"] for p in c["pairs"])          # position bias shows up as flips
    assert r.method.fingerprint_params()["swap_subset"] == len(r.candidate_compare_info["swap_subset"]["pairs"])
    rn = _runner(_cfg(built, tmp_path, "pairwise", [{"contains": '{"answer":', "response": '{"answer": "Neither"}'}], out="nn"), limit=1)
    c = read_jsonl(rn.run() / "predictions.jsonl")[0]["comparison"]
    assert c["prior_fallback"] and c["winner_type"] == "type:t01" and all(p["consistent"] for p in c["pairs"])


def test_dev_only(built, tmp_path):
    with pytest.raises(SystemExit, match="dev_v2-only"):
        _runner(_cfg(built, tmp_path, "select", split="test_v2"))
    sl = tmp_path / "test_v2_seed42.json"
    ids = [q["sample_id"] for q in read_jsonl(built.benchmark / "questions.jsonl")]
    sl.write_text(json.dumps({"name": "test_v2", "sample_ids": ids[:1]}))
    with pytest.raises(SystemExit, match="dev_v2-only"):
        _runner(_cfg(built, tmp_path / "x", "select"), sample_list=str(sl))


def test_evaluator_is_dev_only(tmp_path, monkeypatch):
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("eval_ng1", BENCH / "scripts/eval_ng1.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sl = tmp_path / "test_v2_seed42.json"
    sl.write_text(json.dumps({"name": "test_v2", "sample_ids": ["s1"]}))
    monkeypatch.setattr(sys, "argv", ["x", "--sample-list", str(sl), "--out", str(tmp_path / "r.md")])
    with pytest.raises(SystemExit, match="dev_v2 only"):
        ev.main()
    assert not (tmp_path / "r.md").exists()
