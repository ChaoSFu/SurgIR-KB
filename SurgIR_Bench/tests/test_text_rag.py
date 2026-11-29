"""E2 VLM + Text RAG: query construction, two-call protocol, label isolation, diagnostics and run guards (offline)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import read_json, read_jsonl, sha256_file
from surgir_bench.methods.text_rag import build_query, parse_description

KB_ROOT = BENCH.parent
DESC = ('{"overall_shape": "ring handles, long shanks, short curved blades", "handle": "Unknown", "tip": "blunt", '
        '"candidate_names": ["Metzenbaum scissors", "Mayo scissors"], "L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 7 inch"}')


@pytest.fixture
def text_kb(tmp_path) -> Path:
    """Synthetic released text KB (never mixed with the real one)."""
    root = tmp_path / "text_kb"
    root.mkdir()
    docs = [
        {"document_id": "doc.type.metzenbaum_scissors", "card_id": "type.metzenbaum_scissors", "card_type": "instrument_type",
         "family_id": "family.scissors", "instrument_type_id": "type.metzenbaum_scissors", "variant_id": None, "manufacturers": ["Aesculap"],
         "text": "Instrument family: Scissors. Instrument type: Metzenbaum Dissecting Scissors. Aliases: Metzenbaum Scissors. "
                 "Features: ring handle; blade curvature: curved; tip shape: blunt/blunt.", "product_ids": ["aesculap:BC602R"],
         "reference_image_ids": [], "source_fact_ids": [], "review_status": "pending", "knowledge_version": "text_kb-test"},
        {"document_id": "doc.type.kelly_hemostatic_forceps", "card_id": "type.kelly_hemostatic_forceps", "card_type": "instrument_type",
         "family_id": "family.forceps", "instrument_type_id": "type.kelly_hemostatic_forceps", "variant_id": None, "manufacturers": ["Sklar"],
         "text": "Instrument family: Forceps. Instrument type: Kelly Hemostatic Forceps. Features: ring handle; locking mechanism: ratchet; "
                 "jaw surface: serrated.", "product_ids": ["sklar:1"], "reference_image_ids": [], "source_fact_ids": [], "review_status": "pending",
         "knowledge_version": "text_kb-test"},
        {"document_id": "doc.family.scissors", "card_id": "family.scissors", "card_type": "family", "family_id": "family.scissors",
         "instrument_type_id": None, "variant_id": None, "manufacturers": [], "text": "Instrument family: Scissors. ring handle blades.",
         "product_ids": [], "reference_image_ids": [], "source_fact_ids": [], "review_status": "pending", "knowledge_version": "text_kb-test"}]
    (root / "retrieval_corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
    (root / "type_cards.jsonl").write_text(
        json.dumps({"card_id": "type.metzenbaum_scissors", "canonical_name": "Metzenbaum Dissecting Scissors", "aliases": ["Metzenbaum Scissors"]}) + "\n" +
        json.dumps({"card_id": "type.kelly_hemostatic_forceps", "canonical_name": "Kelly Hemostatic Forceps", "aliases": ["Kelly Clamp"]}) + "\n")
    (root / "knowledge_manifest.json").write_text(json.dumps({"knowledge_version": "text_kb-test", "status": "released",
                                                              "files": {"retrieval_corpus.jsonl": sha256_file(root / "retrieval_corpus.jsonl")}}))
    return root


def _cfg(built, text_kb, tmp_path, responses=None, fail_first=0, **rag):
    cfg = mock_cfg(built, tmp_path / "res", responses=responses or [DESC], fail_first=fail_first)
    cfg["experiment"].update(id="E2", method="text_rag", prompt=str(BENCH / "prompts/e2_text_rag_v2.yaml"), prompt_version="text_rag_v2")
    cfg["text_rag"] = {"text_kb_root": str(text_kb), "index_root": str(tmp_path / "no_index"),
                       "describe_prompt": str(BENCH / "prompts/e2_describe_v1.txt"), **rag}
    cfg["knowledge_base_root"] = str(KB_ROOT)
    return cfg


def _run(cfg, **args):
    from surgir_bench.runner import Runner
    r = Runner(cfg, make_args(**args))
    r.prepare()
    return r, r.run()


def test_legacy_v1_builder_is_unchanged():
    """legacy_v1 reproduces the queries of the first E2 runs, including their fallbacks."""
    parsed, clean = parse_description("```json\n" + DESC + "\n```")
    q = build_query(parsed, clean, "description+candidates", "legacy_v1")
    assert q["source"] == "description_json" and "ring handles" in q["query"] and "Candidate names: Metzenbaum scissors, Mayo scissors." in q["query"]
    assert "handle: Unknown" not in q["query"]                                          # Unknown fields dropped
    assert "Candidate" not in build_query(parsed, clean, "description", "legacy_v1")["query"]
    assert build_query(parsed, clean, "candidates", "legacy_v1")["query"] == "Candidate names: Metzenbaum scissors, Mayo scissors."
    p2, c2 = parse_description('<think>x</think>{"L1": "Clamps", "L2": "Kelly hemostat"}')
    q2 = build_query(p2, c2, "description+candidates", "legacy_v1")
    assert (q2["query"], q2["source"]) == ("Clamps Kelly hemostat", "json_values_fallback")
    p3, c3 = parse_description("a curved scissors with ring handles")
    q3 = build_query(p3, c3, "description", "legacy_v1")
    assert p3 is None and (q3["query"], q3["source"]) == ("a curved scissors with ring handles", "raw_text")
    names_only = parse_description('{"candidate_names": ["Kelly clamp"]}')
    assert build_query(*names_only, "description", "legacy_v1")["query"] == "Kelly clamp"           # the leak strict_v2 closes
    desc_only = parse_description('{"tip": "blunt", "candidate_names": []}')
    assert build_query(*desc_only, "candidates", "legacy_v1")["query"] == "blunt"


def test_strict_v2_builder_uses_only_the_modes_fields():
    parsed, clean = parse_description("```json\n" + DESC + "\n```")
    both = build_query(parsed, clean, "description+candidates")
    assert both["query"] == build_query(parsed, clean, "description+candidates", "legacy_v1")["query"]   # same query when fields are there
    assert both["fields"] == ["overall_shape", "tip", "candidate_names"] and both["ignored_keys"] == ["L1", "L2", "L3"]
    d = build_query(parsed, clean, "description")
    assert "Metzenbaum" not in d["query"] and "candidate_names" in d["ignored_keys"] and d["empty_reason"] is None
    c = build_query(parsed, clean, "candidates")
    assert c["query"] == "Candidate names: Metzenbaum scissors, Mayo scissors." and "overall_shape" in c["ignored_keys"]
    # requested fields missing / empty: no fallback to the other component or to non-schema keys
    q = build_query(*parse_description('{"candidate_names": ["Kelly clamp"]}'), "description")
    assert q["query"] == "" and q["source"] == "none" and q["empty_reason"] == "requested_fields_missing"
    q = build_query(*parse_description('{"tip": "blunt", "candidate_names": []}'), "candidates")
    assert q["query"] == "" and q["empty_reason"] == "requested_fields_empty_or_unknown"
    q = build_query(*parse_description('{"L1": "Clamps", "L2": "Kelly hemostat"}'), "description+candidates")
    assert q["query"] == "" and q["empty_reason"] == "requested_fields_missing" and q["ignored_keys"] == ["L1", "L2"]
    q = build_query(*parse_description('{"tip": "Unknown", "curvature": "unknown (not visible)"}'), "description")
    assert q["query"] == "" and q["empty_reason"] == "requested_fields_empty_or_unknown"
    # list values: Unknown items are dropped one by one; non-scalar items are ignored
    q = build_query(*parse_description('{"tip": ["blunt", "Unknown"], "handle": {"x": 1}, "curvature": 0}'), "description")
    assert q["query"] == "tip: blunt. curvature: 0." and q["fields"] == ["tip", "curvature"]
    # unparseable output: raw text only when both components are requested
    raw = parse_description("a curved Metzenbaum scissors with ring handles")
    assert build_query(*raw, "description+candidates")["source"] == "raw_text"
    for mode in ("description", "candidates"):
        q = build_query(*raw, mode)
        assert q["query"] == "" and q["empty_reason"] == "unparseable_description"
    assert build_query(None, "", "description+candidates")["empty_reason"] == "empty_description"
    with pytest.raises(ValueError, match="query builder"):
        build_query(parsed, clean, "description", "v3")


def test_two_calls_retrieval_and_no_label_leakage(built, text_kb, tmp_path):
    r, d = _run(_cfg(built, text_kb, tmp_path), no_eval=True)
    n = len(r.samples)
    assert r.client.calls == 2 * n
    describe = (BENCH / "prompts/e2_describe_v1.txt").read_text()
    first, second = r.client.received[0], r.client.received[n]                       # batch_size 1: describe, answer, describe, ...
    calls = r.client.received
    assert all(c["n_images"] == 2 and c["layout"] == ["image", "image", "text"] for c in calls)
    assert calls[0]["prompt"] == describe and "[1] Instrument family: Scissors" in calls[1]["prompt"]
    assert "Return only a valid JSON object" in calls[1]["prompt"] and calls[1]["prompt"].rstrip().endswith("}")
    gt = read_jsonl(built.benchmark / "ground_truth.jsonl")
    for c in calls:
        for w in {g["original_label"] for g in gt} | {g["sample_id"] for g in gt} | {"fgvc12", "topCam/", ".png"}:
            assert w not in c["prompt"]
    rec = read_jsonl(d / "predictions.jsonl")[0]
    assert rec["method"] == "text_rag" and rec["retrieval"]["docs"][0]["instrument_type_id"] == "type.metzenbaum_scissors"
    assert rec["description"]["query_source"] == "description_json" and "answer_call" in rec
    assert all(x["card_type"] in ("instrument_type", "instrument_variant") for x in rec["retrieval"]["docs"])     # family card excluded
    meta = read_json(d / "experiment_metadata.json")
    assert meta["text_kb"]["knowledge_version"] == "text_kb-test" and meta["method_params"]["top_k"] == 5
    assert "/E2/mock/" in d.as_posix()
    assert first and second


def test_runs_without_ground_truth_and_reports_diagnostics(built, text_kb, tmp_path):
    cfg = _cfg(built, text_kb, tmp_path)
    gt_file = built.benchmark / "ground_truth.jsonl"
    hidden = tmp_path / "gt_hidden.jsonl"
    gt_file.rename(hidden)
    try:
        r, d = _run(cfg, no_eval=True)
    finally:
        hidden.rename(gt_file)
    from surgir_bench.evaluation.evaluate import evaluate_run
    m = evaluate_run(d, built.benchmark, Path(cfg["evaluation"]["aliases"]))
    rd = m["retrieval_diagnostics"]
    for k in ("type_hit_group1", "type_hit_any_shown_group", "kb_family_hit_group1", "prediction_follows_group1_type",
              "own_first_candidate_L2_correct", "retrieval_fixed_answer", "retrieval_broke_answer"):
        assert k in rd
    assert rd["samples_with_retrieval"] == len(r.samples) and rd["description_json_parsed"] == len(r.samples)
    assert "## 12. Text RAG retrieval diagnostics" in (d / "report.md").read_text()


def test_describe_failure_skips_answer_and_resume_retries(built, text_kb, tmp_path):
    r1, d1 = _run(_cfg(built, text_kb, tmp_path, fail_first=1), no_eval=True)
    recs = {x["sample_id"]: x for x in read_jsonl(d1 / "predictions.jsonl")}
    failed = [x for x in recs.values() if x["status"] == "inference_error"]
    assert len(failed) == 1 and failed[0]["stage_failed"] == "describe"
    assert r1.client.calls == 2 * len(r1.samples) - 1                                # no answer call after a failed describe
    r2, d2 = _run(_cfg(built, text_kb, tmp_path), resume=True, no_eval=True)
    assert d2 == d1 and r2.client.calls == 2


def test_guards_fingerprint_and_text_kb_integrity(built, text_kb, tmp_path):
    _run(_cfg(built, text_kb, tmp_path), no_eval=True)
    with pytest.raises(SystemExit, match="top_k"):
        _run(_cfg(built, text_kb, tmp_path, top_k=3), resume=True, no_eval=True)
    with open(text_kb / "retrieval_corpus.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="does not match knowledge_manifest"):
        _run(_cfg(built, text_kb, tmp_path), no_eval=True)
    with pytest.raises(SystemExit, match="text knowledge base not found"):
        _run(_cfg(built, tmp_path / "missing", tmp_path), no_eval=True)


def test_answer_prompt_v2_keeps_e1_task_and_asks_for_direct_answer():
    from surgir_bench.common import load_yaml
    e1 = (BENCH / "prompts/zero_shot_v1.txt").read_text(encoding="utf-8")
    v2 = load_yaml(BENCH / "prompts/e2_text_rag_v2.yaml")
    assert v2["version"] == "text_rag_v2"
    assert e1.rstrip().endswith(v2["task"].rstrip()) and e1[e1.index("What surgical instrument"):].rstrip() == v2["task"].rstrip()
    assert "Answer directly" in v2["instruction"]
    v1 = load_yaml(BENCH / "prompts/e2_text_rag_v1.yaml")        # kept unchanged for the earlier smoke run
    assert v1["task"] == v2["task"] and "Answer directly" not in v1["instruction"]


def test_truncated_answer_is_counted_not_retried():
    from surgir_bench.evaluation.scoring import output_truncated
    assert output_truncated({"extra": {"finish_reason": "length"}}) and output_truncated({"extra": {"finish_reason": "max_tokens"}})
    assert not output_truncated({"extra": {"finish_reason": "stop"}}) and not output_truncated({"extra": {}}) and not output_truncated(None)


def test_strict_description_mode_records_empty_retrieval_and_ablation_leaks(built, text_kb, tmp_path):
    names_only = '{"overall_shape": "Unknown", "candidate_names": ["Metzenbaum scissors"]}'
    r, d = _run(_cfg(built, text_kb, tmp_path, responses=[names_only], query_mode="description"), no_eval=True)
    recs = read_jsonl(d / "predictions.jsonl")
    assert all(x["retrieval"]["docs"] == [] and x["retrieval"]["empty_reason"] == "requested_fields_empty_or_unknown" for x in recs)
    assert all(x["retrieval"]["query_builder"] == "strict_v2" and x["description"]["query_source"] == "none" for x in recs)
    no_kb = r.method.tpl["no_knowledge"]
    assert all(no_kb in c["prompt"] for c in r.client.received[1::2])                 # answer calls: no entries shown
    meta = read_json(d / "experiment_metadata.json")
    assert meta["method_params"]["query_builder"] == "strict_v2"
    # a description that names the candidate itself is counted (the ablation is not clean for that sample)
    leak = '{"other_features": "looks like Metzenbaum scissors", "candidate_names": ["Metzenbaum scissors"]}'
    cfg = _cfg(built, text_kb, tmp_path, responses=[leak], query_mode="description")
    cfg["output"]["root"] = str(tmp_path / "res2")
    r2, d2 = _run(cfg, no_eval=True)
    from surgir_bench.evaluation.evaluate import evaluate_run
    rd = evaluate_run(d2, built.benchmark, Path(cfg["evaluation"]["aliases"]))["retrieval_diagnostics"]
    assert rd["description_query_names_a_candidate"] == {"n": len(r2.samples), "of": len(r2.samples), "note": rd["description_query_names_a_candidate"]["note"]}
    assert rd["query_sources"] == {"description_json": len(r2.samples)} and rd["empty_retrieval_reasons"] == {}
    assert "description_query_names_a_candidate" in (d2 / "report.md").read_text()


def test_query_builder_fingerprint_keeps_legacy_runs(built, text_kb, tmp_path):
    r1, d1 = _run(_cfg(built, text_kb, tmp_path, query_builder="legacy_v1"), no_eval=True)
    assert "query_builder" not in r1.fingerprint["method_params"]                        # same fingerprint as runs before strict_v2
    assert read_jsonl(d1 / "predictions.jsonl")[0]["retrieval"]["query_builder"] == "legacy_v1"
    with pytest.raises(SystemExit, match="query_builder"):
        _run(_cfg(built, text_kb, tmp_path), resume=True, no_eval=True)                    # strict_v2 cannot continue a legacy run
    with pytest.raises(ValueError, match="query_builder"):
        _run(_cfg(built, text_kb, tmp_path, query_builder="v3"), no_eval=True)


def test_check_e2_queries_script(built, text_kb, tmp_path):
    import subprocess
    import sys
    _, d = _run(_cfg(built, text_kb, tmp_path, query_builder="legacy_v1"), no_eval=True)
    p = subprocess.run([sys.executable, str(BENCH / "scripts/check_e2_queries.py"), "--run-dir", str(d)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "builder legacy_v1" in p.stdout and "unchanged" in p.stdout and "changed 0/" in p.stdout
    p = subprocess.run([sys.executable, str(BENCH / "scripts/check_e2_queries.py"), "--run-dir", str(d), "--mode", "description"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "changed" in p.stdout and "Candidate names" in p.stdout


def test_parse_description_strips_unbalanced_thinking():
    parsed, clean = parse_description('I see {"a": 1} in my head.</think>\n{"tip": "blunt", "candidate_names": ["Kelly clamp"]}')
    assert parsed == {"tip": "blunt", "candidate_names": ["Kelly clamp"]}
    assert parse_description('<think>maybe {"x": 2}</think>{"tip": "sharp"}')[0] == {"tip": "sharp"}
