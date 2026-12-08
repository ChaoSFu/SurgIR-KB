"""Controlled comparison of retrieval and recognition mechanisms (C0-C4; docs/benchmark_rar_surgir_controlled_protocol.md).

Inference-side helpers of the two new conditions; no ground truth is read here.
* C2 RAR + R14: B16's RAR ranking (prompt, parser, fallback, decoding) with the frozen R14 top 5 that SurgIR (B11 / TV2A)
  showed, in R14 order, names only.
* C3 RAR + R14 + Compact: C2 plus the candidate knowledge of SurgIR's condition A (canonical name, family, verified
  aliases), taken verbatim from SurgIR's own renderer: CandidateRecMethod.build_parts is called with the same template,
  candidate package and frozen candidates, and its 5 "Candidate i: ..." lines are inserted into the C2 prompt. That the
  reconstruction is byte-identical to what SurgIR sent is checked per sample against the input-hash key recorded in the
  SurgIR run (a client stub carrying that run's recorded model fingerprint and decoding).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..common import read_json, read_jsonl, resolve_path, sha256_file, sha256_text

VERSION = "bp1_controlled_v1"
CANDIDATE_LINE = re.compile(r"^Candidate (\d+): ")


def load_frozen_candidates(root: Path, generator: str = "B0") -> tuple[dict[str, list[str]], dict]:
    """The frozen candidate generator rankings (sample_id -> full type ranking), checked against their manifest.
    These files hold retrieval outputs only - ranking, top-20 list, RRF scores - and their manifests record
    ground_truth_read = false; only the ranking is read."""
    root = Path(root)
    man = read_json(root / "manifest.json")
    path = root / generator / "candidates.jsonl"
    sha = sha256_file(path)
    if sha != man["generators"][generator]["output"]["sha256"]:
        raise SystemExit(f"{path} does not match its manifest")
    if man.get("ground_truth_read") is not False:
        raise SystemExit(f"{root} manifest does not state ground_truth_read = false")
    rows = read_jsonl(path)
    for r in rows:                                   # retrieval outputs only (the RRF scores and top-20 list are never used)
        if not {"sample_id", "generator", "ranking"} <= set(r) <= {"sample_id", "generator", "ranking", "top_k", "scores"}:
            raise SystemExit(f"unexpected fields in {path}: {sorted(r)}")
    return {r["sample_id"]: r["ranking"] for r in rows}, {"path": str(path), "sha256": sha, "generator": generator,
                                                          "name": man["generators"][generator]["name"], "split": man["sample_list"]["name"]}


class RecordedClient:
    """Stands in for the client of a recorded SurgIR run: its recorded model fingerprint and decoding, so that
    candidate_rec.input_key reproduces that run's per-sample keys (no model is loaded)."""
    backend = "local"

    def __init__(self, fingerprint: dict, png: bool = False):
        self._fp, self.name = fingerprint["model"], fingerprint["model"].get("name")
        self.gen_cfg, self._png = dict(fingerprint["generation"]), png

    def fingerprint(self) -> dict:
        return self._fp

    def needs_png_bytes(self) -> bool:
        return self._png


def surgir_condition_a(surgir_run: Path, candidates: dict[str, list[str]], dataset_root: Path, kb_root: Path, fineg_root: Path,
                       prompt: str = "prompts/e4new_candidates_v1.yaml"):
    """SurgIR's own condition-A method object (CandidateRecMethod, knowledge = names), built from the recorded run's
    settings: the same template, candidate package, top_k and image setting. Returns (method, recorded fingerprint)."""
    from ..methods.candidate_rec import CandidateRecMethod
    fp = read_json(Path(surgir_run) / "run_fingerprint.json")["fingerprint"]
    mp = fp["method_params"]
    if mp.get("condition") != "A" or mp.get("knowledge") != "names":
        raise SystemExit(f"{surgir_run} is not a SurgIR condition-A run")
    kman = read_json(Path(kb_root) / "manifest.json")
    if sha256_file(Path(kb_root) / "types.jsonl") != kman["files"]["types.jsonl"] or kman["content_hash"] != mp["candidate_kb"]:
        raise SystemExit("the candidate knowledge package differs from the one the SurgIR run used")
    if sha256_file(resolve_path(prompt)) != fp["prompt_sha256"]:
        raise SystemExit("the SurgIR prompt template differs from the one the SurgIR run used")
    kb = {r["type_id"]: r for r in read_jsonl(Path(kb_root) / "types.jsonl")}
    client = RecordedClient(fp)
    m = CandidateRecMethod(client, resolve_path(prompt), fp["prompt_version"], fp["prompt_sha256"], fp["input_mode"], Path(dataset_root), fp["image"],
                           fp["experiment_id"], "controlled-reconstruction", {k: mp[k] for k in ("knowledge", "top_k", "reference_max_side")},
                           candidates, {"id": mp["generator"], "name": mp["generator_name"], "sha256": mp["candidates_sha256"]}, kb, kman,
                           Path(fineg_root), None)
    return m, fp


def compact_knowledge(method, q: dict) -> dict:
    """SurgIR's condition-A request for one sample, and its 5 candidate lines in R14 order (verbatim)."""
    from ..methods.candidate_rec import input_key
    parts, _, shown = method.build_parts(q)
    text = [p for p in parts if isinstance(p, str)][-1]
    lines = [ln for ln in text.split("\n") if CANDIDATE_LINE.match(ln)]
    if [int(CANDIDATE_LINE.match(ln).group(1)) for ln in lines] != list(range(1, len(shown) + 1)):
        raise SystemExit(f"{q['sample_id']}: could not read the {len(shown)} candidate lines of the SurgIR request")
    kb = method.kb
    return {"types": [s["type_id"] for s in shown], "lines": lines, "surgir_key": input_key(method.client, parts),
            "names": [kb[s["type_id"]]["canonical_name"] for s in shown], "families": [kb[s["type_id"]]["family_name"] for s in shown],
            "aliases": [list(kb[s["type_id"]]["verified_aliases"]) for s in shown], "rendered_sha256": sha256_text("\n".join(lines))}


def c2_prompt(rar_tpl: dict, names: list[str]) -> str:
    """C2: exactly B16's ranking prompt (methods/rar.build_prompt) with the R14 names."""
    from ..methods.rar import build_prompt
    return build_prompt(rar_tpl["template"], names)


def c3_template(rar_tpl: dict, compact_tpl: dict) -> str:
    """C3: the C2 template with one knowledge block inserted after the category list; nothing else changes."""
    anchor = compact_tpl["insert_after"]
    if rar_tpl["template"].count(anchor) != 1:
        raise SystemExit("the C3 insertion point is not unique in the RAR prompt")
    return rar_tpl["template"].replace(anchor, anchor + compact_tpl["knowledge_block"])


def c3_prompt(rar_tpl: dict, compact_tpl: dict, names: list[str], lines: list[str]) -> str:
    return c3_template(rar_tpl, compact_tpl).format(categories=str(list(names)), knowledge="\n".join(lines))


def decoding_hash(effective: dict) -> str:
    return hashlib.sha256(json.dumps(effective, sort_keys=True, default=str).encode()).hexdigest()


def pair_key(q: dict) -> str:
    """Inference-side duplicate key: both views' sha256 (byte-identical pairs share it); no ground truth needed."""
    v = {im["view"]: im["sha256"] for im in q["images"]}
    return f"{v['topCam'][:16]}-{v['sideView'][:16]}"
