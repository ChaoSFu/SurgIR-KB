"""Registry validation (used by scripts/validate_experiment_registry.py and the tests)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .phases import PHASES
from .schema import FIELD_NAMES, FIELD_TYPES, METRIC_FIELDS, validate_record
from .sources import Locator

PRIVATE = re.compile(r"/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/|/mnt/hdd|/private/tmp/")


def _csv_value(v: str, typ: str) -> Any:
    if v == "":
        return None
    if typ == "integer":
        return int(v)
    if typ == "number":
        return float(v)
    if typ == "boolean":
        return v == "true"
    if typ in ("array", "object"):
        return json.loads(v)
    return v


def run_checks(out_dir: Path, repo_root: Path | None = None) -> list[dict[str, Any]]:
    res: list[dict[str, Any]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        res.append(dict(check=name, ok=bool(ok), detail=detail))

    reg = json.loads((out_dir / "experiment_registry.json").read_text())
    recs = reg["records"]
    errs = {r["record_id"]: validate_record(r) for r in recs}
    errs = {k: v for k, v in errs.items() if v}
    chk("schema: every record valid", not errs, f"{len(errs)} invalid, e.g. {list(errs.items())[:2]}")
    ids = [r["record_id"] for r in recs]
    chk("record ids unique", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} duplicates")
    chk("every record has all schema fields", all(set(r) == set(FIELD_NAMES) for r in recs))
    # duplicate groups never merge different conditions
    groups = defaultdict(list)
    for r in recs:
        if r["duplicate_group_id"]:
            groups[r["duplicate_group_id"]].append(r)
    keys = ("input_view", "dataset", "dataset_group", "subset_name", "kb_version", "candidate_space", "method_config_hash",
            "evaluation_protocol", "metric_level", "metric_type_basis", "n_records")
    bad = [g for g, rs in groups.items() if any(len({str(r[k]) for r in rs}) > 1 for k in keys)]
    chk("duplicate groups never mix views / subsets / KB / candidate spaces / configs / evaluation definitions", not bad, f"{bad[:3]}")
    chk("each duplicate group has exactly one primary", all(sum(1 for r in rs if r["is_primary_in_duplicate_group"]) == 1 for rs in groups.values()))
    # placeholders carry no metric (missing != 0)
    ph = [r for r in recs if r["status"] != "COMPLETED"]
    bad = [r["record_id"] for r in ph if any(r[f] is not None for f in METRIC_FIELDS)]
    chk("not-run / not-synced / gate-stopped records carry no metric value", not bad, f"{bad[:3]}")
    chk("non-completed records never enter leaderboards", all(not r["leaderboard_eligible"] for r in ph))
    # zeros must be real zeros in the source
    L = Locator(repo_root)
    zeros = []
    for r in recs:
        for f in ("l2_accuracy", "l1_accuracy", "mrr"):
            if r[f] == 0 and r["source_file"] and r["source_file"].endswith(".json"):
                o = L._json(r["source_file"])
                sub = o
                for part in (r["source_line_or_json_key"] or "").split("/"):
                    if part and isinstance(sub, dict) and part in sub:
                        sub = sub[part]
                if not _has_zero(sub):
                    zeros.append(f"{r['record_id']}:{f}")
    chk("metric value 0 only where the source holds 0", not zeros, f"{zeros[:3]}")
    orc = [r for r in recs if r["is_oracle"]]
    chk("oracle records never leaderboard-eligible", all(not r["leaderboard_eligible"] for r in orc), f"{len(orc)} oracle records")
    lb = (out_dir / "comparable_leaderboards.md").read_text() if (out_dir / "comparable_leaderboards.md").exists() else ""
    chk("comparable_leaderboards.md lists no oracle arm", not any(f"[{r['original_method_id']}]" in lb and r["is_oracle"] for r in orc))
    # results commits: the static catalogue, overridden by the phase block of each imported standardized summary
    commits = {k: v.get("results_commit") for k, v in PHASES.items()}
    man_path = out_dir / "source_manifest.json"
    for loc in (json.loads(man_path.read_text()).get("standard_imports") or []) if man_path.exists() else []:
        o = L.json(loc, used_by="validate")
        ph = (o.get("phase") or {}) if isinstance(o, dict) else {}
        if ph.get("code") and ph.get("results_commit"):
            commits[ph["code"]] = ph["results_commit"]
    no_commit = [r["record_id"] for r in recs if r["status"] == "COMPLETED" and not commits.get(r["phase"])]
    chk("COMPLETED only for phases with a frozen results commit (running phases stay RUNNING)", not no_commit, f"{no_commit[:3]}")
    chk("RUNNING records are not COMPLETED", all(r["verification_status"] != "RUNNING" or r["status"] == "RUNNING" for r in recs))
    # strict TopCam
    top = [r for r in recs if r["input_view"] == "TOPCAM_ONLY"]
    viol = [r["record_id"] for r in top if not r["is_strict_single_view"] or any(
        r[f] not in (None, "TopCam") for f in ("global_i2i_view", "global_i2t_view", "local_matching_view", "candidate_generation_view", "inference_input_view"))]
    chk("TOPCAM_ONLY records are strict: no stage uses SideView / dual candidates", not viol, f"{viol[:3]}")
    chk("MIXED_VIEW records are never strict single-view", all(r["is_strict_single_view"] is not True for r in recs if r["input_view"] == "MIXED_VIEW"))
    # CSV == JSON
    rows = list(csv.DictReader((out_dir / "experiment_registry.csv").open()))
    mism = []
    if len(rows) != len(recs):
        mism.append(f"row count {len(rows)} vs {len(recs)}")
    for row, r in zip(rows, recs):
        for f in FIELD_NAMES:
            a = _csv_value(row[f], FIELD_TYPES[f])
            b = r[f]
            if isinstance(a, float) and isinstance(b, (int, float)) and abs(a - b) < 1e-12:
                continue
            if a != b:
                mism.append(f"{r['record_id']}:{f}")
                break
    chk("CSV rows equal JSON records (one row per evaluation record)", not mism, f"{mism[:3]}")
    # traceability
    untr = [r["record_id"] for r in recs if r["status"] == "COMPLETED" and (not r["source_file"] or not r["source_sha256"])]
    chk("every completed result names a hashed source", not untr, f"{untr[:3]}")
    man = json.loads((out_dir / "source_manifest.json").read_text())
    changed = []
    for e in man["sources"]:
        if not e.get("sha256") or e["location"].startswith("git:"):
            continue
        p = L.path(e["location"])
        if p is None or not p.is_file():
            changed.append(e["location"] + " (missing now)")
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
            changed.append(e["location"])
    chk("historical result files unchanged since the build (sha256)", not changed, f"{changed[:3]}")
    # outputs: no private absolute paths, self-contained HTML
    leaks = []
    for p in sorted(out_dir.iterdir()):
        if p.suffix in (".md", ".json", ".csv", ".yaml", ".html") and PRIVATE.search(p.read_text(errors="replace")):
            leaks.append(p.name)
    chk("no private absolute paths in the outputs", not leaks, f"{leaks}")
    html = (out_dir / "index.html").read_text() if (out_dir / "index.html").exists() else ""
    ext = re.findall(r"""(?:src|href)\s*=\s*["']https?://""", html)
    chk("index.html self-contained (data embedded, no external src/href)", bool(html) and '"records":' in html and not ext,
        f"{len(html) // 1024} KiB")
    return res


def _has_zero(o: Any, depth: int = 0) -> bool:
    if depth > 6:
        return False
    if isinstance(o, (int, float)) and not isinstance(o, bool):
        return o == 0
    if isinstance(o, dict):
        return any(_has_zero(v, depth + 1) for v in o.values())
    if isinstance(o, list):
        return any(_has_zero(v, depth + 1) for v in o[:50])
    return False
