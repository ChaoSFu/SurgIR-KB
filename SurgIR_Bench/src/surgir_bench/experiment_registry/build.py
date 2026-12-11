"""Registry build: adapters -> normalisation -> duplicates / conflicts -> discovery -> cross-checks -> outputs.

Deterministic: records are sorted, floats rounded to 6 decimals, no wall-clock time is written, and the outputs depend
only on the sources (whose sha256 are listed in source_manifest.json).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import REGISTRY_VERSION, RESULT_SCHEMA_VERSION
from .common import evaluation_identity, finalize_ids, short_hash
from .ctx import Ctx
from .methods import CANON
from .phases import PHASES
from .schema import FIELD_NAMES, FIELD_TYPES, METRIC_FIELDS, empty_record, json_schema, validate_record
from .sources import Locator

ADAPTERS = ("early", "bp1", "hospi", "caki", "phase8_g3", "phase10")
VERIF_RANK = {"VERIFIED_ARTIFACT": 0, "VERIFIED_REPORT": 1, "PARTIALLY_VERIFIED": 2, "UNVERIFIED": 3, "CONFLICT": 4,
              "RUNNING": 5, "NOT_AVAILABLE": 6, "GATE_NOT_PASSED": 7, "BLOCKED": 8, "FAILED": 9}
COMPARE_METRICS = ("l2_accuracy", "l1_accuracy", "l2_macro_f1", "mrr", "recall_at_5", "recall_at_10", "unique_pair_l2_accuracy")


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return v


# ------------------------------------------------------------------------------------------- standardized import
PHASE_SUMMARY_FIELDS = ("label", "branch", "results_commit", "date", "protocol", "report", "config", "hypothesis", "modules",
                        "outcome", "decision", "kept", "dropped")


def import_standard_summaries(ctx: Ctx) -> list[str]:
    """Auto-import phase summaries written in the documented format (schema = surgir-experiment-result/v1).

    One summary per phase code: when several checkouts hold a summary for the same code (a branch cut from another
    phase's branch inherits its summary), the copy in the checkout on the phase's own branch is used and the others
    are skipped with a note. A summary for a phase already in the catalogue updates that phase's catalogue facts."""
    cands: dict[str, list[tuple[str, str, str, dict]]] = {}
    for name, root in sorted(ctx.L.worktrees.items()):
        for sub in ("SurgIR_Bench/reports", "reports"):
            d = root / sub
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.json")):
                if p.stat().st_size > 20_000_000:
                    continue
                try:
                    raw = p.read_bytes()
                except OSError:
                    continue
                if RESULT_SCHEMA_VERSION not in raw[:4096].decode("utf-8", "replace"):
                    continue
                loc = (f"main:{sub}/{p.name}" if name == "main" else f"wt:{name}:{sub}/{p.name}")
                if name == "experiment-registry" and sub == "reports":
                    continue
                try:
                    o = json.loads(raw)
                except ValueError:
                    ctx.note("standard-import", f"{loc}: not valid JSON, skipped")
                    continue
                if not isinstance(o, dict) or o.get("schema") != RESULT_SCHEMA_VERSION:
                    continue
                code = (o.get("phase") or {}).get("code")
                if not code:
                    ctx.note("standard-import", f"{loc}: no phase.code, skipped")
                    continue
                cands.setdefault(code, []).append((loc, name, hashlib.sha256(raw).hexdigest(), o))
    found = []
    for code in sorted(cands):
        group = cands[code]
        branch = (group[0][3].get("phase") or {}).get("branch")
        own = [g for g in group if ctx.L.worktree_branch.get(g[1]) == branch]
        loc, _, sha, _ = (own or group)[0]
        for other_loc, _, other_sha, _ in group:
            if other_loc != loc:
                why = "identical copy" if other_sha == sha else "DIFFERENT content"
                ctx.note("standard-import", f"{other_loc}: second summary for phase {code} ({why}), skipped; {loc} is used")
        o = ctx.L.json(loc, used_by="standard-import")
        if not isinstance(o, dict):
            continue
        ph = o.get("phase") or {}
        if code not in PHASES:
            PHASES[code] = dict(code=code, order=ph.get("order", 100), label=ph.get("label", code), branch=ph.get("branch"),
                                results_commit=ph.get("results_commit"), date=ph.get("date"), protocol=ph.get("protocol"),
                                report=ph.get("report"), config=ph.get("config"), hypothesis=ph.get("hypothesis", ""),
                                modules=ph.get("modules", ""), outcome=ph.get("outcome", ""), decision=ph.get("decision", ""),
                                kept=ph.get("kept", ""), dropped=ph.get("dropped", ""))
        else:
            upd = {k: ph[k] for k in PHASE_SUMMARY_FIELDS if ph.get(k) not in (None, "")}
            changed = sorted(k for k, v in upd.items() if PHASES[code].get(k) != v)
            PHASES[code].update(upd)
            if changed:
                ctx.note(code, f"catalogue facts updated from the standardized summary {loc}: {', '.join(changed)}")
        for i, r in enumerate(o.get("records") or []):
            fields = {k: v for k, v in r.items() if k in FIELD_TYPES and k not in ("phase", "original_method_id")}
            arm = r.get("original_method_id") or f"record{i}"
            try:
                ctx.add(code, arm, src=loc, key=f"records/{i}", **fields)
            except Exception as exc:  # noqa: BLE001
                ctx.note("standard-import", f"{loc} record {i}: {exc}")
        found.append(loc)
    return found


# ------------------------------------------------------------------------------------------------- discovery
def discover(ctx: Ctx) -> list[dict[str, Any]]:
    """List evaluation-like files no adapter used (new phases, mock / smoke runs, audits)."""
    out = []
    for name, root in sorted(ctx.L.worktrees.items()):
        if name == "experiment-registry":
            continue
        pats = ["SurgIR_Bench/reports/*.json", "reports/*_final_summary.md", "SurgIR_Bench/results/*/*/*/*/metrics.json",
                "SurgIR_Bench/results/*/*/*/metrics.json"]
        for pat in pats:
            for p in sorted(root.glob(pat)):
                rel = str(p.relative_to(root))
                if "_vlm_input_cache" in rel:
                    continue
                loc = f"main:{rel}" if name == "main" else f"wt:{name}:{rel}"
                if loc in ctx.L.entries:
                    continue
                reason = "not imported by any adapter"
                low = rel.lower()
                if "mock" in low:
                    reason = "mock pipeline check (engineering)"
                elif "smoke" in low:
                    reason = "smoke run (engineering)"
                elif rel.endswith("metrics.json"):
                    reason = "run folder: its metrics enter through the phase evaluator output that scored it (or it is an engineering run)"
                elif "audit" in low or "plan" in low or "cost" in low or "prepare" in low or "manifest" in low or "verification" in low:
                    reason = "audit / plan / manifest (no recognition result)"
                elif rel.endswith("_final_summary.md"):
                    reason = "phase summary report (values imported from the phase's evaluation JSON)"
                ent = ctx.L.register(loc, status="DISCOVERED_UNPARSED", note=reason)
                out.append(dict(location=loc, reason=reason, sha256=ent.sha256))
    return out


# ------------------------------------------------------------------------------------------- dedup / conflicts
def _decimals(v: float) -> int:
    t = repr(float(v))
    return len(t.split(".")[1]) if "." in t and "e" not in t else 6


def _metrics_equal(a: dict, b: dict) -> tuple[bool, list[str]]:
    diffs = []
    for f in COMPARE_METRICS:
        x, y = a.get(f), b.get(f)
        if x is None or y is None:
            continue
        tol = 5e-4 if "VERIFIED_REPORT" in (a.get("verification_status"), b.get("verification_status")) else 1e-6
        dec = min(_decimals(x), _decimals(y))
        if dec <= 4:
            tol = max(tol, 0.5 * 10 ** (-dec) + 1e-9)
        if abs(x - y) > tol:
            diffs.append(f"{f}: {x} vs {y}")
    return not diffs, diffs


def dedup_and_conflicts(records: list[dict], ctx: Ctx) -> list[dict]:
    conflicts: list[dict] = []
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r["status"] != "COMPLETED" or r["l2_accuracy"] is None and r["mrr"] is None and r["recall_at_1"] is None:
            continue
        groups[evaluation_identity(r)].append(r)
    cid = 0
    for key, rs in sorted(groups.items()):
        rs.sort(key=lambda r: (r["phase_order"], r["record_id"]))
        # cluster by metric equality
        clusters: list[list[dict]] = []
        for r in rs:
            for c in clusters:
                if _metrics_equal(c[0], r)[0]:
                    c.append(r)
                    break
            else:
                clusters.append([r])
        if len(clusters) > 1:
            cid += 1
            ident = f"C{cid:03d}"
            detail = []
            for c in clusters:
                detail.append({"records": [x["record_id"] for x in c],
                               "metrics": {f: c[0].get(f) for f in COMPARE_METRICS if c[0].get(f) is not None}})
            _, diffs = _metrics_equal(clusters[0][0], clusters[1][0])
            conflicts.append(dict(id=ident, kind="SAME_CONDITION_DIFFERENT_VALUES", canonical=rs[0]["canonical_method_name"],
                                  dataset=f"{rs[0]['dataset']} {rs[0]['dataset_group']} / {rs[0]['subset_name']}", view=rs[0]["input_view"],
                                  protocol=rs[0]["evaluation_protocol"], clusters=detail, differences=diffs,
                                  resolution="not resolved: values kept side by side; check the evaluator / config / manifest of each source"))
            for r in rs:
                r["conflict_ids"] = sorted(set((r["conflict_ids"] or []) + [ident]))
                r["verification_status"] = "CONFLICT"
        for c in clusters:
            if len(c) < 2:
                continue
            gid = "D" + short_hash([x["record_id"] for x in c], 10)
            kinds: dict[str, set] = defaultdict(set)
            for x in c:
                if x["prediction_sha256"]:
                    kinds["per-sample prediction map" if "#per_sample/" in (x["prediction_file"] or "") else "file bytes"].add(x["prediction_sha256"])
            hashes = max(kinds.values(), key=len) if kinds else set()
            primary = sorted(c, key=lambda x: (VERIF_RANK.get(x["verification_status"], 9), 0 if x["prediction_sha256"] else 1,
                                               x["phase_order"], x["record_id"]))[0]
            for x in c:
                x["duplicate_group_id"] = gid
                x["is_primary_in_duplicate_group"] = x is primary
                srcs = {json.dumps(s, sort_keys=True) for s in (x["sources"] or [])}
                for y in c:
                    for s in y["sources"] or []:
                        srcs.add(json.dumps(dict(s, reported_as=y["record_id"]), sort_keys=True))
                x["sources"] = [json.loads(s) for s in sorted(srcs)]
            if len(hashes) > 1:
                cid += 1
                ident = f"C{cid:03d}"
                conflicts.append(dict(id=ident, kind="SAME_METRICS_DIFFERENT_PREDICTIONS", canonical=c[0]["canonical_method_name"],
                                      dataset=f"{c[0]['dataset']} {c[0]['dataset_group']}", view=c[0]["input_view"],
                                      protocol=c[0]["evaluation_protocol"],
                                      clusters=[{"records": [x["record_id"] for x in c],
                                                 "prediction_sha256": sorted(hashes)}], differences=["prediction hashes differ"],
                                      resolution="treated as one result for the leaderboards (equal metrics); predictions are not byte-identical"))
                for x in c:
                    x["conflict_ids"] = sorted(set((x["conflict_ids"] or []) + [ident]))
    for r in records:
        if r["duplicate_group_id"] is None:
            r["is_primary_in_duplicate_group"] = True
    # adapter discrepancies (n mismatch, label swaps ...)
    for d in ctx.discrepancies:
        cid += 1
        conflicts.append(dict(id=f"C{cid:03d}", kind=d["kind"], canonical=d.get("arm"), dataset=d.get("phase"), view=None,
                              protocol=None, clusters=[{"source": d.get("source"), "key": d.get("key")}],
                              differences=[d["detail"]], resolution=d.get("resolution", "recorded; the source value is kept")))
    # naming collisions: one local id, several configurations
    by_id: dict[str, set] = defaultdict(set)
    for r in records:
        base = re.sub(r"(@top|@side|\[24\]|-folder|-legacy|-devcheck|-small30)$", "", r["original_method_id"])
        by_id[base].add((r["phase"], r["canonical_method_name"]))
    for base, s in sorted(by_id.items()):
        canons = {c for _, c in s}
        phases = {p for p, _ in s}
        if len(canons) > 1 and len(phases) > 1:
            cid += 1
            conflicts.append(dict(id=f"C{cid:03d}", kind="SAME_LOCAL_ID_DIFFERENT_METHODS", canonical=base, dataset=None, view=None,
                                  protocol=None, clusters=[{"phase": p, "canonical": c} for p, c in sorted(s)],
                                  differences=[f"local id {base} names {len(canons)} different configurations across {len(phases)} phases"],
                                  resolution="informational: experiment_id carries the phase namespace; never merge by local id"))
    # definitional differences: same method/data/view, eval-type vs raw KB-type ranking metrics
    by_cond: dict[tuple, list] = defaultdict(list)
    for r in records:
        if r["status"] == "COMPLETED" and r["recall_at_10"] is not None:
            by_cond[(r["canonical_method_name"], r["dataset_group"], r["subset_name"], r["input_view"], r["method_config_hash"])].append(r)
    for k, rs in sorted(by_cond.items()):
        bases = defaultdict(set)
        for r in rs:
            bases[r["metric_type_basis"]].add(round(r["recall_at_10"], 4))
        if "EVAL_TYPE" in bases and "KB_TYPE" in bases and bases["EVAL_TYPE"] != bases["KB_TYPE"]:
            cid += 1
            conflicts.append(dict(id=f"C{cid:03d}", kind="TAXONOMY_DEFINITION_DIFFERENCE", canonical=k[0], dataset=f"{k[1]} / {k[2]}", view=k[3],
                                  protocol="EVAL_TYPE vs KB_TYPE", clusters=[{"EVAL_TYPE R@10": sorted(bases["EVAL_TYPE"]),
                                                                            "KB_TYPE R@10": sorted(bases["KB_TYPE"])}],
                                  differences=["R@10 differs between the mapped evaluation-type and the raw KB-type ranking"],
                                  resolution="expected: bp1_taxonomy_v1 merges two KB types into one evaluation type; both kept as separate evaluation records"))
    # R@1 vs L2 consistency for direct rankings on the eval-type basis
    for r in records:
        if (r["status"] == "COMPLETED" and r["metric_type_basis"] == "EVAL_TYPE" and r["recall_at_1"] is not None
                and r["l2_accuracy"] is not None and r["candidate_space"] in ("KB94", "KB94_DEV_SEEN24", "G3_112")
                and abs(r["recall_at_1"] - r["l2_accuracy"]) > 1e-6):
            cid += 1
            conflicts.append(dict(id=f"C{cid:03d}", kind="R1_NOT_EQUAL_L2", canonical=r["canonical_method_name"], dataset=r["dataset_group"],
                                  view=r["input_view"], protocol=r["evaluation_protocol"], clusters=[{"record": r["record_id"]}],
                                  differences=[f"R@1 {r['recall_at_1']} vs L2 {r['l2_accuracy']}"],
                                  resolution="check: for a direct ranking R@1 should equal L2 accuracy"))
            r["conflict_ids"] = sorted(set((r["conflict_ids"] or []) + [conflicts[-1]["id"]]))
    return conflicts


def set_leaderboard(records: list[dict]) -> None:
    for r in records:
        if r["leaderboard_eligible"] is False and r["leaderboard_exclusion_reason"]:
            continue
        reason = None
        if r["status"] != "COMPLETED":
            reason = f"status {r['status']}"
        elif r["is_oracle"]:
            reason = "ORACLE"
        elif r["experiment_role"] == "ENGINEERING_TEST":
            reason = "engineering test"
        elif r["verification_status"] in ("CONFLICT",):
            reason = "unresolved conflict"
        elif r["l2_accuracy"] is None and r["mrr"] is None:
            reason = "no main metric"
        elif not r["is_primary_in_duplicate_group"]:
            reason = "duplicate of another source's record (same run)"
        r["leaderboard_eligible"] = reason is None
        r["leaderboard_exclusion_reason"] = reason


# ---------------------------------------------------------------------------------------------- cross checks
def _find_number(o: Any, val: float, tol: float = 1e-6, depth: int = 0) -> bool:
    if depth > 6:
        return False
    if isinstance(o, (int, float)) and not isinstance(o, bool):
        return abs(o - val) <= tol
    if isinstance(o, dict):
        return any(_find_number(v, val, tol, depth + 1) for v in o.values())
    if isinstance(o, list):
        return any(_find_number(v, val, tol, depth + 1) for v in o[:50])
    return False


def cross_check(records: list[dict], L: Locator, n: int = 20, seed: int = 20261211) -> list[dict]:
    pool = [r for r in records if r["status"] == "COMPLETED" and r["l2_accuracy"] is not None and r["source_file"]]
    rnd = random.Random(seed)
    sample = rnd.sample(sorted(pool, key=lambda r: r["record_id"]), min(n, len(pool)))
    return [check_one(r, L) for r in sample]


def check_one(r: dict, L: Locator) -> dict:
    res = dict(record_id=r["record_id"], l2=r["l2_accuracy"], source=r["source_file"], key=r["source_line_or_json_key"], checks=[])
    src = r["source_file"]
    if src.endswith(".json"):
        o = L._json(src)
        sub = o
        for part in (r["source_line_or_json_key"] or "").split("/"):
            if part and isinstance(sub, dict):
                sub = sub.get(part, sub)
        ok = _find_number(sub, r["l2_accuracy"]) or _find_number(sub, r["l2_accuracy"], 1e-4)
        res["checks"].append(dict(kind="json value at key", ok=bool(ok)))
    else:
        txt = L.text(src) or ""
        pct = f"{100 * r['l2_accuracy']:.1f}"
        frac = f"{r['l2_accuracy']:.3f}"
        res["checks"].append(dict(kind="value in report", ok=(pct in txt or frac in txt)))
    for s in r["sources"] or []:
        loc = s.get("source_file")
        if loc and loc != src and loc.endswith(".md"):
            txt = L.text(loc) or ""
            pct = f"{100 * r['l2_accuracy']:.1f}"
            res["checks"].append(dict(kind=f"value {pct}% mentioned in {loc} (optional)", ok=pct in txt))
    pf = r["prediction_file"] or ""
    if pf and "#per_sample/" in pf:
        loc, _, arm = pf.partition("#per_sample/")
        ps = (L._json(loc) or {}).get("per_sample", {}).get(arm.split("@")[0] if arm not in (L._json(loc) or {}).get("per_sample", {}) else arm)
        if isinstance(ps, dict) and ps and all(isinstance(v, dict) and "rank" in v for v in ps.values()):
            acc = sum(1 for v in ps.values() if v.get("rank") == 1) / len(ps)
            res["checks"].append(dict(kind=f"L2 recomputed from {len(ps)} per-sample predictions (GT rank == 1): {acc:.6f}",
                                      ok=abs(acc - r["l2_accuracy"]) <= 1e-6))
    elif pf:
        res["checks"].append(dict(kind="prediction artifact exists", ok=L.exists(pf)))
    for s in r["sources"] or []:
        pass
    res["ok"] = all(c["ok"] for c in res["checks"] if not c["kind"].startswith("value "))
    res["all_ok"] = all(c["ok"] for c in res["checks"])
    return res


def verify_predictions(records: list[dict], L: Locator, ctx: Ctx) -> dict[str, int]:
    """Recompute L2 from the stored per-sample predictions (GT rank == 1) for every record that has them."""
    n_ok = n_bad = 0
    for r in records:
        pf = r["prediction_file"] or ""
        if "#per_sample/" not in pf or r["l2_accuracy"] is None:
            continue
        loc, _, arm = pf.partition("#per_sample/")
        block = (L._json(loc) or {}).get("per_sample", {})
        ps = block.get(arm) if arm in block else block.get(arm.split("@")[0])
        if not isinstance(ps, dict) or not ps or not all(isinstance(v, dict) and "rank" in v for v in ps.values()):
            continue
        acc = sum(1 for v in ps.values() if v.get("rank") == 1) / len(ps)
        if abs(acc - r["l2_accuracy"]) <= 1e-6:
            n_ok += 1
            r["notes"] = ((r["notes"] + "; ") if r["notes"] else "") + f"L2 recomputed from {len(ps)} per-sample predictions: match"
        else:
            n_bad += 1
            ctx.discrepancies.append(dict(kind="PREDICTION_RECOMPUTE_MISMATCH", phase=r["phase"], arm=r["record_id"], source=loc,
                                          key=f"per_sample/{arm}", detail=f"recomputed L2 {acc:.6f} vs reported {r['l2_accuracy']}"))
    return dict(recomputed_match=n_ok, recomputed_mismatch=n_bad)


def rehash_sources(L: Locator) -> list[dict]:
    """Re-read every hashed source from disk (no cache) and compare with the hash taken when it was read."""
    out = []
    for loc, ent in sorted(L.entries.items()):
        if not ent.sha256:
            continue
        p = L.path(loc)
        if p is None:
            continue
        try:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            h = None
        if h != ent.sha256:
            out.append(dict(location=loc, before=ent.sha256, after=h))
    return out


# ------------------------------------------------------------------------------------------------------ build
def build(out_dir: Path, repo_root: Path | None = None) -> dict[str, Any]:
    import importlib

    L = Locator(repo_root)
    ctx = Ctx(L)
    for name in ADAPTERS:
        importlib.import_module(f"{__package__}.adapters.{name}").ingest(ctx)
    standard = import_standard_summaries(ctx)
    records = ctx.records
    for r in records:
        for k in list(r):
            r[k] = _round(r[k])
        finalize_ids(r)
    # previous build (incremental): carry over records whose sources disappeared, flag changed values
    prev_path = out_dir / "experiment_registry.json"
    carried, changed, dropped, resolved = [], [], [], []
    if prev_path.exists():
        try:
            prev = json.loads(prev_path.read_text())
        except ValueError:
            prev = {}
        cur = {r["record_id"]: r for r in records}
        for pr in prev.get("records", []):
            rid = pr.get("record_id")
            if rid not in cur:
                srcf = pr.get("source_file")
                if srcf and L.exists(srcf):
                    dropped.append(rid)   # the source is still there: the adapter now names this result differently
                    continue
                if not srcf and pr.get("status") != "COMPLETED":
                    resolved.append(rid)  # a placeholder no adapter emits any more (the result arrived): nothing to carry
                    continue
                rec = empty_record()
                rec.update({k: v for k, v in pr.items() if k in rec})
                rec["notes"] = ((rec.get("notes") or "") + " [carried over from the previous registry build: source not found now]").strip()
                rec["leaderboard_eligible"] = False
                rec["leaderboard_exclusion_reason"] = "carried over (source no longer available)"
                carried.append(rec)
            else:
                a = cur[rid]
                for f in COMPARE_METRICS:
                    if pr.get(f) is not None and a.get(f) is not None and abs(pr[f] - a[f]) > 1e-9:
                        changed.append(dict(record_id=rid, field=f, previous=pr[f], now=a[f]))
        records.extend(carried)
        for c in changed:
            ctx.discrepancies.append(dict(kind="VALUE_CHANGED_SINCE_PREVIOUS_BUILD", phase=c["record_id"].split(":")[0],
                                          arm=c["record_id"], source=None, key=c["field"],
                                          detail=f"{c['field']}: previous {c['previous']} -> now {c['now']}",
                                          resolution="both values recorded here; the registry shows the current source value"))
    pred_check = verify_predictions(records, L, ctx)
    ids = Counter(r["record_id"] for r in records)
    dup_ids = [k for k, v in ids.items() if v > 1]
    if dup_ids:
        raise RuntimeError(f"duplicate record ids: {dup_ids[:5]}")
    conflicts = dedup_and_conflicts(records, ctx)
    set_leaderboard(records)
    discovered = discover(ctx)
    prev_manifest = out_dir / "source_manifest.json"
    if prev_manifest.exists():
        try:
            pm = {e["location"]: e for e in json.loads(prev_manifest.read_text()).get("sources", [])}
        except (ValueError, KeyError):
            pm = {}
        for loc, ent in L.entries.items():
            p = pm.get(loc)
            # only differences are stored, so a rebuild over unchanged sources reproduces the same bytes
            ent.change_status = "NEW_SINCE_PREVIOUS_BUILD" if p is None else (None if p.get("sha256") == ent.sha256 else "CHANGED_SINCE_PREVIOUS_BUILD")
    records.sort(key=lambda r: (r["phase_order"], r["phase"], r["record_id"]))
    errors = {r["record_id"]: validate_record(r) for r in records}
    errors = {k: v for k, v in errors.items() if v}
    checks = cross_check(records, L)
    rehash = rehash_sources(L)
    result = dict(records=records, conflicts=conflicts, missing=ctx.missing, notes=ctx.notes, discovered=discovered,
                  standard_imports=standard, carried_over=[r["record_id"] for r in carried], changed=changed, dropped_ids=dropped,
                  resolved_placeholders=resolved,
                  validation_errors=errors, cross_checks=checks, rehash_mismatches=rehash, locator=L,
                  prediction_check=pred_check)
    return result


# ------------------------------------------------------------------------------------------------- outputs
def method_registry(records: list[dict]) -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by[r["canonical_method_name"]].append(r)
    out = []
    for name in sorted(by):
        rs = by[name]
        c = CANON.get(name)
        cfgs = sorted({r["method_config_hash"] for r in rs})
        out.append(dict(
            canonical_method_name=name, method_family=rs[0]["method_family"],
            description=(c or {}).get("description") or rs[0]["method_description"],
            cross_phase_canonical=c is not None,
            aliases=sorted({f"{r['phase']}:{r['original_method_id']}" for r in rs}),
            method_config_hash=cfgs, phases=sorted({r["phase"] for r in rs}, key=lambda p: PHASES.get(p, {}).get("order", 99)),
            kb_versions=sorted({r["kb_version"] or "?" for r in rs}), candidate_spaces=sorted({r["candidate_space"] or "?" for r in rs}),
            views=sorted({r["input_view"] or "?" for r in rs}), n_records=len(rs),
            components={k: rs[0][k] for k in ("image_encoder", "text_encoder", "vlm_model", "global_i2i", "global_i2t", "text_representation",
                                               "query_roi_method", "reference_roi_method", "local_patch_matching", "fusion_method", "rrf_k",
                                               "reranking_method", "candidate_generator", "candidate_top_k", "training_regime")
                        if rs[0][k] is not None},
        ))
    return out


def to_yaml(obj: Any, indent: int = 0) -> str:
    """Small deterministic YAML emitter (no dependency)."""
    sp = "  " * indent

    def scalar(v):
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        s = str(v)
        if s == "" or re.search(r"[:#\[\]{},&*!|>'\"%@`]|^\s|\s$|^(yes|no|true|false|null|on|off)$", s, re.I) or s[0] in "-?":
            return json.dumps(s, ensure_ascii=False)
        return s
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{sp}{scalar(k)}:")
                lines.append(to_yaml(v, indent + 1))
            else:
                lines.append(f"{sp}{scalar(k)}: {scalar(v) if not isinstance(v, (dict, list)) else ('{}' if isinstance(v, dict) else '[]')}")
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, dict) and v:
                first = True
                for k, x in v.items():
                    pre = f"{sp}- " if first else f"{sp}  "
                    first = False
                    if isinstance(x, (dict, list)) and x:
                        lines.append(f"{pre}{scalar(k)}:")
                        lines.append(to_yaml(x, indent + 2))
                    else:
                        lines.append(f"{pre}{scalar(k)}: {scalar(x) if not isinstance(x, (dict, list)) else ('{}' if isinstance(x, dict) else '[]')}")
            else:
                lines.append(f"{sp}- {scalar(v)}")
    return "\n".join(l for l in lines if l != "")


def csv_text(records: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(FIELD_NAMES)
    for r in records:
        row = []
        for f in FIELD_NAMES:
            v = r.get(f)
            if v is None:
                row.append("")
            elif isinstance(v, (dict, list)):
                row.append(json.dumps(v, sort_keys=True, ensure_ascii=False))
            elif isinstance(v, bool):
                row.append("true" if v else "false")
            else:
                row.append(v)
        w.writerow(row)
    return buf.getvalue()


def summary(res: dict) -> dict[str, Any]:
    recs = res["records"]
    done = [r for r in recs if r["status"] == "COMPLETED"]
    prim = [r for r in done if r["is_primary_in_duplicate_group"]]
    runs = {r["run_identity_key"] for r in prim}
    strict_top = [r for r in prim if r["input_view"] == "TOPCAM_ONLY" and r["is_strict_single_view"]]
    test_top = [r for r in strict_top if r["dataset_group"] == "test_v2" and r["subset_name"] == "all"]
    dev_top = [r for r in strict_top if r["dataset_group"] == "dev_v2" and r["subset_name"] == "all"]
    return dict(
        registry_version=REGISTRY_VERSION, schema_version=RESULT_SCHEMA_VERSION,
        n_evaluation_records=len(recs), n_completed_records=len(done),
        n_unique_evaluations_after_dedup=len(prim),
        n_duplicate_records=len(done) - len(prim),
        n_independent_runs=len(runs),
        n_method_configurations=len({r["method_config_hash"] for r in recs}),
        n_canonical_methods=len({r["canonical_method_name"] for r in recs}),
        n_cross_phase_canonical_methods=len({r["canonical_method_name"] for r in recs if r["canonical_method_name"] in CANON}),
        n_phases=len({r["phase"] for r in recs}),
        phases=sorted({r["phase"] for r in recs}, key=lambda p: PHASES.get(p, {}).get("order", 99)),
        datasets=dict(Counter(f"{r['dataset']} / {r['dataset_group']}" for r in done)),
        by_status=dict(Counter(r["status"] for r in recs)),
        by_verification=dict(Counter(r["verification_status"] for r in recs)),
        by_role=dict(Counter(r["experiment_role"] for r in recs)),
        by_view=dict(Counter(r["input_view"] for r in recs)),
        n_strict_topcam_records=len(strict_top),
        n_test_v2_topcam_methods=len({r["canonical_method_name"] for r in test_top}),
        n_dev_v2_topcam_methods=len({r["canonical_method_name"] for r in dev_top}),
        n_conflicts=len(res["conflicts"]), conflicts_by_kind=dict(Counter(c["kind"] for c in res["conflicts"])),
        n_missing_assets=len(res["missing"]), n_sources=len(res["locator"].entries),
        n_discovered_unparsed=len(res["discovered"]), n_validation_errors=len(res["validation_errors"]),
        cross_check=dict(n=len(res["cross_checks"]), required_checks_ok=sum(c["ok"] for c in res["cross_checks"]),
                         all_checks_ok=sum(c["all_ok"] for c in res["cross_checks"])),
        n_source_hash_mismatches=len(res["rehash_mismatches"]),
        prediction_recompute=res.get("prediction_check"),
        n_leaderboard_eligible=sum(1 for r in recs if r["leaderboard_eligible"]),
    )


def write_outputs(res: dict, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    L: Locator = res["locator"]
    recs = res["records"]
    summ = summary(res)
    checkouts = L.checkouts()
    head = json.dumps(dict(registry_version=REGISTRY_VERSION, schema_version=RESULT_SCHEMA_VERSION, checkouts=checkouts),
                      ensure_ascii=False)[:-1]
    body = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in recs)
    (out_dir / "experiment_registry.json").write_text(head + ', "records": [\n' + body + "\n]}\n")   # one record per line
    (out_dir / "experiment_registry.csv").write_text(csv_text(recs))
    (out_dir / "experiment_registry.schema.json").write_text(json.dumps(json_schema(), indent=1) + "\n")
    (out_dir / "method_registry.yaml").write_text(
        "# SurgIR Experiment Registry - method registry (generated; do not edit by hand)\n"
        "# cross_phase_canonical = true: one configuration that recurs across phases under different local ids;\n"
        "# the aliases list every phase:arm id that reports it. Local ids repeat across phases: never merge by id.\n"
        + to_yaml({"methods": method_registry(recs)}) + "\n")
    manifest = dict(checkouts=checkouts, sources=L.manifest(), missing_assets=res["missing"],
                    discovered_unparsed=res["discovered"], standard_imports=res["standard_imports"],
                    resolved_placeholders=res.get("resolved_placeholders") or [], rehash_mismatches=res["rehash_mismatches"])
    (out_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    full = dict(summ, conflicts=res["conflicts"], cross_checks=res["cross_checks"])
    (out_dir / "registry_summary.json").write_text(json.dumps(full, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    return summ
