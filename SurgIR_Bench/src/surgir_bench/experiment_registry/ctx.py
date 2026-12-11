"""Build context passed to every adapter: the locator, the collected records, missing assets and adapter notes."""
from __future__ import annotations

from typing import Any

from .common import finalize_ids, make_record
from .methods import CANON, canon_parts
from .phases import PHASES


class Ctx:
    def __init__(self, locator):
        self.L = locator
        self.records: list[dict[str, Any]] = []
        self.missing: list[dict[str, Any]] = []     # assets that should exist but are not available locally
        self.notes: list[dict[str, Any]] = []       # adapter-level observations (also go to registry_audit.md)
        self.discrepancies: list[dict[str, Any]] = []   # raw observations later turned into conflicts

    # ---------------------------------------------------------------------------------------------- helpers
    def json(self, loc: str, phase: str) -> Any:
        if not self.L.exists(loc):
            self.L.register(loc, used_by=phase)
            self.missing_asset(phase, loc, "evaluation file not found")
            return None
        return self.L.json(loc, used_by=phase)

    def missing_asset(self, phase: str, location: str, what: str, consequence: str = "") -> None:
        self.L.register(location, used_by=phase)
        self.missing.append(dict(phase=phase, location=location, what=what, consequence=consequence))

    def note(self, phase: str, text: str) -> None:
        self.notes.append(dict(phase=phase, note=text))

    # ---------------------------------------------------------------------------------------------- records
    def add(self, phase: str, arm: str, *parts: dict[str, Any], canon: str | None = None,
            metrics: dict[str, Any] | None = None, src: str | None = None, key: str | None = None,
            more_sources: list[tuple[str, str | None]] | None = None, **fields: Any) -> dict[str, Any]:
        P = PHASES[phase]
        base: dict[str, Any] = {}
        if canon is not None:
            if canon not in CANON:
                raise KeyError(f"unknown canonical method {canon}")
            base, _ = canon_parts(canon)
        merged: dict[str, Any] = dict(base)
        for p in parts:
            merged.update({k: v for k, v in p.items()})
        merged.update(fields)
        m = dict(metrics or {})
        extra = m.pop("extra_metrics", None)
        if extra:
            ex = dict(merged.get("extra_metrics") or {})
            ex.update(extra)
            merged["extra_metrics"] = ex
        for k, v in m.items():
            if k == "n_records" and merged.get("n_records") is not None and v is not None and int(v) != int(merged["n_records"]):
                self.discrepancies.append(dict(kind="N_MISMATCH", phase=phase, arm=arm, source=src, key=key,
                                               detail=f"source n = {v}, dataset preset n = {merged['n_records']}; the source value is kept"))
                merged[k] = v
            elif merged.get(k) is None:
                merged[k] = v
        rec = make_record(merged)
        rec["phase"] = phase
        rec["phase_label"] = P["label"]
        rec["phase_order"] = P["order"]
        rec["original_method_id"] = arm
        rec["git_branch"] = rec["git_branch"] or P["branch"]
        rec["git_commit"] = rec["git_commit"] or P["results_commit"]
        rec["run_date"] = rec["run_date"] or P["date"]
        rec["protocol_file"] = rec["protocol_file"] or P.get("protocol")
        rec["report_file"] = rec["report_file"] or P.get("report")
        rec["config_file"] = rec["config_file"] or P.get("config")
        if rec["canonical_method_name"] is None:
            rec["canonical_method_name"] = f"{phase} {arm}"
        if rec["metric_unit"] is None:
            rec["metric_unit"] = "fraction (0-1)"
        if rec["status"] is None:
            rec["status"] = "COMPLETED"
        if rec["is_oracle"] is None:
            rec["is_oracle"] = rec["experiment_role"] == "ORACLE"
        srcs = []
        if src:
            ref = self.L.ref(src, key, used_by=phase,
                             status="REPORT_ONLY" if src.endswith((".md", ".csv")) else "PARSED")
            rec["source_file"] = src
            rec["source_line_or_json_key"] = key
            rec["source_sha256"] = ref["sha256"]
            rec["source_commit"] = ref["commit"]
            srcs.append(ref)
            if rec["evaluation_file"] is None and src.endswith(".json"):
                rec["evaluation_file"] = src
        for loc, k in more_sources or []:
            srcs.append(self.L.ref(loc, k, used_by=phase, status="REPORT_ONLY" if loc.endswith((".md", ".csv")) else "PARSED"))
        rec["sources"] = srcs
        if rec["verification_status"] is None:
            if rec["status"] in ("COMPLETED", "PARTIALLY_COMPLETED"):
                rec["verification_status"] = "VERIFIED_ARTIFACT" if (src or "").endswith(".json") else "VERIFIED_REPORT"
            elif rec["status"] == "RUNNING":
                rec["verification_status"] = "RUNNING"
            elif rec["status"] == "GATE_NOT_PASSED":
                rec["verification_status"] = "GATE_NOT_PASSED"
            elif rec["status"] == "BLOCKED":
                rec["verification_status"] = "BLOCKED"
            else:
                rec["verification_status"] = "NOT_AVAILABLE"
        if rec["prediction_file"] and rec["prediction_sha256"] is None and self.L.exists(rec["prediction_file"]):
            p = self.L.path(rec["prediction_file"])
            if p is not None and p.is_file():
                rec["prediction_sha256"] = self.L.sha256(rec["prediction_file"])
                self.L.register(rec["prediction_file"], used_by=phase)
            else:
                self.L.register(rec["prediction_file"], used_by=phase)
        elif rec["prediction_file"]:
            self.L.register(rec["prediction_file"], used_by=phase)
        finalize_ids(rec)
        self.records.append(rec)
        return rec

    def placeholder(self, phase: str, arm: str, *parts: dict[str, Any], status: str, why: str, **fields: Any) -> dict[str, Any]:
        """A planned / required experiment without a result (NOT_EXECUTED, SERVER_RESULT_NOT_SYNCED, GATE_NOT_PASSED...)."""
        fields.setdefault("leaderboard_eligible", False)
        fields.setdefault("leaderboard_exclusion_reason", status)
        notes = fields.pop("notes", None)
        return self.add(phase, arm, *parts, status=status, notes=(why if not notes else f"{why} {notes}"), **fields)
