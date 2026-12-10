"""Phase 9A: G3 LLM extraction preparation (no API call)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from surgir_kb.common.core import PROJECT_ROOT, read_jsonl
from surgir_kb.kb_extension_g3 import DATA_DIR
from surgir_kb.kb_extension_g3 import llm_prep as L
from surgir_kb.kb_extension_g3.sources import load_registry

HAVE_G3 = (DATA_DIR / "semantic" / "normalized_products_g3.jsonl").exists()


def test_permission_gate_follows_owner_policy_and_terms():
    p = L.llm_permission(load_registry())
    assert {p[s]["third_party_llm"] for s in ("G3-S01", "G3-S02", "G3-S03")} == {"allowed_by_owner_policy"}
    assert p["G3-S04"]["third_party_llm"] == p["G3-S05"]["third_party_llm"] == "not_allowed"       # J&J terms
    assert all(p[s]["third_party_llm"] in ("PERMISSION_BLOCKED", "UNAVAILABLE") for s in ("G3-S06", "G3-S07", "G3-S08", "G3-T01", "G3-T04"))


@pytest.mark.skipif(not HAVE_G3, reason="G3 storage not present")
def test_view_excludes_identity_review_and_never_sends_images():
    view = L.build_view(load_registry())
    review = {r["product_id"] for r in read_jsonl(DATA_DIR / "review" / "identity_decisions.jsonl") if r.get("decision") != "confirmed"}
    sent = {p["product_id"] for f in (L.VIEW / "data" / "processed" / "products").glob("*.jsonl") for p in read_jsonl(f)}
    assert sent and not sent & review and view["products"] == len(sent)
    assert read_jsonl(L.VIEW / "data" / "manifests" / "images.jsonl") == []
    assert L.VIEW.resolve().is_relative_to((PROJECT_ROOT / "data" / "kb_extension_g3_llm_v1").resolve())


def test_real_extraction_refused_without_owner_approval():
    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_g3_llm_extraction.py"), "extract"],
                       capture_output=True, text=True, env={"PYTHONPATH": str(PROJECT_ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "owner-approved" in (r.stderr + r.stdout)
