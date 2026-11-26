"""Offline integration checks on the built knowledge base (skipped if the KB has not been built)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_kb_code_never_reads_evaluation_inputs():
    for py in (ROOT / "src" / "surgir_kb").rglob("*.py"):
        if "audit" in py.parts or py.name in ("core.py", "checks.py"):
            continue
        assert not re.search(r"audit_inputs|ufg_sic_structure|hospi_tools_structure|FGVC12|Hospitools", py.read_text()), py


@pytest.mark.skipif(not (ROOT / "data/knowledge_cards/product_cards.jsonl").exists(), reason="KB not built")
def test_validation_has_no_errors():
    from surgir_kb.common.core import load_config
    from surgir_kb.validation.checks import run_validation
    res = run_validation(load_config())
    assert res["summary"]["n_errors"] == 0, [i for i in res["items"] if i["level"] == "error"][:5]
    assert res["summary"]["facts_traced_to_snapshot"] == res["summary"]["facts"]


@pytest.mark.skipif(not (ROOT / "data/processed/facts.jsonl").exists(), reason="KB not built")
def test_rerun_is_idempotent(tmp_path):
    from surgir_kb.common.core import load_config, read_jsonl
    from surgir_kb.normalization.pipeline import run_normalize
    cfg = load_config()
    before = sorted(f["fact_id"] for f in read_jsonl(cfg.path("processed") / "facts.jsonl"))
    run_normalize(cfg)
    after = sorted(f["fact_id"] for f in read_jsonl(cfg.path("processed") / "facts.jsonl"))
    assert before == after and len(after) == len(set(after))


@pytest.mark.network
def test_official_robots_reachable():
    import requests
    for h in ("surgical-instruments.bbraun.com", "www.sklarcorp.com"):
        assert requests.get(f"https://{h}/robots.txt", timeout=20).status_code == 200
