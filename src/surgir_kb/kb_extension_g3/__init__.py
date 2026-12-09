"""G3 knowledge-base extension (docs/g3_kb_extension_protocol.md): append-only overlay on the frozen SurgIR-KB v1.

Nothing in this package writes to the KB v1 data groups (data/knowledge_cards, data/processed, data/text_knowledge,
data/manifests/images.jsonl) or to SurgIR_Bench/knowledge/fineg_kb_v1. Every output goes to data/kb_extension_g3/,
SurgIR_Bench/knowledge/kb_v1_extended_g3/ or reports/.
"""
from __future__ import annotations

from pathlib import Path

from ..common.core import PROJECT_ROOT

BENCH = PROJECT_ROOT / "SurgIR_Bench"
CONFIG_DIR = PROJECT_ROOT / "configs" / "kb_extension_g3"
DATA_DIR = PROJECT_ROOT / "data" / "kb_extension_g3"
REPORTS = PROJECT_ROOT / "reports"
ID_PREFIX = "g3:"
