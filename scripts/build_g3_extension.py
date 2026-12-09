#!/usr/bin/env python3
"""KB-E4/E5 (G3 extension): leakage audit, coverage, representative selection and the kb_v1_extended_g3 overlay.

    python scripts/build_g3_extension.py leakage            # hash-level leakage audit of every downloaded G3 image
    python scripts/build_g3_extension.py build [--device auto|mps|cpu|cuda] [--no-encode]
    python scripts/build_g3_extension.py smoke              # compatibility smoke test (KB reference images only)

`build` reads the image review (data/kb_extension_g3/review/image_review.jsonl), selects representatives with the frozen
FineG rule (DINOv2), encodes the extension with the frozen SigLIP2 settings (local files only) and writes
SurgIR_Bench/knowledge/kb_v1_extended_g3/. The KB v1 base is referenced by hash and never rewritten. Models are loaded
from local files only (HF_HUB_OFFLINE=1 is set here).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import read_jsonl  # noqa: E402
from surgir_kb.kb_extension_g3 import DATA_DIR, build, leakage, smoke  # noqa: E402
from surgir_kb.kb_extension_g3.sources import g3_config, load_registry  # noqa: E402
from surgir_kb.kb_extension_g3.visual import reference_records  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["leakage", "build", "smoke"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-encode", action="store_true")
    a = ap.parse_args()
    if a.step == "leakage":
        refs = reference_records(g3_config(), read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl"), load_registry())
        res = leakage.run(refs)
        print(json.dumps({k: v for k, v in res.items() if k != "candidates"}, indent=1))
    elif a.step == "build":
        res = build.build(device=a.device, encode=not a.no_encode)
        print(json.dumps({k: v for k, v in res.items() if k not in ("manifest", "detail")}, indent=1, default=str))
    else:
        print(json.dumps(smoke.run(device=a.device), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
