#!/usr/bin/env python3
"""KB-E1 (G3 extension): source accessibility check, discovery and acquisition.

    python scripts/collect_g3_sources.py check      # robots.txt + one landing page per registered source (PDFs: HEAD only)
    python scripts/collect_g3_sources.py discover   # KB v1 discovery lists + KB v1 products + KLS bone categories + local PDFs
    python scripts/collect_g3_sources.py acquire    # selected official product pages + their images (G3-S01..S03 only)

Every request goes through the KB v1 PoliteFetcher (robots per hop, allow-list, delay, no bypass) with storage under
data/kb_extension_g3/. Sources that are pending permission are never downloaded or extracted.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.kb_extension_g3 import acquire, discovery, sources  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "discover", "acquire"])
    ap.add_argument("--no-kls-crawl", action="store_true")
    ap.add_argument("--per-type-source", type=int, default=6)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.step == "check":
        res = sources.check_access(sources.load_registry())
        print(json.dumps({k: [{x: r.get(x) for x in ("url", "robots", "http", "method", "error")} for r in v] for k, v in res.items()}, indent=1))
    elif a.step == "discover":
        res = discovery.run(crawl_kls=not a.no_kls_crawl)
        print(json.dumps(sorted([[t, s, n] for (t, s), n in Counter((r["type_id"], r["source"]) for r in res["candidates"]).items()])))
        print("local PDF lines:", len(res["local_pdf_hits"]))
    else:
        print(json.dumps(acquire.run(per_type_source=a.per_type_source), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
