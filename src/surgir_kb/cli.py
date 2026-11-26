"""SurgIR-KB command line. Every pipeline stage is an independent sub-command.

    surgir-kb discover   --source all --targets milestone1 [--limit N]
    surgir-kb acquire    --source all [--targets milestone1] [--limit N] [--refresh]
    surgir-kb reparse    --source all                       (offline: raw -> processed)
    surgir-kb pdf        [--download] [--max-pages N]       (KLS Martin official PDF catalog)
    surgir-kb images     download|qc|all [--source all] [--limit N]
    surgir-kb normalize                                     (taxonomy, names, specs, variants, facts)
    surgir-kb parts                                         (official detail images -> part records)
    surgir-kb llm        --task attributes|parts|roles [--dry-run|--execute] [--limit N]
    surgir-kb vision     embed|index|confusables|all            (frozen DINOv2 + FAISS)
    surgir-kb vsearch    --image-id ID | --image PATH [--index global|part] [--k N]
    surgir-kb discriminate
    surgir-kb cards                                         (build + schema-validate all cards)
    surgir-kb validate
    surgir-kb audit                                         (UFG-SIC / HOSPI-Tools coverage)
    surgir-kb report
    surgir-kb pipeline   [--vision]                         (normalize -> parts -> [vision] -> ... -> report)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .common.core import load_config, setup_logging

log = logging.getLogger("surgir_kb.cli")
SOURCES = ["aesculap", "sklar", "kls_martin"]


def _sources(arg: str) -> list[str]:
    return SOURCES if arg in (None, "all") else [s.strip() for s in arg.split(",")]


def cmd_discover(cfg, a):
    from .collectors import get_adapter
    out = {}
    if a.urls:
        from pathlib import Path
        urls = [l.strip() for l in Path(a.urls).read_text().splitlines() if l.strip() and not l.startswith("#")]
        for s in _sources(a.source):
            out[s] = get_adapter(s, cfg).add_urls(urls, a.targets)
        print(json.dumps({"added": out}, indent=2))
        return
    for s in _sources(a.source):
        sel = get_adapter(s, cfg).discover(a.targets, a.limit)
        out[s] = len(sel)
    print(json.dumps({"selected": out}, indent=2))


def cmd_acquire(cfg, a):
    from .collectors import get_adapter
    out = {}
    for s in _sources(a.source):
        out[s] = get_adapter(s, cfg).acquire(a.targets, a.limit, a.refresh)
    print(json.dumps(out, indent=2))


def cmd_reparse(cfg, a):
    from .collectors import get_adapter
    print(json.dumps({s: get_adapter(s, cfg).reparse() for s in _sources(a.source)}, indent=2))


def cmd_pdf(cfg, a):
    from .parsers.pdf_catalog import run_pdf_stage
    print(json.dumps(run_pdf_stage(cfg, download=a.download, max_pages=a.max_pages), indent=2))


def cmd_images(cfg, a):
    from .image_processing.pipeline import run_images
    print(json.dumps(run_images(cfg, a.action, _sources(a.source), a.limit), indent=2))


def cmd_normalize(cfg, a):
    from .normalization.pipeline import run_normalize
    print(json.dumps(run_normalize(cfg), indent=2))


def cmd_parts(cfg, a):
    from .knowledge_extraction.parts import run_parts
    print(json.dumps(run_parts(cfg), indent=2))


def cmd_llm(cfg, a):
    from .knowledge_extraction.llm_tasks import run_llm_task
    print(json.dumps(run_llm_task(cfg, a.task, execute=a.execute, limit=a.limit), indent=2))


def cmd_vision(cfg, a):
    from .vision.index import run_vision
    print(json.dumps(run_vision(cfg, a.action), indent=2))


def cmd_vsearch(cfg, a):
    import numpy as np
    from .vision.embed import encode_query, out_dir, vision_config
    from .vision.index import load_rows, search
    rows = load_rows(a.index)
    if a.image_id:
        ids = [r["view_id"] for r in rows]
        if a.image_id not in ids:
            raise SystemExit(f"{a.image_id} not in the {a.index} index")
        q = np.load(out_dir(vision_config()) / f"{a.index}_vectors.npy")[ids.index(a.image_id)]
    else:
        q = encode_query(a.image)
    for i, s in search(a.index, q, a.k)[0]:
        r = rows[i]
        print(f"{s:.3f}  {r['view_id']}  {r['image_role']:20s} {','.join(t.replace('type:', '') for t in r['type_ids'])}  {','.join(r['product_ids'][:3])}")


def cmd_discriminate(cfg, a):
    from .discriminative_mining.mining import run_discriminative
    print(json.dumps(run_discriminative(cfg), indent=2))


def cmd_cards(cfg, a):
    from .knowledge_extraction.cards import run_cards
    print(json.dumps(run_cards(cfg), indent=2))


def cmd_validate(cfg, a):
    from .validation.checks import run_validation
    res = run_validation(cfg)
    print(json.dumps(res["summary"], indent=2))
    if a.strict and res["summary"]["n_errors"]:
        sys.exit(1)


def cmd_audit(cfg, a):
    from .audit.coverage import run_audit
    print(json.dumps(run_audit(cfg), indent=2))


def cmd_report(cfg, a):
    from .validation.report import run_report
    print(json.dumps(run_report(cfg), indent=2))


def cmd_pipeline(cfg, a):
    steps = [cmd_normalize, cmd_parts] + ([cmd_vision] if getattr(a, "vision", False) else []) + \
            [cmd_discriminate, cmd_cards, cmd_validate, cmd_audit, cmd_report]
    for st in steps:
        log.info("=== %s", st.__name__.replace("cmd_", ""))
        st(cfg, argparse.Namespace(strict=False, action="all"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="surgir-kb", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append", default=[], help="extra YAML config deep-merged over configs/default.yaml")
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("discover"); s.add_argument("--source", default="all"); s.add_argument("--targets", default="milestone1")
    s.add_argument("--urls", help="file with explicit official product URLs (added to the selection under --targets)")
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_discover)
    s = sub.add_parser("acquire"); s.add_argument("--source", default="all"); s.add_argument("--targets")
    s.add_argument("--limit", type=int); s.add_argument("--refresh", action="store_true"); s.set_defaults(fn=cmd_acquire)
    s = sub.add_parser("reparse"); s.add_argument("--source", default="all"); s.set_defaults(fn=cmd_reparse)
    s = sub.add_parser("pdf"); s.add_argument("--download", action="store_true"); s.add_argument("--max-pages", type=int)
    s.set_defaults(fn=cmd_pdf)
    s = sub.add_parser("images"); s.add_argument("action", choices=["download", "qc", "all"]); s.add_argument("--source", default="all")
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_images)
    s = sub.add_parser("normalize"); s.set_defaults(fn=cmd_normalize)
    s = sub.add_parser("parts"); s.set_defaults(fn=cmd_parts)
    s = sub.add_parser("llm"); s.add_argument("--task", choices=["attributes", "parts", "roles"], required=True)
    g = s.add_mutually_exclusive_group(); g.add_argument("--dry-run", dest="execute", action="store_false")
    g.add_argument("--execute", dest="execute", action="store_true"); s.set_defaults(execute=False)
    s.add_argument("--limit", type=int, default=5); s.set_defaults(fn=cmd_llm)
    s = sub.add_parser("vision"); s.add_argument("action", choices=["embed", "index", "confusables", "all"]); s.set_defaults(fn=cmd_vision)
    s = sub.add_parser("vsearch"); g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--image-id"); g.add_argument("--image", help="path of a query image (utility; never added to the KB)")
    s.add_argument("--index", choices=["global", "part"], default="global"); s.add_argument("--k", type=int, default=10)
    s.set_defaults(fn=cmd_vsearch)
    s = sub.add_parser("discriminate"); s.set_defaults(fn=cmd_discriminate)
    s = sub.add_parser("cards"); s.set_defaults(fn=cmd_cards)
    s = sub.add_parser("validate"); s.add_argument("--strict", action="store_true"); s.set_defaults(fn=cmd_validate)
    s = sub.add_parser("audit"); s.set_defaults(fn=cmd_audit)
    s = sub.add_parser("report"); s.set_defaults(fn=cmd_report)
    s = sub.add_parser("pipeline"); s.add_argument("--offline", action="store_true", default=True)
    s.add_argument("--vision", action="store_true", help="also (re)embed new views with the frozen DINOv2 encoder and rebuild FAISS indices")
    s.set_defaults(fn=cmd_pipeline)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    setup_logging(a.log_level)
    cfg = load_config(*a.config)
    a.fn(cfg, a)


if __name__ == "__main__":
    main()
