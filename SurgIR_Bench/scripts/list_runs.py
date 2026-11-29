#!/usr/bin/env python3
"""List experiment runs with the settings that tell them apart (to pick run directories for compare_runs.py).

  python scripts/list_runs.py                       # every run under results/
  python scripts/list_runs.py --exp E4 --min-samples 30
  python scripts/list_runs.py --exp E1 E3 --backend local

One line per run: path, status, samples, failed samples (inference errors / missing: resume the run to retry them),
evaluated or not, transformers version and Python env, prompt version, thinking / decoding, overlays and the method
settings (E2 query mode / builder, E3 top_m / augmentation, E4 mode / evidence / trigger policy).
Reads only experiment_metadata.json; no ground truth.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import BENCH_ROOT, read_json, rel_to_bench, resolve_path  # noqa: E402


def method_tag(m: dict) -> str:
    mp = m.get("method_params") or {}
    meth = m.get("method")
    if meth == "text_rag":
        return f"query={mp.get('query_mode')} builder={mp.get('query_builder', 'legacy_v1')}"
    if meth == "fineg_rag":
        return f"top_m={mp.get('top_m')} aug={mp.get('augmentation')}"
    if meth == "ad_vrag":
        return f"mode={mp.get('mode')} evidence={mp.get('evidence')} trigger={(mp.get('trigger') or {}).get('policy')}"
    return ""


def describe(d: Path) -> str | None:
    f = d / "experiment_metadata.json"
    if not f.is_file():
        return None
    m = read_json(f)
    pk = (m.get("runtime") or {}).get("packages") or {}
    model = m.get("model") or {}
    think = (model.get("thinking") or {}).get("effective")
    gen = m.get("generation") or {}
    dec = "sample" if gen.get("do_sample") else ("greedy" if model.get("backend") == "local" else f"T={gen.get('temperature')}")
    ov = ",".join(Path(o["path"]).stem for o in m.get("config_overlays") or []) or "-"
    ev = "evaluated" if (d / "metrics.json").is_file() else "NOT evaluated"
    c = m.get("counts") or {}
    failed = int(c.get("inference_error") or 0) + int(c.get("missing") or 0)
    pe = (m.get("runtime") or {}).get("python_env") or {}
    env = f"{pe.get('kind')}:{pe.get('name')}" if pe else "env?"
    return (f"{rel_to_bench(d)}  {m.get('status')}  {m.get('n_samples')} samples  "
            f"{'FAILED ' + str(failed) if failed else 'failed 0'}  {ev}  transformers {pk.get('transformers')} {env}  "
            f"prompt={(m.get('prompt') or {}).get('version')}  thinking={think} {dec} seed={gen.get('seed')}  overlay={ov}  "
            f"{method_tag(m)}").rstrip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(BENCH_ROOT / "results"), help="results root (default: results/)")
    ap.add_argument("--exp", nargs="+", help="experiment ids, e.g. E1 E4")
    ap.add_argument("--backend", choices=["local", "api", "mock"])
    ap.add_argument("--min-samples", type=int, default=0)
    a = ap.parse_args()
    root = resolve_path(a.root)
    n = 0
    for d in sorted(p for p in root.glob("*/*/*/*") if p.is_dir()):
        exp, backend = d.parts[-4], d.parts[-3]
        if (a.exp and exp not in a.exp) or (a.backend and backend != a.backend):
            continue
        meta = d / "experiment_metadata.json"
        if a.min_samples and (not meta.is_file() or (read_json(meta).get("n_samples") or 0) < a.min_samples):
            continue
        line = describe(d)
        print(line if line else f"{rel_to_bench(d)}  (no metadata - unfinished or empty run directory)")
        n += 1
    if not n:
        print(f"no runs under {rel_to_bench(root)}" + (f" for {' '.join(a.exp)}" if a.exp else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
