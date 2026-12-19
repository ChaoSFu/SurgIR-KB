#!/usr/bin/env python3
"""Phase 13 amendment S1: HF (local) vs SGLang parity on the same jobs (docs/phase13_amendment_sglang.md, section 4).

  python scripts/phase13_backend_parity.py --a results/phase13/main --b results/phase13/sgl [--stage A] [--views V01] [--controls]
         [--eval-a ../reports/phase13_results.json --eval-b ../reports/phase13_sgl_results.json] [--out ../reports/phase13_sglang_parity.json]

Gates (pre-registered in configs/phase13_sglang.yaml): every job of the set succeeded on both backends; identical prompt token
counts (same prompt, chat template and image resolution); SGLang parse failures and truncations at most HF's + 1 % of the calls.
Descriptive only: identical answers, per-attribute agreement of the query / reference observations and of the relation used for
scoring, the relation confusion, top-1 agreement of every method between the two backends (label-free) and, with --eval-a /
--eval-b, the recognition metrics of both. The public JSON / Markdown hold aggregates only; per-job mismatches go to <b>/parity_local.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.ccem import evidence as E  # noqa: E402
from surgir_bench.ccem import prompts as P  # noqa: E402
from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402

import phase13_prepare as PR  # noqa: E402
import run_phase13_compare as RC  # noqa: E402

MODES = ("C01", "C02", "C03")


def r4(x):
    return round(float(x), 4) if x is not None else None


def ok_rows(d: Path) -> dict:
    p = d / "compare.jsonl"
    return {r["job"]: r for r in read_jsonl(p) if r["status"] == "success"} if p.exists() else {}


def backend(d: Path) -> str | None:
    return read_json(d / "run_meta.json").get("backend", "local") if (d / "run_meta.json").exists() else None


def comps(r: dict) -> dict:
    return {f"{x['part']}.{x['attribute']}": x for x in (r.get("parsed") or {}).get("comparisons", [])}


def share(n: int, d: int):
    return r4(n / d) if d else None


def call_level(jobs: list[dict], A: dict, B: dict, man: dict, g: dict) -> tuple[dict, dict]:
    ids = [RC.job_id(j) for j in jobs]
    common = [i for i in ids if i in A and i in B]
    n = len(ids)
    tok_eq = [i for i in common if A[i].get("input_tokens") is not None and A[i].get("input_tokens") == B[i].get("input_tokens")]
    pf = {k: sum(1 for i in common if not D[i]["parsed"].get("ok")) for k, D in (("a", A), ("b", B))}
    tr = {k: sum(1 for i in common if D[i].get("finish_reason") == "length") for k, D in (("a", A), ("b", B))}
    gates = {
        "all_jobs_succeeded_on_both": {"value": len(common) == n, "jobs": n, "missing_or_failed_a": n - sum(i in A for i in ids),
                                       "missing_or_failed_b": n - sum(i in B for i in ids)},
        "input_tokens_equal": {"value": share(len(tok_eq), len(common)) is not None and share(len(tok_eq), len(common)) >= g["input_tokens_equal_share"],
                               "share": share(len(tok_eq), len(common)), "required": g["input_tokens_equal_share"]},
        "parse_failures": {"value": pf["b"] <= pf["a"] + g["max_extra_parse_failure_share"] * len(common), **pf},
        "truncated": {"value": tr["b"] <= tr["a"] + g["max_extra_truncated_share"] * len(common), **tr},
    }
    by_mode = {}
    for mode in MODES:
        cm = [i for i in common if A[i]["mode"] == mode]
        if not cm:
            continue
        both = [i for i in cm if A[i]["parsed"].get("ok") and B[i]["parsed"].get("ok")]
        q = rr = ru = rm = nq = nr = 0
        conf = Counter()
        for i in both:
            ca, cb = comps(A[i]), comps(B[i])
            card = man["cards"][A[i]["card_of"]]
            for k in sorted(set(ca) & set(cb)):
                x, y = ca[k], cb[k]
                nq += 1
                q += x["query_observation"] == y["query_observation"]
                if mode != "C01":
                    nr += 1
                    rr += x["reference_observation"] == y["reference_observation"]
                    rm += x["relation_model"] == y["relation_model"]
                ua, ub = E.relation_used(mode, x, card)[0], E.relation_used(mode, y, card)[0]
                ru += ua == ub
                conf[f"{ua}->{ub}"] += 1
        oa = [A[i]["output_tokens"] for i in cm if A[i].get("output_tokens") is not None]
        ob = [B[i]["output_tokens"] for i in cm if B[i].get("output_tokens") is not None]
        by_mode[mode] = {"calls": len(cm), "both_parsed": len(both),
                         "identical_raw_response": share(sum(A[i]["raw_response"] == B[i]["raw_response"] for i in cm), len(cm)),
                         "input_tokens_equal": share(sum(i in tok_eq for i in cm), len(cm)),
                         "mean_output_tokens": {"a": r4(sum(oa) / len(oa)) if oa else None, "b": r4(sum(ob) / len(ob)) if ob else None},
                         "attribute_agreement": {"attributes": nq, "query_observation": share(q, nq), "reference_observation": share(rr, nr),
                                                 "relation_model": share(rm, nr), "relation_used": share(ru, nq)},
                         "relation_used_confusion_a_to_b": dict(sorted(conf.items()))}
    local = {"input_tokens_mismatch": [{"job": i, "a": A[i].get("input_tokens"), "b": B[i].get("input_tokens")} for i in common if i not in tok_eq],
             "missing_or_failed_b": [i for i in ids if i not in B], "missing_or_failed_a": [i for i in ids if i not in A]}
    return {"gates": gates, "decision": "PASS" if all(v["value"] for v in gates.values()) else "FAIL", "by_mode": by_mode,
            "identical_raw_response_all": share(sum(A[i]["raw_response"] == B[i]["raw_response"] for i in common), len(common))}, local


def method_level(c: dict, man: dict, da: Path, db: Path, view: str, stage: str) -> dict:
    out = {}
    sids = {s for s, r in man["records"].items() if stage in r["stages"]}
    for m in ["M00", "M01"] + [m for m in c["methods"] if m not in ("M00", "M01")]:
        pa, pb = da / "score" / view / f"{m}.jsonl", db / "score" / view / f"{m}.jsonl"
        if not (pa.exists() and pb.exists()):
            continue
        ra = {x["sample_id"]: x["ranking"] for x in read_jsonl(pa)}
        rb = {x["sample_id"]: x["ranking"] for x in read_jsonl(pb)}
        ss = sorted(sids & set(ra) & set(rb))
        if ss:
            out[m] = {"records": len(ss), "top1_agreement": share(sum(ra[s][0] == rb[s][0] for s in ss), len(ss))}
    return out


def eval_side_by_side(ea: dict, eb: dict, view: str, stage: str) -> dict:
    ga = ((ea.get("views") or {}).get(view) or {}).get("recognition", {}).get(stage) or {}
    gb = ((eb.get("views") or {}).get(view) or {}).get("recognition", {}).get(stage) or {}
    if "methods" not in ga or "methods" not in gb:
        return {"note": "stage not evaluated on both backends"}
    keys = ("L2_acc", "correct", "corrected", "broken")
    meth = {m: {k: {"a": ga["methods"][m].get(k), "b": gb["methods"][m].get(k)} for k in keys} for m in ga["methods"] if m in gb["methods"]}
    comp = {n: {"a": ga["comparisons"][n], "b": gb["comparisons"].get(n)} for n in ga.get("comparisons", {})}
    return {"methods": meth, "comparisons": comp}


def md(res: dict) -> str:
    L = ["# Phase 13 amendment S1: HF vs SGLang parity", "", f"- a = {res['a_backend']} (`{res['a']}`), b = {res['b_backend']} (`{res['b']}`); stage {res['stage']}, views {res['views']}, "
         f"controls {res['controls']}", f"- decision: **{res['call_level']['decision']}**", "", "## Gates", "", "| gate | passed | detail |", "|---|---|---|"]
    for k, v in res["call_level"]["gates"].items():
        L.append(f"| {k} | {v['value']} | {json.dumps({x: y for x, y in v.items() if x != 'value'})} |")
    L += ["", "## Calls by mode (descriptive)", "", "| mode | calls | identical answer | prompt tokens equal | q agree | r agree | relation used agree | mean out tokens a / b |",
          "|---|---|---|---|---|---|---|---|"]
    for m, v in res["call_level"]["by_mode"].items():
        aa = v["attribute_agreement"]
        L.append(f"| {m} | {v['calls']} | {v['identical_raw_response']} | {v['input_tokens_equal']} | {aa['query_observation']} | {aa['reference_observation']} | "
                 f"{aa['relation_used']} | {v['mean_output_tokens']['a']} / {v['mean_output_tokens']['b']} |")
    for view, ml in res["method_level"].items():
        L += ["", f"## Methods, {view}: top-1 agreement between backends (label-free)", "", "| method | records | top-1 agreement |", "|---|---|---|"]
        L += [f"| {m} | {v['records']} | {v['top1_agreement']} |" for m, v in ml.items()]
    for view, ev in (res.get("evaluation") or {}).items():
        if "methods" not in ev:
            continue
        L += ["", f"## Recognition, {view}, stage {res['stage']} (a / b)", "", "| method | L2 acc | correct | corrected | broken |", "|---|---|---|---|---|"]
        for m, v in ev["methods"].items():
            L.append(f"| {m} | " + " | ".join(f"{v[k]['a']} / {v[k]['b']}" for k in ("L2_acc", "correct", "corrected", "broken")) + " |")
        L += ["", "| comparison | a | b |", "|---|---|---|"]
        L += [f"| {n} | {json.dumps(v['a'])} | {json.dumps(v['b'])} |" for n, v in ev["comparisons"].items()]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="reference tag directory (HF), e.g. results/phase13/main")
    ap.add_argument("--b", required=True, help="SGLang tag directory, e.g. results/phase13/sgl")
    ap.add_argument("--stage", default="A", choices=["A", "B"])
    ap.add_argument("--views", default="V01")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--eval-a")
    ap.add_argument("--eval-b")
    ap.add_argument("--out", default="../reports/phase13_sglang_parity.json")
    a = ap.parse_args()
    c = load_yaml(resolve_path(RC.CONFIG))
    s = load_yaml(resolve_path(RC.SGL_CONFIG))
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    da, db = resolve_path(a.a), resolve_path(a.b)
    views = [v for v in a.views.split(",") if v]
    jobs = PR.jobs(man, c, a.stage, views, list(MODES)) + (PR.jobs(man, c, "A", ["V01"], [], controls=True) if a.controls else [])
    cl, local = call_level(jobs, ok_rows(da), ok_rows(db), man, s["parity"]["gates"])
    res = {"schema": "phase13-sglang-parity/v1", "created_at": utc_now(), "amendment": s["amendment"], "git": git_info(),
           "config_sha256": sha256_file(resolve_path(RC.CONFIG)), "amendment_config_sha256": sha256_file(resolve_path(RC.SGL_CONFIG)),
           "prompt_version": P.PROMPT_VERSION, "parser_version": P.PARSER_VERSION,
           "a": a.a, "b": a.b, "a_backend": backend(da), "b_backend": backend(db), "stage": a.stage, "views": views, "controls": a.controls,
           "call_level": cl, "method_level": {v: method_level(c, man, da, db, v, a.stage) for v in views}}
    if a.eval_a and a.eval_b:
        ea, eb = read_json(resolve_path(a.eval_a)), read_json(resolve_path(a.eval_b))
        res["evaluation"] = {v: eval_side_by_side(ea, eb, v, a.stage) for v in views}
    out = resolve_path(a.out)
    write_json(out, res)
    out.with_suffix(".md").write_text(md(res))
    write_json(db / "parity_local.json", local)
    print(md(res))
    return 0 if cl["decision"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
