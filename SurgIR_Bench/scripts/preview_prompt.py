#!/usr/bin/env python3
"""Show exactly what a method sends to the VLM for one sample (text segments + image order), without calling a model.

  python scripts/preview_prompt.py --config configs/e3_mock.yaml --smoke
  python scripts/preview_prompt.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --sample-id ufg_minor_f7591737_09

Writes reports/prompt_preview_<sample_id>.md and a contact sheet .png (query views + reference images).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.runner import Runner, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample-id")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--description", help="E2 only: description JSON / text to use as the describe-call output (default: a generic example)")
    a = ap.parse_args()
    cfg = load_config(resolve_path(a.config), {})
    cfg["model"] = {"backend": "mock", "name": "preview"}                     # never calls a real model
    from types import SimpleNamespace
    args = SimpleNamespace(sample_id=[a.sample_id] if a.sample_id else None, tray=None, class_name=None, limit=None if (a.sample_id or a.smoke) else 1,
                           seed=None, sample_list=None, smoke=a.smoke, resume=False, run_id="__preview__", new_run=False, yes=False, no_eval=True)
    r = Runner(cfg, args)
    r._resolve_run_dir = lambda: Path("/nonexistent/__preview__")              # no run directory is created
    r.prepare()
    q = r.samples[0]
    if r.method.method_id == "text_rag":                                       # E2: two calls - show both prompts
        from surgir_bench.methods.text_rag import build_query, parse_description
        desc = a.description or json.dumps({"overall_shape": "ring handles, long slender shanks, short blades", "tip": "blunt",
                                            "curvature": "curved", "candidate_names": ["Metzenbaum scissors"]})
        parsed, clean = parse_description(desc)
        qi = build_query(parsed, clean, r.method.cfg["query_mode"], r.method.cfg["query_builder"])
        query, src = qi["query"], qi["source"] + (f", empty: {qi['empty_reason']}" if qi["empty_reason"] else "")
        docs = r.method.retrieve(query)
        ims = r.method.build_images(q)
        L = [f"# Prompt preview - {q['sample_id']} (text_rag, {cfg['experiment']['prompt_version']})", "",
             "## Call 1 (describe)", f"**[image 1: topCam, sent {ims[0].sent_size[0]}x{ims[0].sent_size[1]}]** **[image 2: sideView]**",
             "```text", r.method.describe_text.rstrip(), "```", "", "## Retrieval",
             f"description used (example, not a model output): `{desc}`", f"query ({src}): `{query}`", ""]
        L += [f"{d['rank']}. {d['card_id']} ({d['score']:.2f})" for d in docs]
        L += ["", "## Call 2 (answer)", "**[image 1: topCam] [image 2: sideView]**", "```text", r.method.answer_text(docs), "```"]
        out = resolve_path(f"reports/prompt_preview_{q['sample_id']}_e2.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(rel_to_bench(out))
        return 0
    if hasattr(r.method, "build_parts"):
        parts, roles, groups = r.method.build_parts(q)
    else:
        ims = r.method.build_images(q)
        parts, roles, groups = [*ims, r.method.build_prompt(q)], [{"view": v["view"]} for v in q["images"]], []
    L, imgs, k = [f"# Prompt preview - {q['sample_id']} ({r.method.method_id}, {cfg['experiment']['prompt_version']})", ""], [], 0
    for p in parts:
        if isinstance(p, str):
            L += ["```text", p, "```"]
        else:
            role = roles[k]
            k += 1
            imgs.append((p, role))
            L.append(f"**[image {k}: {role.get('view')}{' ' + role['type_id'] if role.get('type_id') else ''}, sent {p.sent_size[0]}x{p.sent_size[1]}]**")
    out = resolve_path(f"reports/prompt_preview_{q['sample_id']}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    from PIL import Image, ImageDraw
    h = 320
    tiles = [im.image.resize((max(1, int(im.image.width * h / im.image.height)), h)) for im, _ in imgs]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * len(tiles), h + 24), "white")
    x, d = 0, ImageDraw.Draw(sheet)
    for t, (_, role) in zip(tiles, imgs):
        sheet.paste(t, (x, 24))
        d.text((x + 4, 4), f"{role.get('view')} {role.get('type_id', '')}"[:60], fill="black")
        x += t.width + 10
    sheet.save(out.with_suffix(".png"))
    print(f"{rel_to_bench(out)}\n{rel_to_bench(out.with_suffix('.png'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
