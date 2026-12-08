"""Benchmark phase 1: the frozen type taxonomy (bp1_taxonomy_v1).

Type space: the 94 canonical SurgIR-KB types of candidate_kb_v1 (type id, canonical name, verified aliases). These are
the canonical L2 names used for the zero-shot vocabularies and the ids every method is scored on.

* class -> type: the existing GT class -> KB type mapping of the frozen split manifest (SurgIR-KB audit label rules,
  benchmark/splits/splits_v2_seed42_manifest.json); nothing is re-labelled. The GT L1 / L2 of each class stay as they are.
* type -> L1 (benchmark families), in this order:
  1. the L1 of the benchmark classes mapped to the type (all 95 classes; must be unique, a conflict is an error);
  2. otherwise the L1 shared by every class-mapped type of the same SurgIR-KB taxonomy family;
  3. otherwise none: the type lies outside the benchmark families, so an L1 derived from it is never correct.
* evaluation types: KB types whose names the frozen L2 normaliser cannot tell apart (a canonical name or verified alias
  of one normalises to the same form as one of the other) are scored as one evaluation type, so that a name-level
  answer can reach every evaluation type. Computed from the KB names and the normaliser only. In bp1_taxonomy_v1 this
  joins the two standard forceps types (dressing / toothed tissue forceps: both normalise to "forceps", because the
  frozen normaliser drops tooth-pattern descriptors as variant attributes). Every other type is its own evaluation type.
* name index (generative answers, evaluation side): the frozen L2 normaliser (normalization.l2_canonical with the
  frozen answer aliases) applied to the 94 canonical names and their verified aliases (first), then the benchmark L2
  names and their frozen aliases for the classes with a KB type (only forms the KB names do not define). A form that
  points to more than one evaluation type is ambiguous and never mapped. The index is built once, from the taxonomy
  only: no sample ground truth and no model output.
* dev_seen_types: the types of the classes that have dev_v2 samples (the supervised classification space).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..common import read_json, read_jsonl, sha256_file, utc_now, write_json
from ..evaluation.normalization import l2_canonical, load_aliases

VERSION = "bp1_taxonomy_v1"
DEFAULT_PATH = "benchmark/phase1_taxonomy_v1.json"
AMBIGUOUS = "__ambiguous__"


def build(split_manifest: Path, candidate_kb: Path, kb_taxonomy: Path, aliases: Path) -> dict:
    import yaml
    man = read_json(split_manifest)
    kb = read_jsonl(Path(candidate_kb) / "types.jsonl")
    kb_man = read_json(Path(candidate_kb) / "manifest.json")
    tax = yaml.safe_load(open(kb_taxonomy, encoding="utf-8"))
    family = {f"type:{t['id']}": t.get("family") for t in tax["types"]}
    al = load_aliases(Path(aliases))

    classes = {}
    for c in man["classes"]:
        if c.get("kb_type"):
            classes[c["class_id"]] = {"type_id": c["kb_type"], "L1": c["L1"], "L2": c["L2"], "eligible": c["status"] == "eligible",
                                      "dev": bool(c.get("dev_samples"))}
    class_l1 = defaultdict(set)
    for c in classes.values():
        class_l1[c["type_id"]].add(c["L1"])
    conflicts = {t: sorted(s) for t, s in class_l1.items() if len(s) > 1}
    if conflicts:
        raise SystemExit(f"types mapped from classes of different L1: {conflicts}")
    fam_l1 = defaultdict(set)
    for t, s in class_l1.items():
        fam_l1[family.get(t)] |= s

    types = []
    for r in sorted(kb, key=lambda r: r["type_id"]):
        t = r["type_id"]
        if t in class_l1:
            l1, src = next(iter(class_l1[t])), "benchmark_class"
        elif len(fam_l1.get(family.get(t), ())) == 1:
            l1, src = next(iter(fam_l1[family.get(t)])), "kb_family"
        else:
            l1, src = None, "none"
        types.append({"type_id": t, "canonical_name": r["canonical_name"], "verified_aliases": list(r.get("verified_aliases") or []),
                      "kb_family": family.get(t), "L1": l1, "l1_source": src})
    ids = {t["type_id"] for t in types}
    split_types = {c["type_id"] for c in classes.values() if c["eligible"]}
    if split_types - ids:
        raise SystemExit(f"split classes map to types outside the candidate KB: {sorted(split_types - ids)}")

    kb_forms: dict[str, set] = defaultdict(set)
    for t in types:
        for name in [t["canonical_name"], *t["verified_aliases"]]:
            f = l2_canonical(name, al)
            if f:
                kb_forms[f].add(t["type_id"])
    parent = {t: t for t in ids}                                  # union-find over types sharing a normalised name

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ts in kb_forms.values():
        ts = sorted(ts)
        for t in ts[1:]:
            parent[find(t)] = find(ts[0])
    groups = defaultdict(list)
    for t in sorted(ids):
        groups[find(t)].append(t)
    eval_type = {}
    merged = []
    for members in groups.values():
        eid = members[0] if len(members) == 1 else "merged:" + "+".join(m.split(":", 1)[1] for m in members)
        for m in members:
            eval_type[m] = eid
        if len(members) > 1:
            l1s = {t["L1"] for t in types if t["type_id"] in members}
            if len(l1s) != 1:
                raise SystemExit(f"merged types {members} have different L1 {l1s}")
            merged.append({"eval_type": eid, "members": members, "L1": next(iter(l1s)),
                           "name": " / ".join(t["canonical_name"] for t in types if t["type_id"] in members)})
    index = {f: {eval_type[t] for t in ts} for f, ts in kb_forms.items()}
    l2_types = defaultdict(set)
    for c in classes.values():
        if c["type_id"] in ids:
            l2_types[c["L2"]].add(eval_type[c["type_id"]])
    for l2, ets in l2_types.items():
        for f in al.l2_types.get(l2, set()):
            if f not in kb_forms:                                 # KB names first; benchmark names fill the gaps
                index.setdefault(f, set()).update(ets)
    name_index = {f: (next(iter(ts)) if len(ts) == 1 else AMBIGUOUS) for f, ts in sorted(index.items())}
    ambiguous = {f: sorted(ts) for f, ts in sorted(index.items()) if len(ts) > 1}

    dev_seen = sorted({c["type_id"] for c in classes.values() if c["eligible"] and c["dev"]})
    return {"version": VERSION, "created_at": utc_now(),
            "inputs": {"split_manifest_sha256": sha256_file(split_manifest), "candidate_kb_content_hash": kb_man.get("content_hash"),
                       "kb_taxonomy_sha256": sha256_file(kb_taxonomy), "aliases_version": al.version, "aliases_sha256": al.sha256},
            "rules": {"class_to_type": "split manifest kb_type (SurgIR-KB audit label rules)",
                      "type_to_L1": ["benchmark classes of the type", "KB taxonomy family shared L1", "none"],
                      "name_index": "frozen l2_canonical over KB names + verified aliases and benchmark L2 names + frozen aliases; "
                                    "forms pointing to several types are ambiguous"},
            "types": types, "classes": dict(sorted(classes.items())), "dev_seen_types": dev_seen,
            "eval_type": dict(sorted(eval_type.items())), "merged_eval_types": merged,
            "name_index": name_index, "ambiguous_forms": ambiguous,
            "counts": {"types": len(types), "classes_with_type": len(classes), "split_classes": sum(c["eligible"] for c in classes.values()),
                       "split_types": len(split_types), "dev_seen_types": len(dev_seen),
                       "types_by_l1_source": {s: sum(t["l1_source"] == s for t in types) for s in ("benchmark_class", "kb_family", "none")},
                       "eval_types": len(set(eval_type.values())), "merged_eval_types": len(merged),
                       "split_eval_types": len({eval_type[t] for t in split_types}),
                       "name_forms": len(name_index), "ambiguous_forms": len(ambiguous)}}


def save(tax: dict, path: Path) -> str:
    write_json(Path(path), tax)
    return sha256_file(Path(path))


def load(path: Path, expected_sha256: str | None = None) -> dict:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"taxonomy missing: {path} (make it with scripts/bp1_freeze_taxonomy.py or copy it from the Mac)")
    got = sha256_file(path)
    if expected_sha256 and got != expected_sha256:
        raise SystemExit(f"{path} sha256 {got[:12]} != frozen {expected_sha256[:12]}")
    tax = read_json(path)
    if tax.get("version") != VERSION:
        raise SystemExit(f"{path} is not {VERSION}")
    tax["sha256"] = got
    l1 = {t["type_id"]: t["L1"] for t in tax["types"]}
    tax["type_l1"] = {**l1, **{m["eval_type"]: m["L1"] for m in tax["merged_eval_types"]}}       # type and evaluation-type ids
    tax["type_name"] = {**{t["type_id"]: t["canonical_name"] for t in tax["types"]}, **{m["eval_type"]: m["name"] for m in tax["merged_eval_types"]}}
    return tax


def unit_of(row: dict) -> str:
    """Unique image-pair unit: byte-identical pair duplicates share their duplicate_group."""
    return row.get("duplicate_group") or row["sample_id"]
