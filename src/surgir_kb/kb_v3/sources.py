"""Unified source registry of KB v3 and the bounded web audit / fetch of the new pages.

load(): the KB v2 registry (S01-S14, unchanged files) + configs/kb_v3/sources_v3.yaml (S08/S09 chapter URLs, S15
EyeRounds, local documents T01-T10, KB v1 manufacturers M01-M03, source groups). Local documents become registry
sources of kind `pdf_local` so the existing permission gate, segment loaders and LLM extraction handle them unchanged.

audit_web(): fetches ONLY listed URLs (canonical, extra, chapter and terms URLs) with the KB v2 polite fetcher (robots per
hop, allow-list of the registered hosts, delays, no bypass of 401/403/451 or bot challenges). Sources whose earlier audit
was blocked (S06, S07, S14) are never requested again. Results are appended to data/kb_v3/manifests/web_audit.jsonl.

unified_rows(): one row per source with the fields of the task's unified registry (type, domain, URL, title, authors,
publisher, year, ISBN / DOI, local path, content hash, pages, selected sections, access, licence, permission basis,
extraction status), written to data/kb_v3/manifests/source_registry.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, utc_now
from ..kb_v2 import permissions, registry

V3_PATH = PROJECT_ROOT / "configs" / "kb_v3" / "sources_v3.yaml"
SOURCE_TYPES = ("manufacturer_catalog", "textbook", "professional_association_education", "university_clinical_education",
                "veterinary_education", "open_media")
PERMISSIONS = ("local_extraction", "self_hosted_processing", "third_party_llm", "image_reuse", "image_modification", "redistribution")
BLOCKED_EARLIER = ("S06", "S07", "S14")
# KB v2 source types -> the unified vocabulary
TYPE_MAP = {"professional_association_education": "professional_association_education", "commercial_education": "professional_association_education",
            "medical_education": "university_clinical_education", "university_veterinary_education": "veterinary_education",
            "veterinary_education": "veterinary_education", "sterile_processing_education": "professional_association_education",
            "open_media_repository": "open_media", "manufacturer_education": "manufacturer_catalog", "open_textbook": "textbook",
            "university_clinical_education": "university_clinical_education", "textbook": "textbook", "manufacturer_catalog": "manufacturer_catalog"}


def v3_config(path: Path = V3_PATH) -> dict:
    return load_yaml(path)


def storage(cfg: dict, key: str) -> Path:
    p = Path(cfg["storage"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def doc_path(cfg: dict, tid: str) -> Path | None:
    f = cfg["documents"][tid].get("file")
    if not f:
        return None
    d = Path(cfg["local_dir"])
    return (d if d.is_absolute() else PROJECT_ROOT / d) / f


def _doc_source(tid: str, d: dict) -> dict:
    lic = dict(d.get("licence") or {})
    legacy = {"allowed": "allowed", "user_confirmed": "unclear", "not_allowed": "not_allowed"}
    return {"source_name": d["document_title"], "source_type": d["source_type"], "canonical_url": d.get("source_url"),
            "document_title": d["document_title"], "publisher": d.get("publisher"), "kind": "pdf_local", "allowed_hosts": [],
            "domain": d.get("domain", "human"), "specialty": d.get("specialty"),
            "trust": "manufacturer" if d["source_type"] == "manufacturer_catalog" else "professional_education",
            "licence": {**lic, "local_research": legacy.get(lic.get("local_extraction"), "unclear"),
                        "public_redistribution": "not_allowed", "basis": d.get("licence_evidence")},
            "document": d}


def load(path: Path = V3_PATH) -> dict:
    reg = registry.load_full_registry()
    cfg = v3_config(path)
    src = dict(reg["sources"])
    for sid, urls in (cfg.get("chapter_urls") or {}).items():
        if sid not in src:
            raise ValueError(f"chapter_urls for unknown source {sid}")
        src[sid] = dict(src[sid], chapter_urls=list(urls))
    for sid, s in (cfg.get("sources") or {}).items():
        if sid in src:
            raise ValueError(f"{sid} already registered in KB v2: v3 may only add sources")
        for k in ("source_name", "source_type", "canonical_url", "document_title", "publisher", "kind", "allowed_hosts", "domain"):
            if not s.get(k):
                raise ValueError(f"{sid}: missing {k}")
        src[sid] = s
    for tid, d in (cfg.get("documents") or {}).items():
        if d["source_type"] not in SOURCE_TYPES:
            raise ValueError(f"{tid}: source_type {d['source_type']} not in {SOURCE_TYPES}")
        src[tid] = _doc_source(tid, d)
    grouped = {s for g in cfg["source_groups"].values() for s in g}
    missing = [s for s in src if s not in grouped and s != "S12"]
    if missing:
        raise ValueError(f"sources without a source group: {missing}")
    mans = {k: dict(v) for k, v in (cfg.get("manufacturers") or {}).items()}
    apply_llm_policy(cfg.get("llm_policy") or {}, src, mans)
    return dict(reg, sources=src, v3=cfg, groups=cfg["source_groups"], manufacturers=mans)


def apply_llm_policy(pol: dict, src: dict, mans: dict) -> None:
    """The user's recorded LLM policy: third_party_llm -> allowed for the listed sources, the original licence finding
    kept as third_party_llm_licence and the decision as third_party_llm_basis. A source whose local use is not allowed
    (AORN, blocked sources, missing files) or that the policy itself excludes can never be opened this way."""
    excluded = set(pol.get("not_changed") or {})
    for sid in pol.get("third_party_llm_allowed") or []:
        tgt = src if sid in src else mans if sid in mans else None
        if tgt is None:
            raise ValueError(f"llm_policy: unknown source {sid}")
        s = dict(tgt[sid])
        lic = dict(s.get("licence") or {})
        if sid in excluded or "not_allowed" in (lic.get("local_research"), lic.get("local_extraction")):
            raise ValueError(f"llm_policy: {sid} cannot be opened to LLM endpoints (excluded, or local use not allowed)")
        lic.update(third_party_llm_licence=lic.get("third_party_llm", "unclear"), third_party_llm="allowed",
                   third_party_llm_basis=f"{pol['decided_by']}: no explicit AI prohibition in the source's terms")
        s["licence"] = lic
        tgt[sid] = s


def group_of(reg: dict, sid: str) -> str | None:
    return next((g for g, ids in reg["groups"].items() if sid in ids), None)


def web_urls(src: dict) -> list[str]:
    urls = [src["canonical_url"], *(src.get("extra_urls") or []), *(src.get("chapter_urls") or [])]
    return list(dict.fromkeys(u for u in urls if u))


def _manufacturer_fetcher(reg: dict, sid: str, m: dict):
    """The polite fetcher (robots, rate limit, raw snapshots under data/kb_v2/raw) allowed only on the manufacturer's
    own hosts, for reading its terms pages."""
    from ..common.fetcher import PoliteFetcher
    cfg = registry.fetch_config(reg)
    cfg["sources"] = dict(cfg["sources"], **{f"edu_{sid}": {"manufacturer": m["source_name"], "allowed_hosts": list(m.get("allowed_hosts") or [])}})
    return PoliteFetcher(cfg, f"edu_{sid}")


def audit_web(reg: dict, sids: list[str], log=print) -> list[dict]:
    from ..common.fetcher import BotChallenge, PolicyBlocked
    from ..kb_v2 import audit_sources
    cfg = reg["v3"]
    out = storage(cfg, "manifests") / "web_audit.jsonl"
    rows = []
    for sid in sids:
        if sid in BLOCKED_EARLIER:
            log(f"{sid}: blocked in an earlier audit; not requested again")
            continue
        if sid in (reg.get("manufacturers") or {}):              # KB v1 manufacturers: only their terms / legal pages
            s = reg["manufacturers"][sid]
            f = _manufacturer_fetcher(reg, sid, s)
            urls, terms = list(s.get("terms_urls") or []), set(s.get("terms_urls") or [])
        else:
            s = reg["sources"][sid]
            f = registry.make_fetcher(reg, sid)
            urls = web_urls(s) + ([s["terms_url"]] if s.get("terms_url") else [])
            terms = {s.get("terms_url")}
        for url in urls:
            rec = {"source_id": sid, "url": url, "role": "terms" if url in terms else "content", "checked_at": utc_now()}
            try:
                r = f.fetch(url, kind="html")
                rec.update(http_status=r.status, final_url=r.final_url, bytes=len(r.content), sha256=r.sha256, fetched_at=r.fetched_at,
                           raw_path=str(Path(r.raw_path).resolve().relative_to(PROJECT_ROOT)),
                           access_status="ok" if 200 <= r.status < 300 else f"http_{r.status}")
                if 200 <= r.status < 300:
                    rec["signals"] = audit_sources.audit_html(r.content, r.final_url)
            except BotChallenge as e:
                rec.update(access_status="blocked_bot_challenge", reason=str(e)[:200])
            except PolicyBlocked as e:
                rec.update(access_status="blocked", reason=str(e)[:200])
            rows.append(rec)
            log(f"{sid} {rec['access_status']:>8} {url}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def latest_audit(reg: dict) -> dict[tuple[str, str], dict]:
    """(source_id, url) -> newest audit row, from the KB v2 phase-2 audit and the v3 audit."""
    rows = []
    for p in (registry.storage(reg, "manifests") / "phase2_source_audit.jsonl", storage(reg["v3"], "manifests") / "web_audit.jsonl"):
        rows += read_jsonl(p) if p.exists() else []
    out = {}
    for r in rows:
        out[(r["source_id"], r["url"])] = r
    return out


def permission_summary(reg: dict, sid: str, manifest: dict) -> dict:
    """The six permissions of one source, each with its basis (registry licence or a confirmed manifest entry)."""
    s = reg["sources"].get(sid) or reg["manufacturers"][sid]
    lic = s.get("licence") or {}
    e = manifest.get(sid) or {}
    out = {}
    if "local_extraction" in lic:                         # local document
        for k in PERMISSIONS:
            v = lic.get(k, "unclear")
            if v == "user_confirmed":
                v = "allowed" if permissions._confirmed(e, k) else "awaiting_user_confirmation"
            out[k] = v
        out["basis"] = (e.get("basis") if e else None) or s["licence"].get("basis")
        if lic.get("third_party_llm_basis"):
            out["basis"] = f"{out['basis']} | third_party_llm: {lic['third_party_llm_basis']} (licence finding: {lic['third_party_llm_licence']})"
        return out
    loc = lic.get("local_research", "unclear")
    out = {"local_extraction": "not_allowed" if loc == "not_allowed" else ("allowed" if loc == "allowed" else "unclear_local_only"),
           "self_hosted_processing": "not_allowed" if loc == "not_allowed" else "allowed",
           "third_party_llm": lic.get("third_party_llm", "unclear"),
           "image_reuse": lic.get("image_reuse") or ("per_file" if lic.get("third_party_llm") == "per_file" else ("not_allowed" if loc == "not_allowed" else "unclear")),
           "image_modification": lic.get("image_modification") or ("per_file" if lic.get("third_party_llm") == "per_file" else "not_allowed"),
           "redistribution": lic.get("public_redistribution", "not_allowed"), "basis": lic.get("basis")}
    if lic.get("third_party_llm_basis"):
        out["basis"] = f"{out['basis']} | third_party_llm: {lic['third_party_llm_basis']} (licence finding: {lic['third_party_llm_licence']})"
    return out


def unified_rows(reg: dict, manifest: dict) -> list[dict]:
    """One row per source with the unified-registry fields (task section 5)."""
    from ..kb_v2 import local_books
    audit = latest_audit(reg)
    books = {r["source_id"]: r for r in (read_jsonl(local_books.REG) if local_books.REG.exists() else [])}
    rows = []
    for mid, m in (reg.get("manufacturers") or {}).items():
        p = permission_summary(reg, mid, manifest)
        terms = [audit.get((mid, u), {}).get("access_status") for u in m.get("terms_urls") or []]
        rows.append({"source_id": mid, "source_name": m["source_name"], "source_type": "manufacturer_catalog", "source_group": "kb_v1_base",
                     "source_domain": "human", "source_url": None, "document_title": f"{m['source_name']} official catalogs (KB v1)", "authors": [],
                     "publisher": m["source_name"], "publication_year": None, "isbn": None, "doi": None, "local_path": "data/ (KB v1)",
                     "content_hash": registry.kb_v1_hash()["sha256"][:16], "page_count": None, "selected_sections": ["all KB v1 products"],
                     "access_status": "reused_from_kb_v1", "terms_audit": dict(zip(m.get("terms_urls") or [], terms)),
                     "license_status": (m.get("licence") or {}).get("evidence"), "permissions": {k: v for k, v in p.items() if k != "basis"},
                     "permission_basis": p.get("basis"), "extraction_status": "kb_v1_base (not re-extracted)"})
    for sid, s in reg["sources"].items():
        doc = s.get("document")
        if doc:
            b = books.get(sid, {})
            p = permission_summary(reg, sid, manifest)
            rows.append({"source_id": sid, "source_name": s["source_name"], "source_type": s["source_type"], "source_group": group_of(reg, sid),
                         "source_domain": s.get("domain"), "specialty": s.get("specialty"), "source_url": doc.get("source_url"),
                         "document_title": doc["document_title"], "authors": doc.get("authors") or [], "publisher": doc.get("publisher"),
                         "publication_year": doc.get("publication_year"), "isbn": doc.get("isbn"), "doi": doc.get("doi"),
                         "local_path": b.get("local_path") or (f"{reg['v3']['local_dir']}/{doc['file']}" if doc.get("file") else None),
                         "content_hash": b.get("sha256"), "page_count": b.get("page_count"), "selected_sections": b.get("selected_sections") or [],
                         "access_status": "local_file" if b.get("sha256") else (doc.get("status") or "not_registered"),
                         "license_status": doc.get("licence_evidence"), "permissions": {k: v for k, v in p.items() if k != "basis"},
                         "permission_basis": p.get("basis"), "extraction_status": b.get("status") or doc.get("status") or "not_registered"})
            continue
        urls = web_urls(s)
        acc = [audit.get((sid, u), {}).get("access_status") for u in urls]
        p = permission_summary(reg, sid, manifest)
        blocked = (s.get("licence") or {}).get("local_research") == "not_allowed"
        rows.append({"source_id": sid, "source_name": s["source_name"], "source_type": TYPE_MAP.get(s["source_type"], s["source_type"]),
                     "source_group": group_of(reg, sid), "source_domain": s.get("domain", "human"), "specialty": s.get("specialty"),
                     "source_url": s["canonical_url"], "document_title": s["document_title"], "authors": [s["author"]] if s.get("author") else [],
                     "publisher": s.get("publisher"), "publication_year": None, "isbn": None, "doi": None, "local_path": "data/kb_v2/raw/" + f"edu_{sid}",
                     "content_hash": next((audit.get((sid, u), {}).get("sha256") for u in urls if audit.get((sid, u), {}).get("sha256")), None),
                     "page_count": len(urls), "selected_sections": urls, "access_status": ",".join(sorted({a or "not_fetched_v3" for a in acc})),
                     "license_status": (s.get("licence") or {}).get("basis"), "permissions": {k: v for k, v in p.items() if k != "basis"},
                     "permission_basis": p.get("basis"),
                     "extraction_status": "blocked" if blocked else ("images_only" if sid == "S13" else "eligible")})
    return rows
