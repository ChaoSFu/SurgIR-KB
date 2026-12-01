"""Permission gate for sending source content to an LLM endpoint.

Two separate questions, never merged:
  1. which endpoint is this?  `endpoint_class` derives it from the URL: loopback / private-network / link-local
     addresses, single-label or .local host names, and hosts the user lists in self_hosted_hosts are `self_hosted`
     (the user's own machine: local processing); everything else is `third_party`. A config that declares
     self_hosted for a public host is refused (mismatch), never trusted.
  2. may THIS source's content go to THAT class of endpoint?  `decide` uses the source's registry licence and the
     user's permission manifest:
       - local_research 'not_allowed' (e.g. AORN, blocked sources)        -> never, to any endpoint
       - self_hosted                                                     -> allowed (local processing)
       - third_party: registry third_party_llm 'allowed'                 -> allowed (licence, or the user's recorded LLM
                                                                             policy in configs/kb_v3/sources_v3.yaml)
                      'per_file' (open repositories)                      -> allowed only for items with an open licence
                      a manifest entry with third_party_llm: allowed AND basis, confirmed_by, confirmed_at -> allowed
                      anything else ('unclear', 'not_allowed', no entry)  -> refused
The licence checks cannot be switched off by configuration; a refused source is recorded with its reason.
"""
from __future__ import annotations

import ipaddress
from pathlib import Path
from urllib.parse import urlparse

from ..common.core import PROJECT_ROOT, load_yaml
from . import registry

BACKENDS = ("self_hosted", "third_party", "mock")


def endpoint_class(base_url: str | None, declared: str, self_hosted_hosts: list[str] | None = None) -> tuple[str, str]:
    if declared not in BACKENDS:
        raise ValueError(f"extraction_backend must be one of {BACKENDS}")
    if declared == "mock":
        return "mock", "mock provider (offline tests)"
    host = (urlparse(base_url or "").hostname or "").lower()
    if not host:
        raise ValueError("llm.base_url has no host")
    detected, why = "third_party", f"public host {host}"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            detected, why = "self_hosted", f"{'loopback' if ip.is_loopback else 'private-network'} address {host}"
    except ValueError:
        if host == "localhost" or "." not in host or host.endswith(".local") or host.endswith(".localhost"):
            detected, why = "self_hosted", f"local host name {host}"
        elif host in {h.lower() for h in (self_hosted_hosts or [])}:
            detected, why = "self_hosted", f"{host} listed by the user in self_hosted_hosts"
    if declared == "self_hosted" and detected != "self_hosted":
        raise ValueError(f"extraction_backend is self_hosted but {base_url} is a {why}: refusing (add it to self_hosted_hosts "
                         f"only if it really is your own server)")
    return detected, why


def load_manifest(path: str | Path | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    return (load_yaml(p) or {}).get("sources") or {} if p.exists() else {}


def _confirmed(entry: dict, key: str) -> bool:
    return entry.get(key) == "allowed" and all(str(entry.get(k) or "").strip() for k in ("basis", "confirmed_by", "confirmed_at"))


def _doc_permission(lic: dict, entry: dict, key: str) -> tuple[bool, str]:
    """KB v3 local documents: 'allowed' from the document's own licence (e.g. CC BY 4.0), 'user_confirmed' only with a
    confirmed manifest entry for that same key; anything else is refused."""
    v = lic.get(key, "unclear")
    if v == "allowed" and key == "third_party_llm" and lic.get("third_party_llm_basis"):
        return True, f"user LLM policy ({lic['third_party_llm_basis']}; licence finding: {lic.get('third_party_llm_licence')})"
    if v == "allowed":
        return True, f"licence ({lic.get('basis') or 'registry'})"
    if v == "user_confirmed":
        return (True, f"user-confirmed basis '{entry['basis']}' ({entry['confirmed_by']}, {entry['confirmed_at']})") if _confirmed(entry, key) \
            else (False, f"{key} needs a confirmed entry in the permission manifest")
    return False, f"{key}={v}"


def decide_document(sid: str, src: dict, endpoint: str, manifest: dict) -> dict:
    lic, entry = src.get("licence") or {}, manifest.get(sid) or {}
    if (src.get("document") or {}).get("status") == "awaiting_local_file":
        return {"allowed": False, "reason": f"{sid}: awaiting a legally obtained local file"}
    ok, why = _doc_permission(lic, entry, "local_extraction")
    if not ok:
        return {"allowed": False, "reason": f"{sid}: {why}"}
    if endpoint == "mock":
        return {"allowed": True, "reason": "mock provider (offline test; never a release)"}
    key = "self_hosted_processing" if endpoint == "self_hosted" else "third_party_llm"
    ok, why = _doc_permission(lic, entry, key)
    return {"allowed": ok, "reason": f"{sid}: {why}"}


def decide(sid: str, src: dict, endpoint: str, manifest: dict, item_licence: str | None = None) -> dict:
    lic = src.get("licence") or {}
    entry = manifest.get(sid) or {}
    if "local_extraction" in lic:                         # KB v3 local document: its own six permissions
        return decide_document(sid, src, endpoint, manifest)
    if endpoint == "mock":
        return {"allowed": True, "reason": "mock provider (offline test; never a release)"}
    if lic.get("local_research", "unclear") == "not_allowed":
        return {"allowed": False, "reason": f"{sid}: local processing not allowed ({lic.get('basis', 'registry')})"}
    if endpoint == "self_hosted":
        if entry.get("self_hosted_llm") == "not_allowed":
            return {"allowed": False, "reason": f"{sid}: excluded from self-hosted processing by the permission manifest"}
        return {"allowed": True, "reason": f"{sid}: self-hosted endpoint (local processing); registry local_research={lic.get('local_research', 'unclear')}"}
    tp = lic.get("third_party_llm", "unclear")
    if tp == "allowed" and lic.get("third_party_llm_basis"):
        return {"allowed": True, "reason": f"{sid}: user LLM policy ({lic['third_party_llm_basis']}; licence finding: {lic.get('third_party_llm_licence')})"}
    if tp == "allowed":
        return {"allowed": True, "reason": f"{sid}: registry licence allows third-party LLM use"}
    if tp == "per_file":
        ok = bool(item_licence) and item_licence.lower().startswith(("cc by", "cc0", "cc zero", "public domain", "pd"))
        return {"allowed": ok, "reason": f"{sid}: per-file licence {item_licence or 'unknown'}"}
    if _confirmed(entry, "third_party_llm"):
        return {"allowed": True, "reason": f"{sid}: user-confirmed basis '{entry['basis']}' ({entry['confirmed_by']}, {entry['confirmed_at']})"}
    return {"allowed": False, "reason": f"{sid}: third-party transmission not permitted (registry third_party_llm={tp}; no confirmed basis in the permission manifest)"}


def decide_all(reg: dict, endpoint: str, manifest: dict, source_ids: list[str]) -> dict[str, dict]:
    return {sid: decide(sid, reg["sources"][sid], endpoint, manifest) for sid in source_ids if sid in reg["sources"]}


def local_textbook_decision(tid: str, manifest: dict, endpoint: str) -> dict:
    """Registered local textbooks: nothing is processed until the user records the permissions for it."""
    e = manifest.get(tid) or {}
    if not _confirmed(e, "local_extraction"):
        return {"allowed": False, "reason": f"{tid}: no confirmed local_extraction permission in the manifest"}
    if endpoint == "third_party" and not _confirmed(e, "third_party_llm"):
        return {"allowed": False, "reason": f"{tid}: third-party processing not confirmed"}
    return {"allowed": True, "reason": f"{tid}: confirmed ({e['basis']})"}


__all__ = ["endpoint_class", "decide", "decide_all", "load_manifest", "local_textbook_decision", "registry"]
