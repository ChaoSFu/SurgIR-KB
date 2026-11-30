"""Acquisition of the six registered documents (and, later, the images their body embeds).

Every request goes through the restricted PoliteFetcher (registry.make_fetcher). A refusal (robots, allow-list,
401/403/451, bot challenge) is recorded as blocked and never retried around. Results are appended to
data/kb_v2/manifests/acquisition.jsonl; snapshots are immutable and content-addressed, so re-runs are incremental.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common.core import utc_now
from . import registry


def acquire_documents(reg: dict, ids: list[str] | None = None, refresh: bool = False) -> list[dict]:
    from ..common.fetcher import BotChallenge, BudgetExhausted, PolicyBlocked, PolicyDeferred
    out = []
    for sid in ids or list(reg["sources"]):
        s = reg["sources"][sid]
        f = registry.make_fetcher(reg, sid)
        rec = {"source_id": sid, "url": s["canonical_url"], "kind": s["kind"], "checked_at": utc_now()}
        try:
            r = f.fetch(s["canonical_url"], kind=s["kind"], use_cache=not refresh)
            rec.update(access_status="ok" if 200 <= r.status < 300 else f"http_{r.status}", http_status=r.status, final_url=r.final_url,
                       content_type=r.content_type, sha256=r.sha256, bytes=len(r.content), raw_path=str(Path(r.raw_path).relative_to(registry.PROJECT_ROOT)) if r.raw_path else None,
                       fetched_at=r.fetched_at, from_cache=r.from_cache, redirect_chain=r.redirect_chain)
        except BotChallenge as e:
            rec.update(access_status="blocked_bot_challenge", reason=str(e))
        except PolicyBlocked as e:
            rec.update(access_status="blocked", reason=str(e))
        except PolicyDeferred as e:
            rec.update(access_status="deferred", reason=str(e))
        except BudgetExhausted as e:
            rec.update(access_status="budget_exhausted", reason=str(e))
        except Exception as e:  # noqa: BLE001 - recorded, never hidden
            rec.update(access_status="error", reason=f"{type(e).__name__}: {e}")
        out.append(rec)
        log = registry.storage(reg, "manifests") / "acquisition.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out
