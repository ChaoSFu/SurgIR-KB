"""Common adapter machinery: target selection, acquisition loop, resumable manifests."""
from __future__ import annotations

import logging
import re
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from ..common.core import Config, config_file, load_yaml, read_jsonl, upsert_jsonl, utc_now, write_jsonl
from ..common.fetcher import BotChallenge, BudgetExhausted, PoliteFetcher, PolicyBlocked, PolicyDeferred
from ..schemas.models import RawProduct

log = logging.getLogger("surgir_kb.collectors")


@dataclass
class Candidate:
    url: str
    name_hint: str
    sku_hint: str | None
    discovered_from: str
    target: str | None = None
    extra: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        return {"url": self.url, "name_hint": self.name_hint, "sku_hint": self.sku_hint,
                "discovered_from": self.discovered_from, "target": self.target, "extra": self.extra}


def load_targets(name: str) -> dict:
    sets = load_yaml(config_file("targets.yaml"))
    if name not in sets:
        raise SystemExit(f"unknown target set '{name}'. Available: {', '.join(sets)}")
    return sets[name]


def select_candidates(cands: list[Candidate], target_set: dict, limit: int | None) -> list[Candidate]:
    """Deterministic round-robin selection over target patterns (balanced coverage)."""
    excl = re.compile(target_set.get("exclude") or r"$^", re.I)
    per_target = int(target_set.get("per_target_limit", 3))
    limit = int(limit or target_set.get("per_source_limit", 20))
    buckets: dict[str, list[Candidate]] = {}
    seen_urls = set()
    for c in sorted(cands, key=lambda c: c.url):
        text = f"{c.name_hint} {c.url}"
        if excl.search(text):
            continue
        for tname, pat in target_set["targets"].items():
            if re.search(pat, text, re.I):
                if c.url not in seen_urls:
                    c.target = tname
                    buckets.setdefault(tname, []).append(c)
                    seen_urls.add(c.url)
                break
    prefer = target_set.get("prefer") or {}
    for tname, b in buckets.items():
        pat = prefer.get(tname)
        b.sort(key=lambda c: (0 if pat and re.search(pat, c.name_hint, re.I) else 1, len(c.name_hint), c.url))
    out: list[Candidate] = []
    rnd = 0
    while len(out) < limit and any(len(b) > rnd for b in buckets.values()) and rnd < per_target:
        for tname in target_set["targets"]:
            b = buckets.get(tname, [])
            if len(b) > rnd and len(out) < limit:
                out.append(b[rnd])
        rnd += 1
    return out


class BaseAdapter:
    name = "base"
    manufacturer = "base"
    version = "1.0"

    def __init__(self, cfg: Config, fetcher: PoliteFetcher | None = None):
        self.cfg = cfg
        self.scfg = cfg.source(self.name)
        self._fetcher = fetcher

    @property
    def fetcher(self) -> PoliteFetcher:
        if self._fetcher is None:
            self._fetcher = PoliteFetcher(self.cfg, self.name)
        return self._fetcher

    # paths ---------------------------------------------------------------
    @property
    def discovered_path(self) -> Path:
        return self.cfg.path("manifests") / f"discovered_{self.name}.jsonl"

    @property
    def selected_path(self) -> Path:
        return self.cfg.path("manifests") / f"selected_{self.name}.jsonl"

    @property
    def products_path(self) -> Path:
        return self.cfg.path("processed") / "products" / f"{self.name}.jsonl"

    @property
    def errors_path(self) -> Path:
        return self.cfg.path("manifests") / f"acquire_errors_{self.name}.jsonl"

    # to implement --------------------------------------------------------
    def discover_all(self, target_set: dict) -> list[Candidate]:
        raise NotImplementedError

    def parse_product(self, html: str, fetch_result, candidate: Candidate | None = None) -> RawProduct:
        raise NotImplementedError

    # pipeline ------------------------------------------------------------
    def discover(self, target_set_name: str, limit: int | None = None) -> list[Candidate]:
        ts = load_targets(target_set_name)
        cands = self.discover_all(ts)
        write_jsonl(self.discovered_path, [c.to_row() for c in cands], sort_key="url")
        if ts.get("new_only"):
            already = {r["url"] for r in read_jsonl(self.selected_path)}
            already |= {r.get("product_url") for r in read_jsonl(self.products_path)}
            cands = [c for c in cands if c.url not in already]
        sel = select_candidates(cands, ts, limit)
        existing = {r["url"]: r for r in read_jsonl(self.selected_path)}
        rows = []
        for c in sel:
            prev = existing.get(c.url, {})
            sets = sorted(set(prev.get("target_sets", [prev["target_set"]] if prev.get("target_set") else [])) | {target_set_name})
            rows.append(dict(c.to_row(), target=prev.get("target", c.target), target_sets=sets,
                             selected_at=prev.get("selected_at", utc_now())))
        upsert_jsonl(self.selected_path, rows, key="url")
        log.info("[%s] discovered %d candidate products; selected %d for '%s'", self.name, len(cands), len(sel), target_set_name)
        return sel

    def add_urls(self, urls: list[str], target_set_name: str) -> int:
        """Add explicit official product URLs (e.g. the v0.1 seed list) to the selection manifest."""
        from urllib.parse import urlparse
        existing = {r["url"]: r for r in read_jsonl(self.selected_path)}
        hosts = set(self.scfg.get("allowed_hosts", []))
        rows = []
        for u in urls:
            if urlparse(u).hostname not in hosts:
                continue
            prev = existing.get(u, {})
            rows.append({"url": u, "name_hint": prev.get("name_hint", ""), "sku_hint": prev.get("sku_hint"),
                         "discovered_from": prev.get("discovered_from", "explicit_url_list"), "target": prev.get("target"),
                         "extra": prev.get("extra", {}), "target_sets": sorted(set(prev.get("target_sets", [])) | {target_set_name}),
                         "selected_at": prev.get("selected_at", utc_now())})
        upsert_jsonl(self.selected_path, rows, key="url")
        return len(rows)

    def acquire(self, target_set_name: str | None = None, limit: int | None = None, refresh: bool = False) -> dict:
        rows = read_jsonl(self.selected_path)
        if target_set_name:
            rows = [r for r in rows if target_set_name in r.get("target_sets", [r.get("target_set")])]
        if limit:
            rows = rows[: int(limit)]
        stats = {"attempted": 0, "ok": 0, "cached": 0, "failed": 0, "blocked": 0, "deferred": 0}
        products, errors = [], []
        for r in rows:
            cand = Candidate(url=r["url"], name_hint=r.get("name_hint", ""), sku_hint=r.get("sku_hint"),
                             discovered_from=r.get("discovered_from", ""), target=r.get("target"), extra=r.get("extra") or {})
            stats["attempted"] += 1
            try:
                res = self.fetcher.fetch(cand.url, kind="html", use_cache=not refresh)
                if res.status != 200:
                    raise RuntimeError(f"HTTP {res.status}")
                stats["cached" if res.from_cache else "ok"] += 1
                prod = self.parse_product(res.text, res, cand)
                products.append(prod.model_dump())
            except (BotChallenge, BudgetExhausted) as e:
                errors.append({"url": cand.url, "error": f"{type(e).__name__}: {e}", "at": utc_now()})
                stats["blocked"] += 1
                log.error("[%s] stopping: %s", self.name, e)
                break
            except PolicyDeferred as e:
                stats["deferred"] += 1
                errors.append({"url": cand.url, "error": f"deferred: {e}", "at": utc_now()})
            except PolicyBlocked as e:
                stats["blocked"] += 1
                errors.append({"url": cand.url, "error": f"blocked: {e}", "at": utc_now()})
            except Exception as e:  # parse / network failure: record, continue
                stats["failed"] += 1
                errors.append({"url": cand.url, "error": f"{type(e).__name__}: {e}",
                               "trace": traceback.format_exc(limit=3), "at": utc_now()})
                log.warning("[%s] failed %s: %s", self.name, cand.url, e)
        ins, upd = upsert_jsonl(self.products_path, products, key="product_id")
        if errors:
            existing = read_jsonl(self.errors_path)
            write_jsonl(self.errors_path, existing + errors)
        stats.update({"inserted": ins, "updated": upd, "total_products": len(read_jsonl(self.products_path))})
        log.info("[%s] acquire stats: %s", self.name, stats)
        return stats

    def reparse(self) -> dict:
        """Offline re-extraction from the latest raw snapshots (no network)."""
        rows = read_jsonl(self.selected_path)
        products, n_fail = [], 0
        fm = self.fetcher.manifest
        from ..common.fetcher import url_key, FetchResult
        for r in rows:
            latest = fm.get_latest(url_key(r["url"]))
            if not latest or not latest["raw_path"] or not Path(latest["raw_path"]).exists():
                continue
            content = Path(latest["raw_path"]).read_bytes()
            res = FetchResult(url=r["url"], final_url=latest["final_url"], status=latest["status"], content=content,
                              content_type=latest["content_type"], sha256=latest["sha256"], raw_path=latest["raw_path"],
                              fetched_at=latest["fetched_at"], from_cache=True,
                              source_ref_id=f"src:{self.name}:{latest['url_key'][:12]}:{latest['sha256'][:12]}")
            cand = Candidate(url=r["url"], name_hint=r.get("name_hint", ""), sku_hint=r.get("sku_hint"),
                             discovered_from=r.get("discovered_from", ""), target=r.get("target"), extra=r.get("extra") or {})
            try:
                products.append(self.parse_product(res.text, res, cand).model_dump())
            except Exception as e:
                n_fail += 1
                log.warning("[%s] reparse failed %s: %s", self.name, r["url"], e)
        ins, upd = upsert_jsonl(self.products_path, products, key="product_id")
        return {"reparsed": len(products), "failed": n_fail, "inserted": ins, "updated": upd}
