"""Polite, resumable HTTP fetching with an immutable raw store and a SQLite fetch log.

Guarantees
  * Every network request (including redirects) is checked against the host allow-list and
    robots.txt of *each* hop (RFC 9309 semantics, see robots.py).
  * Per-host minimum delay = max(config floor, robots Crawl-delay / Request-rate).
  * robots Visit-time windows are honoured: requests outside the window are *deferred*
    (recorded, not executed) so a later run can resume them.
  * 401/403/451 and bot-protection challenges are never retried or bypassed.
  * Raw bytes are written once, content-addressed (url_key + sha256); later fetches never
    overwrite earlier snapshots. The SQLite log makes runs resumable/incremental.
"""
from __future__ import annotations

import json
import logging
import random
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

from .core import Config, sha256_bytes, short_hash, utc_now
from .robots import RobotsPolicy

log = logging.getLogger("surgir_kb.fetcher")

EXT_BY_CTYPE = {
    "text/html": "html", "application/json": "json", "application/xml": "xml", "text/xml": "xml",
    "application/pdf": "pdf", "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp",
    "image/gif": "gif", "image/tiff": "tif", "text/plain": "txt", "image/avif": "avif",
}


class PolicyBlocked(Exception):
    """Robots / allow-list / access-control refusal. Never retried, never bypassed."""


class PolicyDeferred(Exception):
    """Request postponed (e.g. outside robots Visit-time window)."""


class BotChallenge(PolicyBlocked):
    """Bot protection challenge detected: stop crawling the host."""


class BudgetExhausted(Exception):
    pass


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int
    content: bytes
    content_type: str
    sha256: str
    raw_path: str
    fetched_at: str
    from_cache: bool
    source_ref_id: str
    redirect_chain: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def source_ref(self, manufacturer: str, source_type: str, page: int | None = None) -> dict:
        return {
            "source_ref_id": self.source_ref_id,
            "manufacturer": manufacturer,
            "url": self.url,
            "final_url": self.final_url,
            "source_type": source_type,
            "raw_path": self.raw_path,
            "sha256": self.sha256,
            "fetched_at": self.fetched_at,
            "http_status": self.status,
            "page": page,
        }


class FetchManifest:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), timeout=60)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS fetch_log(
              id INTEGER PRIMARY KEY AUTOINCREMENT, url TEXT, url_key TEXT, source TEXT, kind TEXT,
              final_url TEXT, status INTEGER, sha256 TEXT, raw_path TEXT, content_type TEXT,
              bytes INTEGER, fetched_at TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS latest(
              url_key TEXT PRIMARY KEY, url TEXT, source TEXT, kind TEXT, final_url TEXT, status INTEGER,
              sha256 TEXT, raw_path TEXT, content_type TEXT, fetched_at TEXT, redirect_chain TEXT);
            CREATE TABLE IF NOT EXISTS deferred(
              url_key TEXT PRIMARY KEY, url TEXT, source TEXT, kind TEXT, reason TEXT, at TEXT);
            CREATE TABLE IF NOT EXISTS blocked(
              url_key TEXT PRIMARY KEY, url TEXT, source TEXT, kind TEXT, reason TEXT, at TEXT);
            """
        )
        self.db.commit()

    def log(self, **kw) -> None:
        cols = ",".join(kw)
        self.db.execute(f"INSERT INTO fetch_log({cols}) VALUES({','.join('?' * len(kw))})", list(kw.values()))
        self.db.commit()

    def set_latest(self, **kw) -> None:
        cols = ",".join(kw)
        self.db.execute(f"INSERT OR REPLACE INTO latest({cols}) VALUES({','.join('?' * len(kw))})", list(kw.values()))
        self.db.execute("DELETE FROM deferred WHERE url_key=?", (kw["url_key"],))
        self.db.execute("DELETE FROM blocked WHERE url_key=?", (kw["url_key"],))
        self.db.commit()

    def get_latest(self, url_key: str) -> dict | None:
        cur = self.db.execute("SELECT * FROM latest WHERE url_key=?", (url_key,))
        row = cur.fetchone()
        if not row:
            return None
        return dict(zip([d[0] for d in cur.description], row))

    def mark(self, table: str, url_key: str, url: str, source: str, kind: str, reason: str) -> None:
        self.db.execute(
            f"INSERT OR REPLACE INTO {table}(url_key,url,source,kind,reason,at) VALUES(?,?,?,?,?,?)",
            (url_key, url, source, kind, reason, utc_now()),
        )
        self.db.commit()

    def list_table(self, table: str, source: str | None = None) -> list[dict]:
        q = f"SELECT * FROM {table}" + (" WHERE source=?" if source else "")
        cur = self.db.execute(q, (source,) if source else ())
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def stats(self) -> dict:
        out = {}
        for t in ("fetch_log", "latest", "deferred", "blocked"):
            out[t] = self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out


def url_key(url: str) -> str:
    return short_hash(url, n=24)


class PoliteFetcher:
    def __init__(self, cfg: Config, source: str):
        self.cfg = cfg
        self.source = source
        self.http = cfg["http"]
        self.ua = self.http["user_agent"]
        allowed = set()
        for s in cfg["sources"].values():
            allowed.update(s.get("allowed_hosts", []))
        self.allowed_hosts = allowed
        self.raw_root = cfg.path("raw")
        self.manifest = FetchManifest(cfg.path("manifests") / "fetch_log.sqlite")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.ua, "Accept-Language": "en"})
        self._robots: dict[str, RobotsPolicy] = {}
        self._last_request: dict[str, float] = {}
        self.n_requests = 0
        self.blocked_hosts: set[str] = set()

    # ------------------------------------------------------------------ robots
    def robots(self, url: str) -> RobotsPolicy:
        p = urlparse(url)
        root = f"{p.scheme}://{p.netloc}"
        if root in self._robots:
            return self._robots[root]
        status, text = None, ""
        try:
            self._throttle(p.netloc, 1.0)
            self._count()
            r = self.session.get(root + "/robots.txt", timeout=self.http["timeout_s"], allow_redirects=True)
            status, text = r.status_code, r.text
        except requests.RequestException as e:  # network error -> unreachable
            log.warning("robots.txt unreachable for %s: %s", root, e)
        pol = RobotsPolicy.from_response(p.netloc, status, text)
        self._robots[root] = pol
        # keep an auditable snapshot of the robots policy we obeyed
        snap = self.raw_root / "_robots" / f"{p.netloc}.{datetime.now(timezone.utc):%Y%m%d}.txt"
        snap.parent.mkdir(parents=True, exist_ok=True)
        if not snap.exists():
            snap.write_text(f"# HTTP {status} fetched {utc_now()} policy={pol.status}\n{text}", encoding="utf-8")
        log.info("robots %s -> %s (http %s, delay %.1fs)", root, pol.status, status, pol.delay_for(self.ua))
        return pol

    def _policy_targets(self, url: str) -> list[str]:
        """Hosts whose robots policy governs this URL (own host + configured upstream)."""
        targets = [url]
        for prefix, upstream in (self.http.get("upstream_policy") or {}).items():
            if url.startswith(prefix):
                targets.append(upstream)
        return targets

    def check_allowed(self, url: str) -> float:
        """Raise PolicyBlocked/PolicyDeferred if the URL must not be fetched now; return delay."""
        p = urlparse(url)
        if p.scheme != "https":
            raise PolicyBlocked(f"non-https url refused: {url}")
        if p.hostname not in self.allowed_hosts:
            raise PolicyBlocked(f"host not in allow-list: {p.hostname}")
        if p.hostname in self.blocked_hosts:
            raise PolicyBlocked(f"host blocked earlier in this run (bot protection / access denied): {p.hostname}")
        delay = float(self.http["min_delay_s"])
        for t in self._policy_targets(url):
            pol = self.robots(t)
            if not pol.can_fetch(self.ua, url if t == url else t):
                raise PolicyBlocked(f"robots.txt ({pol.host}, {pol.status}) disallows {url}")
            if self.http.get("respect_visit_time", True) and not pol.in_visit_window(self.ua):
                w = pol.visit_window(self.ua)
                raise PolicyDeferred(f"outside robots Visit-time window {w[0]:%H:%M}-{w[1]:%H:%M} UTC of {pol.host}")
            delay = max(delay, pol.delay_for(self.ua))
        return delay

    # ------------------------------------------------------------------ throttling
    def _throttle(self, host: str, delay: float) -> None:
        last = self._last_request.get(host)
        if last is not None:
            wait = delay + random.uniform(0, self.http.get("jitter_s", 0)) - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_request[host] = time.monotonic()

    def _count(self) -> None:
        self.n_requests += 1
        if self.n_requests > int(self.http["max_requests_per_run"]):
            raise BudgetExhausted(f"max_requests_per_run={self.http['max_requests_per_run']} reached")

    # ------------------------------------------------------------------ main entry
    def fetch(self, url: str, kind: str = "html", use_cache: bool = True, max_age_days: float | None = None) -> FetchResult:
        key = url_key(url)
        max_age = self.http["refresh_days"] if max_age_days is None else max_age_days
        if use_cache:
            cached = self.manifest.get_latest(key)
            if cached and cached["status"] and 200 <= cached["status"] < 300 and Path(cached["raw_path"]).exists():
                age = datetime.now(timezone.utc) - datetime.fromisoformat(cached["fetched_at"])
                if age <= timedelta(days=max_age):
                    content = Path(cached["raw_path"]).read_bytes()
                    return FetchResult(
                        url=url, final_url=cached["final_url"], status=cached["status"], content=content,
                        content_type=cached["content_type"] or "", sha256=cached["sha256"], raw_path=cached["raw_path"],
                        fetched_at=cached["fetched_at"], from_cache=True,
                        source_ref_id=f"src:{self.source}:{key[:12]}:{cached['sha256'][:12]}",
                        redirect_chain=json.loads(cached.get("redirect_chain") or "[]"),
                    )
        try:
            return self._fetch_network(url, key, kind)
        except PolicyDeferred as e:
            self.manifest.mark("deferred", key, url, self.source, kind, str(e))
            raise
        except PolicyBlocked as e:
            self.manifest.mark("blocked", key, url, self.source, kind, str(e))
            raise

    def _fetch_network(self, url: str, key: str, kind: str) -> FetchResult:
        chain = []
        cur = url
        for _hop in range(int(self.http["max_redirects"]) + 1):
            delay = self.check_allowed(cur)
            resp = self._get_with_retries(cur, delay)
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                nxt = urljoin(cur, resp.headers.get("Location", ""))
                chain.append(cur)
                cur = nxt
                continue
            break
        else:
            raise PolicyBlocked(f"too many redirects for {url}")

        status = resp.status_code
        content = resp.content
        if len(content) > int(self.http["max_bytes"]):
            raise PolicyBlocked(f"response larger than max_bytes for {url}")
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if status in (401, 403, 451) or self._is_challenge(resp):
            host = urlparse(cur).hostname
            if self._is_challenge(resp):
                self.blocked_hosts.add(host)
                raise BotChallenge(f"bot-protection challenge on {host}; stopping (no bypass)")
            raise PolicyBlocked(f"HTTP {status} access denied for {cur}")
        sha = sha256_bytes(content)
        now = utc_now()
        raw_path = ""
        if 200 <= status < 300:
            ext = EXT_BY_CTYPE.get(ctype, kind if kind in ("html", "pdf", "xml", "json") else "bin")
            d = self.raw_root / self.source / kind / key[:2]
            d.mkdir(parents=True, exist_ok=True)
            fp = d / f"{key}__{sha[:16]}.{ext}"
            if not fp.exists():  # immutable, content-addressed
                fp.write_bytes(content)
                meta = {"url": url, "final_url": cur, "redirect_chain": chain, "status": status,
                        "content_type": ctype, "sha256": sha, "bytes": len(content), "fetched_at": now,
                        "source": self.source, "kind": kind,
                        "rights_status": self.cfg["rights"]["default_status"]}
                fp.with_suffix(fp.suffix + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            raw_path = str(fp)
            self.manifest.set_latest(url_key=key, url=url, source=self.source, kind=kind, final_url=cur, status=status,
                                     sha256=sha, raw_path=raw_path, content_type=ctype, fetched_at=now,
                                     redirect_chain=json.dumps(chain))
        self.manifest.log(url=url, url_key=key, source=self.source, kind=kind, final_url=cur, status=status, sha256=sha,
                          raw_path=raw_path, content_type=ctype, bytes=len(content), fetched_at=now,
                          error=None if 200 <= status < 300 else f"HTTP {status}")
        return FetchResult(url=url, final_url=cur, status=status, content=content, content_type=ctype, sha256=sha,
                           raw_path=raw_path, fetched_at=now, from_cache=False,
                           source_ref_id=f"src:{self.source}:{key[:12]}:{sha[:12]}", redirect_chain=chain)

    @staticmethod
    def _is_challenge(resp: requests.Response) -> bool:
        if resp.headers.get("cf-mitigated", "").lower() == "challenge":
            return True
        if resp.status_code in (403, 429, 503) and b"challenge-platform" in resp.content[:20000]:
            return True
        return False

    def _get_with_retries(self, url: str, delay: float) -> requests.Response:
        host = urlparse(url).netloc
        last_exc = None
        for attempt in range(int(self.http["max_retries"]) + 1):
            self._throttle(host, delay)
            self._count()
            try:
                resp = self.session.get(url, timeout=self.http["timeout_s"], allow_redirects=False)
            except requests.RequestException as e:
                last_exc = e
                log.warning("network error %s (attempt %d): %s", url, attempt + 1, e)
                time.sleep(self.http["backoff_base_s"] * (2 ** attempt))
                continue
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if self._is_challenge(resp):
                    return resp
                ra = resp.headers.get("Retry-After")
                wait = min(float(ra), 120.0) if ra and ra.isdigit() else self.http["backoff_base_s"] * (2 ** attempt)
                log.warning("HTTP %s for %s; retry in %.0fs", resp.status_code, url, wait)
                time.sleep(wait)
                last_exc = None
                continue
            return resp
        if last_exc:
            raise last_exc
        return resp  # last 5xx response
