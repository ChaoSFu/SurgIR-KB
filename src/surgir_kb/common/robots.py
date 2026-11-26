"""Minimal RFC 9309 robots.txt implementation (+ Crawl-delay, Request-rate, Visit-time).

Python's urllib.robotparser does not implement the '*' and '$' path wildcards that RFC 9309
requires (e.g. B. Braun uses ``Disallow: /*/account``), so we implement matching here.

Status handling follows RFC 9309 section 2.3.1:
  * 2xx            -> parse rules
  * 4xx            -> "unavailable": crawler MAY access any resource (allow all)
  * 5xx / network  -> "unreachable": crawler MUST assume complete disallow
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from urllib.parse import unquote, urlparse


@dataclass
class RobotsGroup:
    agents: list[str] = field(default_factory=list)
    rules: list[tuple[bool, str]] = field(default_factory=list)  # (allow, pattern)
    crawl_delay: float | None = None
    request_rate: tuple[int, float] | None = None  # (requests, seconds)
    visit_time: tuple[time, time] | None = None    # UTC window


@dataclass
class RobotsPolicy:
    host: str
    status: str  # parsed | unavailable_allow_all | unreachable_disallow_all
    http_status: int | None = None
    groups: list[RobotsGroup] = field(default_factory=list)
    sitemaps: list[str] = field(default_factory=list)
    raw_text: str = ""

    # ------------------------------------------------------------------ parsing
    @classmethod
    def from_response(cls, host: str, http_status: int | None, text: str | None) -> "RobotsPolicy":
        if http_status is None or http_status >= 500:
            return cls(host=host, status="unreachable_disallow_all", http_status=http_status, raw_text=text or "")
        if 400 <= http_status < 500:
            return cls(host=host, status="unavailable_allow_all", http_status=http_status)
        pol = cls(host=host, status="parsed", http_status=http_status, raw_text=text or "")
        pol._parse(text or "")
        return pol

    def _parse(self, text: str) -> None:
        cur: RobotsGroup | None = None
        last_was_agent = False
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip().lower(), val.strip()
            if key == "user-agent":
                if cur is None or not last_was_agent:
                    cur = RobotsGroup()
                    self.groups.append(cur)
                cur.agents.append(val.lower())
                last_was_agent = True
                continue
            last_was_agent = False
            if key == "sitemap":
                self.sitemaps.append(val)
                continue
            if cur is None:
                continue
            if key in ("allow", "disallow"):
                cur.rules.append((key == "allow", val))
            elif key == "crawl-delay":
                try:
                    cur.crawl_delay = float(val)
                except ValueError:
                    pass
            elif key == "request-rate":
                m = re.match(r"(\d+)\s*/\s*(\d+(?:\.\d+)?)\s*([smh]?)", val)
                if m:
                    mult = {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(3)]
                    cur.request_rate = (int(m.group(1)), float(m.group(2)) * mult)
            elif key == "visit-time":
                m = re.match(r"(\d{2})(\d{2})\s*-\s*(\d{2})(\d{2})", val)
                if m:
                    cur.visit_time = (time(int(m.group(1)), int(m.group(2))), time(int(m.group(3)), int(m.group(4))))

    # ------------------------------------------------------------------ matching
    def group_for(self, user_agent: str) -> RobotsGroup | None:
        token = user_agent.split("/", 1)[0].strip().lower()
        best, best_len = None, -1
        star = None
        for g in self.groups:
            for a in g.agents:
                if a == "*":
                    star = star or g
                elif a and a in token and len(a) > best_len:
                    best, best_len = g, len(a)
        return best or star

    @staticmethod
    def _pattern_match(pattern: str, path: str) -> int:
        """Return matched length (pattern specificity) or -1."""
        if pattern == "":
            return -1
        anchored = pattern.endswith("$")
        pat = pattern[:-1] if anchored else pattern
        regex = "".join(".*" if ch == "*" else re.escape(ch) for ch in pat)
        regex = "^" + regex + ("$" if anchored else "")
        return len(pattern) if re.match(regex, path) else -1

    def can_fetch(self, user_agent: str, url: str) -> bool:
        if self.status == "unavailable_allow_all":
            return True
        if self.status == "unreachable_disallow_all":
            return False
        g = self.group_for(user_agent)
        if g is None:
            return True
        p = urlparse(url)
        path = unquote(p.path or "/") + (("?" + p.query) if p.query else "")
        if path.lower() == "/robots.txt":
            return True
        best_len, best_allow = -1, True
        for allow, pat in g.rules:
            n = self._pattern_match(unquote(pat), path)
            if n > best_len or (n == best_len and n >= 0 and allow):
                best_len, best_allow = n, allow
        return best_allow if best_len >= 0 else True

    def delay_for(self, user_agent: str) -> float:
        g = self.group_for(user_agent)
        if not g:
            return 0.0
        d = g.crawl_delay or 0.0
        if g.request_rate:
            n, secs = g.request_rate
            d = max(d, secs / max(n, 1))
        return d

    def in_visit_window(self, user_agent: str, now: datetime | None = None) -> bool:
        g = self.group_for(user_agent)
        if not g or not g.visit_time:
            return True
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).time()
        start, end = g.visit_time
        if start <= end:
            return start <= now <= end
        return now >= start or now <= end

    def visit_window(self, user_agent: str) -> tuple[time, time] | None:
        g = self.group_for(user_agent)
        return g.visit_time if g else None
