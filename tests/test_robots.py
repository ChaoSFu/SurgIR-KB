from datetime import datetime, timezone

from surgir_kb.common.robots import RobotsPolicy

UA = "SurgIR-KB-ResearchBot/1.0"
BBRAUN = """User-agent: *
Disallow: /*/account
Disallow: /*/cart
Disallow: /error
Sitemap: https://x/sitemap.xml
"""
ECAT = """User-agent: *
Disallow: /cart
Request-rate: 1/10
Crawl-delay: 10
Visit-time: 0400-0845
User-agent: MJ12bot
Disallow: /
"""


def test_wildcard_rules():
    p = RobotsPolicy.from_response("h", 200, BBRAUN)
    assert not p.can_fetch(UA, "https://h/en-01/account/orders")
    assert p.can_fetch(UA, "https://h/en-01/p/BC606R/metzenbaum")
    assert not p.can_fetch(UA, "https://h/error")
    assert p.sitemaps == ["https://x/sitemap.xml"]


def test_status_semantics_rfc9309():
    assert RobotsPolicy.from_response("h", 404, "").can_fetch(UA, "https://h/anything")
    assert not RobotsPolicy.from_response("h", 500, "").can_fetch(UA, "https://h/anything")
    assert not RobotsPolicy.from_response("h", None, "").can_fetch(UA, "https://h/anything")


def test_delay_and_visit_time():
    p = RobotsPolicy.from_response("h", 200, ECAT)
    assert p.delay_for(UA) == 10
    assert p.in_visit_window(UA, datetime(2026, 1, 1, 5, 0, tzinfo=timezone.utc))
    assert not p.in_visit_window(UA, datetime(2026, 1, 1, 3, 59, tzinfo=timezone.utc))
    assert not p.can_fetch("MJ12bot/1.0", "https://h/x")
    assert p.can_fetch(UA, "https://h/eDoc/abc")


def test_longest_match_allow_wins():
    p = RobotsPolicy.from_response("h", 200, "User-agent: *\nDisallow: /p/\nAllow: /p/ok$\n")
    assert p.can_fetch(UA, "https://h/p/ok")
    assert not p.can_fetch(UA, "https://h/p/ok2")
