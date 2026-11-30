"""Source audit (phase 2): access, content scope, data origin, authority and licence signals for a registered URL.

Signals are collected from the page itself (and only the URLs the registry lists): HTTP / robots outcome, title,
visible words, headings, images and their hosts, authorship and date metadata, reference lists, copyright and licence
notices (Creative Commons links), terms links, AI-generation disclosures, veterinary vocabulary and login / paywall hints.
The licence decision itself is recorded in the registry with its basis; these signals are the evidence for it.
"""
from __future__ import annotations

import re
from collections import Counter
from urllib.parse import urljoin, urlparse

CC = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z\-]+)/?([\d.]+)?", re.I)
AI_DISCLOSURE = re.compile(r"\b(AI[- ]generated|generated (by|with|using) (AI|artificial intelligence|ChatGPT|GPT)|written (by|with) (AI|ChatGPT)|ChatGPT|large language model)\b", re.I)
VET = re.compile(r"\b(veterinar\w*|canine|feline|equine|bovine|dogs?|cats?|horses?|small animal|large animal)\b", re.I)
PAYWALL = re.compile(r"\b(log ?in to (view|continue|access)|sign in to (view|continue)|subscribe to (read|continue)|members? only|premium content|enrol(l)? to (view|access))\b", re.I)


def audit_html(html: bytes, url: str) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript"]):
        t.extract()
    text = soup.get_text(" ", strip=True)
    words = len(text.split())
    meta = {m.get("name") or m.get("property"): m.get("content") for m in soup.find_all("meta") if (m.get("name") or m.get("property")) and m.get("content")}
    links = [(a.get_text(" ", strip=True)[:60], urljoin(url, a["href"])) for a in soup.find_all("a", href=True)]
    imgs = [urljoin(url, i.get("data-src") or i.get("src") or "") for i in soup.find_all("img")]
    host = urlparse(url).hostname
    return {
        "title": (soup.title.get_text(strip=True) if soup.title else None),
        "visible_words": words, "headings": [h.get_text(" ", strip=True)[:70] for h in soup.find_all(["h1", "h2", "h3"])][:40],
        "n_headings": len(soup.find_all(["h1", "h2", "h3", "h4"])), "n_images": len(imgs),
        "image_hosts": dict(Counter(urlparse(u).hostname for u in imgs if u.startswith("http")).most_common(6)),
        "n_links": len(links), "n_internal_links": sum(urlparse(u).hostname == host for _, u in links),
        "author_meta": {k: v for k, v in meta.items() if k and re.search(r"author|creator|publisher|article:(published|modified)_time|og:site_name", k, re.I)},
        "cc_licences": sorted({f"CC {m.group(2).upper()} {m.group(3) or ''}".strip() for _, u in links for m in [CC.search(u)] if m}),
        "copyright_notices": sorted({re.sub(r"\s+", " ", m.group(0))[:140] for m in re.finditer(r"[^.]{0,60}(©|Copyright|All rights reserved)[^.]{0,80}", text)})[:4],
        "terms_links": sorted({u for t, u in links if re.search(r"terms|conditions|legal|licen[cs]e|copyright|disclaimer|usage", t + " " + u, re.I)})[:8],
        "ai_disclosure": sorted({m.group(0) for m in AI_DISCLOSURE.finditer(text)})[:5],
        "veterinary_terms": dict(Counter(m.group(0).lower() for m in VET.finditer(text)).most_common(8)),
        "paywall_or_login_hints": sorted({m.group(0) for m in PAYWALL.finditer(text)})[:5],
        "has_reference_list": bool(re.search(r"\b(references|bibliography|works cited|sources)\b", " ".join(h.get_text() for h in soup.find_all(["h2", "h3", "h4"])), re.I)),
    }
