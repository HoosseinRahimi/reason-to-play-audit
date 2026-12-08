#!/usr/bin/env python3
"""Quick link checker for the Space front page.

Checks README.md and index.html: relative links/images resolve to existing files or
directories, in-page / README anchors exist, the HF Space YAML front matter parses, and
no obvious private strings (home paths, e-mail addresses) appear. External http(s) links are
only listed (not fetched). Exit code 1 on any failure.

Usage (from space/):  python scripts/check_links.py
"""
from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
errors: list[str] = []
external: set[str] = set()


def slug(h: str) -> str:
    h = re.sub(r"`|\*|<[^>]+>", "", h).strip().lower()
    h = re.sub(r"[^\w\- ]", "", h)
    return h.replace(" ", "-")


def check_target(src: str, url: str, anchors: set[str], other_anchors: dict[str, set[str]]) -> None:
    url = url.strip()
    if not url or url.startswith(("mailto:", "data:")):
        return
    if url.startswith(("http://", "https://")):
        external.add(url)
        return
    u = urlparse(url)
    if not u.path:  # pure anchor
        if u.fragment and u.fragment not in anchors:
            errors.append(f"{src}: missing anchor #{u.fragment}")
        return
    p = (ROOT / unquote(u.path)).resolve()
    if not p.exists():
        errors.append(f"{src}: missing target {url}")
    elif u.fragment and p.name in other_anchors and u.fragment not in other_anchors[p.name]:
        errors.append(f"{src}: missing anchor #{u.fragment} in {p.name}")


def md_anchors(text: str) -> set[str]:
    return {slug(m.group(2)) for m in re.finditer(r"^(#{1,6})\s+(.*)$", text, re.M)}


class H(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for k in ("href", "src"):
            if k in a and a[k]:
                self.links.append(a[k])
        if "id" in a:
            self.ids.add(a["id"])


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", readme, re.S)
    if not m:
        errors.append("README.md: no YAML front matter")
    else:
        fm = {}
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            fm[k.strip()] = v.strip()
        for k in ("title", "sdk", "app_file"):
            if not fm.get(k):
                errors.append(f"front matter: missing {k}")
        if fm.get("sdk") != "static":
            errors.append("front matter: sdk should be static")
        if not (ROOT / fm.get("app_file", "index.html")).exists():
            errors.append("front matter: app_file missing")
        if len(fm.get("title", "")) > 100:
            errors.append("front matter: title too long")

    r_anchors = md_anchors(readme)
    body = re.sub(r"```.*?```", "", readme, flags=re.S)
    for mm in re.finditer(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", body):
        check_target("README.md", mm.group(1), r_anchors, {})

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    h = H()
    h.feed(html)
    for l in h.links:
        check_target("index.html", l, h.ids, {"README.md": r_anchors})

    for name in ("README.md", "index.html"):
        t = (ROOT / name).read_text(encoding="utf-8")
        for pat in (r"/home/", r"[\w.+-]+@[\w-]+\.[\w.]+", r"/Users/"):
            for mm in re.finditer(pat, t):
                errors.append(f"{name}: suspicious string {mm.group(0)!r}")

    print(f"external links (not fetched): {len(external)}")
    for e in sorted(external):
        print("  ", e)
    for e in errors:
        print("FAIL", e)
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
