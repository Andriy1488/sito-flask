import json
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from threading import Lock
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from flask import Flask, jsonify, request, send_file
from model import select

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.json.ensure_ascii = False
SOURCES = [
    ("DOU", "https://dou.ua/lenta/news/feed/"),
    ("Українська правда", "https://www.pravda.com.ua/rss/view_news/"),
    ("Google Новини · спорт", "https://news.google.com/rss/search?q=" + quote("спорт Україна when:3d") + "&hl=uk&gl=UA&ceid=UA:uk"),
]
SAMPLE = json.loads((ROOT / "sample.json").read_text(encoding="utf-8"))
cache = {}
refresh_after = 0.0
lock = Lock()

def plain(value):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", unescape(value or ""))).split())

def parse_feed(raw, source):
    rows = []
    for item in ET.fromstring(raw).findall("./channel/item")[:60]:
        url = (item.findtext("link") or "").strip()
        title = plain(item.findtext("title"))
        if urlsplit(url).scheme not in ("https", "http") or not urlsplit(url).hostname or not title:
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate")).astimezone(timezone.utc).isoformat()
        except (ValueError, TypeError, AttributeError, OverflowError):
            when = ""
        rows.append(dict(title=title, url=url, summary=plain(item.findtext("description"))[:300],
                         source=plain(item.findtext("source")) or source, date=when))
    if not rows:
        raise ValueError("Empty feed")
    return rows

def fetch(source):
    name, url = source
    try:
        req = Request(url, headers={"User-Agent": "SitoNewsReader/1.0", "Accept": "application/rss+xml, application/xml, */*"})
        with urlopen(req, timeout=5) as page:
            raw = page.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Oversized feed")
        return name, parse_feed(raw, name)
    except (OSError, ValueError, ET.ParseError) as error:
        app.logger.warning("RSS %s: %s", name, type(error).__name__)
        return name, []

def load_news():
    global refresh_after
    with lock:
        if time.monotonic() >= refresh_after:
            all_ok = True
            with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
                for name, fresh in pool.map(fetch, SOURCES):
                    previous = cache.get(name, ([], False))[0]
                    cache[name] = (fresh or previous, bool(fresh))
                    all_ok = all_ok and bool(fresh)
            refresh_after = time.monotonic() + (600 if all_ok else 60)
        rows, seen_urls, seen_titles = [], set(), set()
        failed = []
        for name, (items, ok) in cache.items():
            if not ok:
                failed.append(name)
            for item in items:
                title = item["title"].casefold()
                if item["url"] not in seen_urls and title not in seen_titles:
                    rows.append(item)
                    seen_urls.add(item["url"])
                    seen_titles.add(title)
        if not rows:
            return SAMPLE, "archive", failed
        return rows, "partial" if failed else "live", failed

@app.get("/")
@app.get("/demo")
def index():
    return send_file(ROOT / "index.html")

@app.get("/api/news")
def news():
    raw = request.args.get("topics", "")
    topics = list(dict.fromkeys(t.strip().casefold() for t in re.split(r"[,;]", raw) if t.strip()))
    if len(raw) > 180 or len(topics) > 8 or any(len(t) > 45 for t in topics):
        return jsonify(error="Введи до 8 тем, до 45 символів кожна і до 180 символів загалом."), 400
    if request.args.get("demo") == "1":
        rows, mode, failed = SAMPLE, "demo", []
    else:
        rows, mode, failed = load_news()
    result = select(rows, topics)
    return jsonify(articles=result, count=len(result), mode=mode, unavailable=failed, topics=topics)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "7860")))

