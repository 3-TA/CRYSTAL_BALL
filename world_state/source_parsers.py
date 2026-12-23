"""Source-specific parsing into consistent, provenance-rich records."""
from __future__ import annotations
import csv
from datetime import datetime, date, timedelta, timezone
from io import StringIO
from zoneinfo import ZoneInfo
from typing import Any
from .config import SEC_METRICS, SEC_METRIC_UNITS

UTC = timezone.utc
NY = ZoneInfo("America/New_York")

def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

def published_day_fallback(filed: str) -> str:
    """Deliberately conservative SEC availability (time often ambiguous in SEC JSON)."""
    return datetime.combine(date.fromisoformat(filed) + timedelta(days=2), datetime.min.time(), UTC).isoformat()

def market_available(day: str) -> str:
    """Price bar can be used only once the US session has closed."""
    return datetime.combine(date.fromisoformat(day), datetime.min.time()).replace(
        hour=16, minute=30, tzinfo=NY).astimezone(UTC).isoformat()

def parse_companyfacts(ticker: str, data: dict, earliest: str) -> list[dict]:
    """Preserve filing vintages and duration/instant concepts; never guess missing segments."""
    us_gaap = data.get("facts", {}).get("us-gaap", {})
    result, seen = [], set()
    for metric, candidate_tags in SEC_METRICS.items():
        for tag in candidate_tags:
            concept = us_gaap.get(tag, {})
            units = concept.get("units", {})
            unit = SEC_METRIC_UNITS[metric]
            for fact in units.get(unit, []):
                if fact.get("form") not in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
                    continue
                end = fact.get("end")
                filed = fact.get("filed")
                accn = fact.get("accn", "")
                if not end or not filed or not accn or end < earliest or not isinstance(fact.get("val"), (int, float)):
                    continue
                start = fact.get("start", "")
                key = (ticker, metric, tag, unit, start, end, accn)
                if key in seen:
                    continue
                seen.add(key)
                duration = (date.fromisoformat(end) - date.fromisoformat(start)).days if start else None
                result.append({"ticker": ticker, "metric": metric, "tag": tag, "unit": unit,
                               "value": float(fact["val"]), "period_start": start, "period_end": end,
                               "duration_days": duration, "filed_date": filed,
                               "available_at": published_day_fallback(filed), "accession": accn,
                               "form": fact["form"], "fiscal_year": fact.get("fy"),
                               "fiscal_period": fact.get("fp"), "frame": fact.get("frame", ""),
                               "source": "sec_companyfacts", "timestamp_quality": "filing_date_plus_2d"})
    return result

def parse_filings(ticker: str, data: dict, earliest: str, collected_at: str) -> list[dict]:
    recent = data.get("filings", {}).get("recent", {})
    cols = ["accessionNumber", "filingDate", "form", "primaryDocument", "primaryDocDescription", "acceptanceDateTime"]
    n = len(recent.get("accessionNumber", []))
    rows = []
    cik = int(data.get("cik", 0))
    for i in range(n):
        r = {col: (recent.get(col, [])[i] if i < len(recent.get(col, [])) else "") for col in cols}
        if r["form"] not in {"8-K", "8-K/A", "10-K", "10-Q", "6-K"} or not r["filingDate"] or r["filingDate"] < earliest:
            continue
        accession = r["accessionNumber"]
        primary = r["primaryDocument"]
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{primary}" if primary else ""
        rows.append({"event_id": f"sec:{accession}", "entity": ticker, "event_type": "filing",
                     "title": f"{ticker} {r['form']}: {r['primaryDocDescription'] or primary}",
                     "url": url, "observed_at": r["filingDate"] + "T00:00:00+00:00",
                     "available_at": published_day_fallback(r["filingDate"]),
                     "collected_at": collected_at, "source": "sec_submissions", 
                     "metadata": {"accession": accession, "form": r["form"],
                                  "acceptance_raw": r["acceptanceDateTime"],
                                  "timestamp_quality": "filing_date_plus_2d", "note": "Filing event, not extracted event content"}})
    return rows

def parse_fred_csv(series: str, raw: bytes, collected_at: str) -> list[dict]:
    text = raw.decode("utf-8-sig", errors="replace").strip()
    if text.startswith("<") or "Exceeded" in text[:150]:
        raise ValueError(f"FRED returned HTML/error instead of CSV for {series}")
    reader = csv.DictReader(StringIO(text))
    if not reader.fieldnames:
        raise ValueError(f"Missing FRED headers for {series}")
    date_field = next((x for x in ("DATE", "observation_date", "date") if x in reader.fieldnames), None)
    value_field = series if series in reader.fieldnames else next((x for x in reader.fieldnames if x != date_field), None)
    if not date_field or not value_field:
        raise ValueError(f"Unexpected FRED headers for {series}: {reader.fieldnames}")
    out = []
    for row in reader:
        value = row[value_field]
        if not value or value == ".":
            continue
        try:
            out.append({"series": series, "date": date.fromisoformat(row[date_field]).isoformat(),
                        "value": float(value), "collected_at": collected_at, "available_at": collected_at,
                        "vintage": "latest_at_collection", "pit_safe_history": 0})
        except (ValueError, TypeError):
            continue
    return out

def parse_stooq_csv(ticker: str, raw: bytes, collected_at: str) -> list[dict]:
    text = raw.decode("utf-8-sig", errors="replace").strip()
    reader = csv.DictReader(StringIO(text))
    if not {"Date", "Open", "High", "Low", "Close", "Volume"}.issubset(reader.fieldnames or []):
        raise ValueError(f"Stooq returned unexpected content for {ticker}: {text[:100]}")
    rows = []
    for r in reader:
        try:
            day = date.fromisoformat(r["Date"]).isoformat()
            rows.append({"ticker": ticker, "date": day, "open": float(r["Open"]),
                         "high": float(r["High"]), "low": float(r["Low"]),
                         "close": float(r["Close"]), "volume": int(float(r["Volume"])),
                         "adjusted_close": None, "available_at": market_available(day),
                         "collected_at": collected_at, "source": "stooq", "historical_adjustment_warning": 1})
        except (ValueError, TypeError):
            continue
    return rows

def parse_yahoo_chart(ticker: str, obj: dict, collected_at: str) -> list[dict]:
    chart = obj.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo chart error for {ticker}: {chart['error']}")
    result = (chart.get("result") or [None])[0]
    if not result:
        raise ValueError(f"No Yahoo chart series for {ticker}")
    quote = result.get("indicators", {}).get("quote", [{}])[0]
    adj_nodes = result.get("indicators", {}).get("adjclose") or [{}]
    adjclose = adj_nodes[0].get("adjclose", [])
    rows = []
    for i, ts in enumerate(result.get("timestamp", [])):
        try:
            def n(field):
                v = quote.get(field, [])[i]
                return float(v) if v is not None else None
            close = n("close")
            if close is None:
                continue
            day = datetime.fromtimestamp(ts, NY).date().isoformat()
            rows.append({"ticker": ticker, "date": day, "open": n("open"), "high": n("high"),
                         "low": n("low"), "close": close, "volume": n("volume"),
                         "adjusted_close": float(adjclose[i]) if i < len(adjclose) and adjclose[i] is not None else None,
                         "available_at": market_available(day), "collected_at": collected_at,
                         "source": "yahoo_unofficial", "historical_adjustment_warning": 1})
        except (IndexError, ValueError, TypeError):
            continue
    return rows

def parse_gdelt(ticker: str, data: dict, collected_at: str) -> list[dict]:
    out = []
    for article in data.get("articles", []):
        url = article.get("url", "")
        if not url:
            continue
        # GDELT seendate is an index observation, NOT verified original publication.
        observed = article.get("seendate", "")
        try:
            observed_at = datetime.strptime(observed, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).isoformat()
        except ValueError:
            observed_at = None
        import hashlib
        event_id = "gdelt:" + hashlib.sha256(url.encode()).hexdigest()[:24]
        out.append({"event_id": event_id, "entity": ticker, "event_type": "news_mention",
                    "title": article.get("title", ""), "url": url, "observed_at": observed_at,
                    "available_at": collected_at, "collected_at": collected_at, "source": "gdelt",
                     "metadata": {"domain": article.get("domain"),
                                               "language": article.get("language"),
                                               "source_country": article.get("sourcecountry"),
                                               "timestamp_quality": "first_seen_not_publication",
                                               "note": "Discovery only; not a verified real-world event"}})
    return out

def parse_news_rss(ticker: str, raw: bytes, collected_at: str, maxrecords: int = 100) -> list[dict]:
    """Parse Google News RSS articles. Feed dates are hints, not verified publication times."""
    from xml.etree import ElementTree as ET
    from email.utils import parsedate_to_datetime
    from hashlib import sha256
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("News RSS returned invalid XML") from exc
    channel = root.find("channel")
    if root.tag != "rss" or channel is None:
        raise ValueError("News RSS returned unexpected XML format")
    out = []
    for item in channel.findall("item")[:maxrecords]:
        link = (item.findtext("link") or "").strip()
        if not link:
            continue
        published = (item.findtext("pubDate") or "").strip()
        try:
            observed_at = parsedate_to_datetime(published).astimezone(UTC).isoformat()
        except (ValueError, TypeError, OverflowError):
            observed_at = None
        source = item.find("source")
        out.append({"event_id": "rss:" + sha256(link.encode()).hexdigest()[:24], "entity": ticker,
                    "event_type": "news_mention", "title": (item.findtext("title") or "").strip(),
                    "url": link, "observed_at": observed_at, "available_at": collected_at,
                    "collected_at": collected_at, "source": "google_news_rss", 
                    "metadata": {"publisher": source.text if source is not None else None,
                                 "timestamp_quality": "feed_pubdate_unverified",
                                 "note": "Article discovery only, not verified event; link may be a Google redirect"}})
    return out

def parse_sec_document(event: dict, raw: bytes, collected_at: str, url: str | None = None) -> dict:
    """Extract readable filing text; source document is retained separately in HTTP cache."""
    from bs4 import BeautifulSoup
    import re
    from hashlib import sha256
    text = raw.decode("utf-8", errors="replace")
    soup = BeautifulSoup(text, "html.parser")
    for node in soup(["script", "style", "noscript"]):
        node.decompose()
    body = re.sub(r"[ \t]+", " ", soup.get_text("\n", strip=True))
    body = re.sub(r"\n{3,}", "\n\n", body)
    location = url or event["url"]
    return {"document_id": "sec-doc:" + sha256(location.encode()).hexdigest()[:28],
            "entity": event["entity"], "title": event["title"], "url": location,
            "body": body[:1000000], "body_truncated": int(len(body) > 1000000),
            "available_at": event["available_at"], "collected_at": collected_at,
            "source": "sec_filing_document", "filing_event_id": event["event_id"]}
