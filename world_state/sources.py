"""Thin adapters for free sources. Each adapter returns raw or parsed records."""
from __future__ import annotations
from datetime import datetime, date, timedelta, timezone
from urllib.parse import quote
import logging
from .http_client import HttpClient, DownloadError
from .source_parsers import parse_companyfacts, parse_filings, parse_fred_csv, parse_stooq_csv, parse_yahoo_chart, parse_gdelt, parse_news_rss, parse_sec_document, now_utc

class SecSource:
    def __init__(self, http: HttpClient, user_agent: str, ttl: float = 18):
        if not user_agent or "@" not in user_agent:
            raise ValueError("Set SEC_USER_AGENT to an identifying name and real contact email (SEC fair-access policy).")
        self.http, self.ttl = http, ttl

    def cik_map(self) -> dict[str, int]:
        obj = self.http.json("https://www.sec.gov/files/company_tickers.json", ttl_hours=24 * 7)
        return {str(x["ticker"]).upper(): int(x["cik_str"]) for x in obj.values()}

    def documents(self, filings: list[dict], include_exhibits: bool = False) -> list[dict]:
        """Download selected primary filings; optionally fetch earnings-related 99.x exhibits."""
        out = []
        for event in filings:
            url = event.get("url", "")
            if not url:
                continue
            raw = self.http.get(url, ttl_hours=24 * 30)
            out.append(parse_sec_document(event, raw, now_utc()))
            if not include_exhibits:
                continue
            # index.json is a directory listing, not a document text search API.
            base = url.rsplit("/", 1)[0]
            try:
                index = self.http.json(base + "/index.json", ttl_hours=24 * 30)
                files = index.get("directory", {}).get("item", [])
                exhibits = [x.get("name", "") for x in files if x.get("name", "").lower().endswith((".htm", ".html"))
                            and any(z in x.get("name", "").lower() for z in ("ex99", "ex-99", "exhibit99", "exhibit_99"))]
                for name in exhibits[:2]:
                    exhibit_url = base + "/" + name
                    exhibit = parse_sec_document(event, self.http.get(exhibit_url, ttl_hours=24 * 30),
                                                 now_utc(), url=exhibit_url)
                    exhibit["title"] = event["title"] + " — exhibit " + name
                    out.append(exhibit)
            except (ValueError, DownloadError):
                # Primary document is still preserved if listing/exhibit is unavailable.
                continue
        return out

    def company(self, ticker: str, cik: int, earliest: str) -> tuple[list[dict], list[dict]]:
        code = f"{cik:010d}"
        facts = self.http.json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{code}.json", ttl_hours=self.ttl)
        submissions = self.http.json(f"https://data.sec.gov/submissions/CIK{code}.json", ttl_hours=min(self.ttl, 6))
        stamp = now_utc()
        return parse_companyfacts(ticker, facts, earliest), parse_filings(ticker, submissions, earliest, stamp)

class FredSource:
    def __init__(self, http: HttpClient, api_key: str = "", ttl: float = 12):
        self.http, self.api_key, self.ttl = http, api_key, ttl

    def series(self, series_id: str, earliest: str, vintage_date: str | None = None) -> list[dict]:
        collected = now_utc()
        if vintage_date:
            if not self.api_key:
                raise ValueError("FRED_API_KEY is required for ALFRED historical-vintage queries")
            obj = self.http.json("https://api.stlouisfed.org/fred/series/observations", params={
                "api_key": self.api_key, "series_id": series_id, "file_type": "json",
                "realtime_start": vintage_date, "realtime_end": vintage_date,
                "observation_start": earliest, "limit": 100000}, ttl_hours=24 * 365)
            available = (datetime.combine(date.fromisoformat(vintage_date) + timedelta(days=1),
                                          datetime.min.time(), timezone.utc)).isoformat()
            return [{"series": series_id, "date": x["date"], "value": float(x["value"]),
                     "collected_at": collected, "available_at": available,
                     "vintage": f"alfred:{vintage_date}", "pit_safe_history": 1}
                    for x in obj.get("observations", []) if x.get("value") not in (None, ".")]
        raw = self.http.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={
            "id": series_id, "cosd": earliest}, ttl_hours=self.ttl)
        rows = parse_fred_csv(series_id, raw, collected)
        for r in rows:
            r["vintage"] = "retrieved:" + collected  # preserve snapshots, don't rewrite old vintages
        return rows

class PriceSource:
    def __init__(self, http: HttpClient, ttl: float = 10):
        self.http, self.ttl = http, ttl

    def ticker(self, ticker: str, start: str, end: str) -> list[dict]:
        collected = now_utc()
        stooq_error = None
        try:
            raw = self.http.get("https://stooq.com/q/d/l/", params={
                "s": ticker.lower() + ".us", "i": "d", "d1": start.replace("-", ""),
                "d2": end.replace("-", "")}, ttl_hours=self.ttl)
            records = parse_stooq_csv(ticker, raw, collected)
            if records:
                return records
            stooq_error = "empty Stooq result"
        except (ValueError, DownloadError) as exc:
            stooq_error = str(exc)
        try:
            period1 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
            period2 = int((datetime.fromisoformat(end).replace(tzinfo=timezone.utc) + timedelta(days=1)).timestamp())
            obj = self.http.json(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}",
                                 params={"period1": period1, "period2": period2, "interval": "1d"},
                                 ttl_hours=self.ttl)
            records = parse_yahoo_chart(ticker, obj, collected)
            if records:
                return records
            raise ValueError("empty Yahoo result")
        except (ValueError, DownloadError) as exc:
            raise DownloadError(f"Price data failed for {ticker}: Stooq: {stooq_error}; Yahoo fallback: {exc}") from exc

LOG = logging.getLogger(__name__)

# Narrow searches produce far less irrelevant top-of-feed coverage than a broad
# NVIDIA search. Every result is still classified locally; Google may ignore terms.
NEWS_QUERIES = {
    "earnings": '"Nvidia" (earnings OR revenue OR guidance OR outlook OR results)',
    "leadership": '("Nvidia" OR "Jensen Huang") (CEO OR board OR resigns OR reinstated OR investigation)',
    "policy": '"Nvidia" (export OR sanction OR tariff OR restrictions OR licensing OR China)',
    "product_supply": '"Nvidia" (Blackwell OR Hopper OR Rubin OR "AI chip" OR supply OR TSMC)',
    "demand_capex": '("Nvidia" OR "AI accelerators") (Microsoft OR Meta OR Amazon OR Google OR capex OR contracts)',
}

class NewsSource:
    def __init__(self, http: HttpClient, ttl: float = 3):
        self.http, self.ttl = http, ttl

    def historical_window(self, ticker: str, start: str, end_exclusive: str,
                          maxrecords: int = 100, topic: str = 'earnings') -> list[dict]:
        """Fetch a focused dated RSS window; never assume it is exhaustive."""
        if topic not in NEWS_QUERIES:
            raise ValueError(f'Unknown news topic: {topic}')
        query = NEWS_QUERIES[topic] if ticker == 'NVDA' else f'"{ticker}"'
        raw = self.http.get('https://news.google.com/rss/search', params={
            'q': f'{query} after:{start} before:{end_exclusive}',
            'hl': 'en-US', 'gl': 'US', 'ceid': 'US:en'}, ttl_hours=24 * 30)
        rows = parse_news_rss(ticker, raw, now_utc(), maxrecords)
        # Google may return results outside the requested range.
        rows = [r for r in rows if r.get('observed_at') and start <= r['observed_at'][:10] < end_exclusive]
        for r in rows:
            r['metadata']['search_topic'] = topic
        return rows

    def recent(self, ticker: str, days: int = 3) -> list[dict]:
        """Recent focused RSS searches, not a general top-N headline feed."""
        if days < 1 or days > 85:
            raise ValueError('Recent news-days must be 1..85')
        end = datetime.now(timezone.utc).date() + timedelta(days=1)
        start = end - timedelta(days=days)
        combined = {}
        failures = []
        for topic in NEWS_QUERIES:
            try:
                for r in self.historical_window(ticker, start.isoformat(), end.isoformat(), topic=topic):
                    combined.setdefault(r['event_id'], r)
            except (DownloadError, ValueError) as exc:
                failures.append(f'{topic}: {exc}')
                LOG.warning('Recent news query %s failed: %s', topic, exc)
        if failures and not combined:
            raise DownloadError('All focused RSS queries failed: ' + '; '.join(failures))
        return list(combined.values())
