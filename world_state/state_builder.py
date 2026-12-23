"""Transparent baseline state builder; NOT a trained latent-variable or sentiment model."""
from __future__ import annotations
from datetime import datetime, date, timezone
from math import log, sqrt
from statistics import stdev
from .config import SEC_METRICS


def _feature(value, unit, source, observed, note="", **kwargs):
    return {"value": round(float(value), 6) if value is not None else None, "unit": unit,
            "source": source, "observation_date": observed, "note": note, **kwargs}


def _safe_pct(current, previous):
    return 100 * (current / previous - 1) if previous not in (None, 0) and current is not None else None


def build_state(db, asof: str, entity: str = "NVDA", verified_news=None) -> dict:
    """Only uses available_at <= asof; missing inputs remain explicitly missing."""
    day = asof[:10]
    state = {"entity": entity, "asof": asof, "state_type": "interpretable_baseline_v1",
             "warnings": ["Not an AI-derived latent state or sentiment estimate.",
                          "SEC filing availability uses a conservative date-only fallback (+2 days).",
                          "Downloaded historic prices may be retroactively adjusted; verify for rigorous backtests.",
                          "Keyless FRED observations are current-vintage snapshots, not historical ALFRED vintages."],
             "factors": {}, "events": [], "coverage": {}}

    def add(name, value, unit, source, observed, note="", **kwargs):
        state["factors"][name] = _feature(value, unit, source, observed, note, **kwargs)

    price_cache = {}
    def prices(ticker):
        if ticker not in price_cache:
            price_cache[ticker] = db.query("""SELECT * FROM prices WHERE ticker=? AND date<=?
                AND available_at<=? ORDER BY date DESC LIMIT 300""", (ticker, day, asof))
        return price_cache[ticker]

    def ret(ticker, n):
        rows = prices(ticker)
        if len(rows) <= n or not rows[n]["close"]:
            return None
        return _safe_pct(rows[0]["close"], rows[n]["close"])

    for ticker in (entity, "SOXX", "SPY", "QQQ"):
        rows = prices(ticker)
        if rows:
            add(f"{ticker}.close", rows[0]["close"], "USD/share", "market", rows[0]["date"])
        for period in (5, 20, 60):
            x = ret(ticker, period)
            if x is not None:
                add(f"{ticker}.return_{period}d", x, "%", "market", rows[0]["date"])
    if len(prices(entity)) >= 21:
        closes = [r["close"] for r in prices(entity)[:21]]
        if all(x > 0 for x in closes):
            log_rets = [log(closes[i] / closes[i + 1]) for i in range(20)]
            add(f"{entity}.volatility_20d_annualized", stdev(log_rets) * sqrt(252) * 100,
                "%", "market", prices(entity)[0]["date"])
    for t1, t2 in ((entity, "SOXX"), ("SOXX", "SPY"), (entity, "SPY")):
        if ret(t1, 20) is not None and ret(t2, 20) is not None:
            add(f"{t1}_minus_{t2}.relative_return_20d", ret(t1, 20) - ret(t2, 20),
                "percentage_points", "market", day)

    # SEC facts are retained by accession, so as-of filtering excludes restatements filed later.
    def reported(ticker: str, metric: str, duration="quarter"):
        records = db.query("""SELECT * FROM fundamentals WHERE ticker=? AND metric=?
            AND available_at<=? AND period_end<=? ORDER BY period_end DESC, available_at DESC""",
            (ticker, metric, asof, day))
        lo, hi = (70, 110) if duration == "quarter" else (320, 390)
        choices = [r for r in records if r["duration_days"] is not None and lo <= r["duration_days"] <= hi]
        priorities = SEC_METRICS.get(metric, ())
        choices.sort(key=lambda r: (r["period_end"], r["available_at"],
                                    -priorities.index(r["tag"]) if r["tag"] in priorities else -999), reverse=True)
        unique = {}
        for r in choices:
            unique.setdefault(r["period_end"], r)
        return list(unique.values())

    def fundamental(ticker, metric, duration="quarter"):
        recs = reported(ticker, metric, duration)
        if not recs:
            return
        r = recs[0]
        add(f"{ticker}.{metric}_{duration}", r["value"], "USD/shares" if metric == "diluted_eps" else "USD",
            "sec_companyfacts", r["period_end"], f"Period {r['period_start']} to {r['period_end']}; filed {r['filed_date']}",
            accession=r["accession"], available_at=r["available_at"])
        if metric == "revenue":
            curr_end = date.fromisoformat(r["period_end"])
            previous = next((old for old in recs[1:] if 320 <= (curr_end - date.fromisoformat(old["period_end"])).days <= 410), None)
            if previous:
                growth = _safe_pct(r["value"], previous["value"])
                if growth is not None:
                    add(f"{ticker}.revenue_yoy_{duration}", growth, "%", "sec_companyfacts",
                        r["period_end"], f"Compared with {previous['period_end']}")

    for ticker in (entity, "MSFT", "GOOGL", "AMZN", "META", "ORCL", "AMD", "AVGO", "MU"):
        fundamental(ticker, "revenue", "quarter")
    for metric in ("gross_profit", "operating_income", "research_development", "net_income", "diluted_eps"):
        fundamental(entity, metric, "quarter")
    for metric in ("revenue", "operating_cashflow", "capex"):
        fundamental(entity, metric, "annual")

    # Ratio only when numerator and denominator refer to the exact same accounting period.
    revenue = reported(entity, "revenue")
    for numerator, label in (("gross_profit", "gross_margin"), ("operating_income", "operating_margin")):
        arr = reported(entity, numerator)
        if revenue and arr:
            same_period = next((r for r in arr if r["period_start"] == revenue[0]["period_start"]
                                and r["period_end"] == revenue[0]["period_end"]), None)
            if same_period and revenue[0]["value"]:
                add(f"{entity}.{label}_quarter", 100 * same_period["value"] / revenue[0]["value"],
                    "%", "sec_companyfacts", same_period["period_end"])

    for metric in ("cash", "inventories"):
        recs = db.query("""SELECT * FROM fundamentals WHERE ticker=? AND metric=? AND period_start=''
            AND available_at<=? AND period_end<=? ORDER BY period_end DESC, available_at DESC LIMIT 1""",
            (entity, metric, asof, day))
        if recs:
            r = recs[0]
            add(f"{entity}.{metric}_balance", r["value"], "USD", "sec_companyfacts", r["period_end"])

    series_ids = ("DGS10", "DGS2", "FEDFUNDS", "SOFR", "VIXCLS", "BAMLH0A0HYM2",
                  "CPIAUCSL", "UNRATE", "INDPRO", "GDPC1", "DTWEXBGS")
    macro_cache = {}
    for series in series_ids:
        # For each historical observation, select only revisions known by asof.
        rows = db.query("""SELECT * FROM macro WHERE series=? AND date<=? AND available_at<=?
            ORDER BY date DESC, available_at DESC LIMIT 450""", (series, day, asof))
        unique = {}
        for r in rows:
            unique.setdefault(r["date"], r)
        macro_cache[series] = list(unique.values())
        if unique:
            r = next(iter(unique.values()))
            add(f"macro.{series}", r["value"], "source_units", "FRED", r["date"],
                "Latest snapshot collected locally" if not r["pit_safe_history"] else "ALFRED point-in-time vintage",
                pit_safe_history=bool(r["pit_safe_history"]), vintage=r["vintage"])

    if macro_cache["DGS10"] and macro_cache["DGS2"]:
        # Latest observation dates can differ by a day: explicitly report the misalignment.
        ten, two = macro_cache["DGS10"][0], macro_cache["DGS2"][0]
        add("macro.yield_curve_10y_minus_2y", ten["value"] - two["value"], "percentage_points",
            "FRED_derived", max(ten["date"], two["date"]), f"Dates: {ten['date']} and {two['date']}")
    if len(macro_cache["DGS10"]) > 20:
        rows = macro_cache["DGS10"]
        add("macro.yield_10y_change_20_obs", rows[0]["value"] - rows[20]["value"],
            "percentage_points", "FRED_derived", rows[0]["date"])
    for series, offset, label in (("CPIAUCSL", 12, "cpi_yoy"), ("UNRATE", 3, "unemployment_change_3obs")):
        rows = macro_cache[series]
        if len(rows) > offset:
            value = _safe_pct(rows[0]["value"], rows[offset]["value"]) if series == "CPIAUCSL" else rows[0]["value"] - rows[offset]["value"]
            if value is not None:
                add(f"macro.{label}", value, "%" if series == "CPIAUCSL" else "percentage_points",
                    "FRED_derived", rows[0]["date"], f"Compared with {rows[offset]['date']}")

    # ONLY distinct, date-bounded event candidates enter the current state.
    # The feed pubDate is the article date, NOT confirmation of the event's date.
    state["events"] = db.query("""SELECT s.story_id AS event_id,s.entity,'candidate_event' AS event_type,
        s.event_kind,s.topic,s.relevance,s.title,s.publication_date AS published_date,
        NULL AS event_date,'headline_only' AS evidence_level,s.article_count,
        (SELECT COUNT(DISTINCT a.publisher) FROM news_articles a
         WHERE a.story_id=s.story_id AND a.available_at<=?) AS publishers,
        (SELECT a.url FROM news_articles a WHERE a.story_id=s.story_id AND a.available_at<=?
         ORDER BY a.published_at ASC LIMIT 1) AS url
        FROM news_stories s WHERE s.entity=? AND s.publication_date<=? AND EXISTS
        (SELECT 1 FROM news_articles a WHERE a.story_id=s.story_id AND a.available_at<=?)
        ORDER BY s.publication_date DESC,s.relevance DESC,s.story_id DESC LIMIT 25""",
        (asof, asof, entity, day, asof))
    verified_count = None
    if verified_news is not None:
        from news_classifier.verified_state import state_events
        verified = state_events(db, verified_news, asof, entity)
        verified_count = len(verified)
        state["events"] = verified[:25]
        state["news_evidence_mode"] = "verified_feed_only"
        state["warnings"].append("News events use explicit source-verification attestations; only articles and verifications available at the snapshot cutoff are included. Evidence links have not been independently checked by the software.")
    else:
        state["news_evidence_mode"] = "legacy_headline_candidates"
    state["filing_events"] = db.query("""SELECT event_id,entity,event_type,title,url,observed_at,
        available_at,source FROM events WHERE entity=? AND available_at<=?
        ORDER BY available_at DESC LIMIT 25""", (entity, asof))
    state["coverage"] = {"features": len(state["factors"]), "recent_events": len(state["events"]),
                         "price_tickers": sum(bool(prices(t)) for t in (entity, "SOXX", "SPY", "QQQ")),
                         "macro_series": sum(bool(v) for v in macro_cache.values()),
                         "entity_quarterly_revenue": bool(reported(entity, "revenue")),
                         "raw_news_articles": db.query("SELECT COUNT(*) AS n FROM news_articles WHERE entity=?", (entity,))[0]["n"],
                         "distinct_event_candidates": db.query("SELECT COUNT(*) AS n FROM news_stories WHERE entity=?", (entity,))[0]["n"]}
    if verified_count is not None: state["coverage"]["verified_events_available"] = verified_count
    return state
