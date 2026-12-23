"""Download free research inputs and build a transparent NVIDIA world-state snapshot.

Usage: python main.py --start 2022-01-01 --with-news
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import json
import logging
from pathlib import Path
from world_state.config import Settings, COMPANY_TICKERS, PRICE_TICKERS, FRED_SERIES
from world_state.database import Database
from world_state.http_client import HttpClient
from world_state.sources import SecSource, FredSource, PriceSource, NewsSource
from world_state.state_builder import build_state
from world_state.news_ingestion import ingest_articles, backfill_news, reclassify_news
from news_classifier.paths import DEFAULT_MODEL
from .database_tools import print_data_count, inspect_news_categories, clear_events

LOG = logging.getLogger("nvda_pipeline")

def run(argv=None):
    p = argparse.ArgumentParser(description="NVDA world-state collection. Use python main.py news --help for classifier workflows.")
    p.add_argument("--start", default="2022-01-01", help="First data period (YYYY-MM-DD)")
    p.add_argument("--data-dir", default=Settings().data_dir, help="Local SQLite database, raw-response cache and state snapshots")
    p.add_argument("--asof", default=None, help="ISO UTC time for output snapshot (default now)")
    p.add_argument("--company-tickers", default=",".join(COMPANY_TICKERS))
    p.add_argument("--price-tickers", default=",".join(PRICE_TICKERS))
    p.add_argument("--with-news", action="store_true", help="Discover NVIDIA event news using focused RSS searches")
    p.add_argument("--with-documents", action="store_true", help="Download recent SEC primary filings as readable text")
    p.add_argument("--with-exhibits", action="store_true", help="Also try downloading recent SEC 99.x exhibits")
    p.add_argument("--max-documents", type=int, default=8, help="Maximum filings to download (default 8)")
    p.add_argument("--news-days", type=int, default=3)
    p.add_argument("--news-backfill", action="store_true", help="Backfill news from --start using dated RSS windows")
    p.add_argument("--news-window-days", type=int, default=7, help="Days per historical RSS query window")
    p.add_argument("--news-max-windows", type=int, default=None, help="Optional limit for incremental backfills")
    p.add_argument("--news-force", action="store_true", help="Requery completed historical windows")
    p.add_argument("--skip-sec", action="store_true")
    p.add_argument("--skip-macro", action="store_true")
    p.add_argument("--skip-prices", action="store_true")
    p.add_argument("--fred-vintage-date", default=None, help="Optional historical ALFRED date; requires free FRED_API_KEY")
    p.add_argument("--state-only", action="store_true", help="Use locally stored data without downloading")
    p.add_argument("--clear-events", nargs="?", const="all", choices=("all", "news", "filings"),
                   help="Clear all events (default), only news, or only SEC filing events")
    p.add_argument("--data-count", nargs="?", const="count", default=None, choices=("count", "inspect"),
                   help="Print database counts; add 'inspect' to browse titles by news triage category")
    p.add_argument("--news-reclassify", action="store_true", help="Predict all stored news with the five-class model and rebuild stories")
    p.add_argument("--news-model", type=Path, default=DEFAULT_MODEL, help="Trusted five-class joblib model for news ingestion/reclassification")
    p.add_argument("--verified-news", type=Path, help="Optional verified event feed CSV; replace legacy headline-only events in this snapshot")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    # logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
    #                     format="%(asctime)s %(levelname)s %(message)s")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings(data_dir=Path(args.data_dir))
    if args.clear_events is not None:
        print("Cleared:", json.dumps(clear_events(settings.data_dir / "world_state.sqlite", args.clear_events), indent=2))
        latest = settings.data_dir / "nvda_state_latest.json"
        if latest.exists():
            latest.unlink()
            print(f"Removed stale snapshot: {latest}")
        print("Run python main.py --state-only to rebuild the snapshot.")
        print("Raw HTTP cache is retained; clear the selected data directory's cache folder manually if needed.")
        return
    if args.data_count is not None:
        db_path = settings.data_dir / 'world_state.sqlite'
        if print_data_count(db_path) and args.data_count == 'inspect':
            inspect_news_categories(db_path)
        return
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    # An explicit --asof is fixed. Without it, the collection cutoff can be earlier
    # than the eventual snapshot: new FRED rows become available during this run.
    requested_asof = (datetime.fromisoformat(args.asof.replace("Z", "+00:00"))
                      .astimezone(timezone.utc).isoformat(timespec="seconds")) if args.asof else None
    collection_cutoff = requested_asof or datetime.now(timezone.utc).isoformat(timespec="seconds")
    companies = list(dict.fromkeys(x.strip().upper() for x in args.company_tickers.split(",") if x.strip()))
    symbols = list(dict.fromkeys(x.strip().upper() for x in args.price_tickers.split(",") if x.strip()))
    http = HttpClient(settings.data_dir / "cache", settings.sec_user_agent, settings.request_timeout)
    failures = []

    with Database(settings.data_dir / "world_state.sqlite", news_model=args.news_model,
                  ensure_index=not args.news_reclassify) as db:
        if args.news_reclassify:
            result = reclassify_news(db)
            print('News reclassification:', json.dumps(result))
            args.state_only = True
        def report(source: str, item: str, fn):
            try:
                count = fn()
                db.run_log(source, item, "success", count)
                LOG.info("%s %s: %s rows", source, item, count)
            except Exception as exc:
                failures.append((source, item, str(exc)))
                db.run_log(source, item, "error", detail=str(exc))
                LOG.error("%s %s failed: %s", source, item, exc)

        if not args.state_only:
            if not args.skip_sec:
                if not settings.sec_user_agent or "@" not in settings.sec_user_agent:
                    msg = "SEC_USER_AGENT missing. Set e.g. 'Your Name your-real-email@domain.com' to collect SEC data."
                    failures.append(("SEC", "all", msg))
                    LOG.warning(msg)
                else:
                    sec = SecSource(http, settings.sec_user_agent, settings.cache_sec_hours)
                    try:
                        cik_map = sec.cik_map()
                    except Exception as exc:
                        LOG.error("SEC company mapping failed: %s", exc)
                        failures.append(("SEC", "CIK mapping", str(exc)))
                        cik_map = {}
                    for ticker in companies:
                        if ticker not in cik_map:
                            LOG.warning("SEC ticker not found: %s", ticker)
                            continue
                        def one_sec(ticker=ticker):
                            facts, events = sec.company(ticker, cik_map[ticker], args.start)
                            db.write_fundamentals(facts)
                            db.write_events(events)
                            return len(facts) + len(events)
                        report("SEC", ticker, one_sec)

            if args.with_documents and not args.skip_sec and settings.sec_user_agent and "@" in settings.sec_user_agent:
                sec = SecSource(http, settings.sec_user_agent, settings.cache_sec_hours)
                filings = db.query("""SELECT * FROM events WHERE entity='NVDA' AND source='sec_submissions'
                    AND available_at<=? ORDER BY available_at DESC LIMIT 100""", (collection_cutoff,))
                selected = []
                for event in filings:
                    meta = json.loads(event["metadata"])
                    if meta.get("form") not in ("8-K", "8-K/A", "10-K", "10-Q"):
                        continue
                    selected.append(event)
                    if len(selected) >= max(1, args.max_documents):
                        break
                for event in selected:
                    def one_doc(event=event):
                        return db.write_documents(sec.documents([event], args.with_exhibits))
                    report("SEC_DOCUMENT", event["event_id"], one_doc)

            if not args.skip_macro:
                fred = FredSource(http, settings.fred_key, settings.cache_macro_hours)
                for series in FRED_SERIES:
                    def one_macro(series=series):
                        return db.write_macro(fred.series(series, args.start, args.fred_vintage_date))
                    report("FRED", series, one_macro)

            if not args.skip_prices:
                prices = PriceSource(http, settings.cache_prices_hours)
                for ticker in symbols:
                    def one_price(ticker=ticker):
                        return db.write_prices(prices.ticker(ticker, args.start, collection_cutoff[:10]))
                    report("PRICES", ticker, one_price)

            if args.with_news:
                news = NewsSource(http, settings.cache_news_hours)
                if args.news_backfill:
                    def historic():
                        result = backfill_news(db, news, "NVDA", args.start,
                            (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat(),
                            args.news_window_days, args.news_max_windows, args.news_force)
                        LOG.info("NEWS BACKFILL: %s", result)
                        return result["articles_added"]
                    report("NEWS_HISTORY", "NVDA", historic)
                else:
                    report("NEWS", "NVDA", lambda: ingest_articles(db, news.recent("NVDA", args.news_days)))

        # Snapshot only after ingestion, otherwise freshly collected FRED observations
        # are excluded because their available_at is later than the start timestamp.
        snapshot_asof = requested_asof or datetime.now(timezone.utc).isoformat(timespec="seconds")
        state = build_state(db, snapshot_asof, "NVDA", verified_news=args.verified_news)
        db.save_state(snapshot_asof, "NVDA", state)
        output = settings.data_dir / "nvda_state_latest.json"
        output.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print("\n=== NVIDIA WORLD STATE ===")
        print(json.dumps(state["coverage"], indent=2))
        print(f"SQLite: {settings.data_dir / 'world_state.sqlite'}")
        print(f"State:  {output}")
        print(f"Failed sources: {len(failures)}")
        for source, item, error in failures[:25]:
            print(f"  - {source}/{item}: {error}")
        if failures:
            print("Partial data only. Inspect the run log before using any research output.")

