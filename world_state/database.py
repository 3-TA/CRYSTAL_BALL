"""SQLite storage: local, robust and dependency-free at this research scale."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS fundamentals (
  ticker TEXT NOT NULL, metric TEXT NOT NULL, tag TEXT NOT NULL, unit TEXT NOT NULL,
  value REAL NOT NULL, period_start TEXT NOT NULL, period_end TEXT NOT NULL,
  duration_days INTEGER, filed_date TEXT NOT NULL, available_at TEXT NOT NULL,
  accession TEXT NOT NULL, form TEXT, fiscal_year INTEGER, fiscal_period TEXT, frame TEXT,
  source TEXT, timestamp_quality TEXT,
  PRIMARY KEY(ticker, metric, tag, unit, period_start, period_end, accession)
);
CREATE INDEX IF NOT EXISTS idx_fund_asof ON fundamentals(ticker, metric, available_at, period_end);
CREATE TABLE IF NOT EXISTS prices (
  ticker TEXT NOT NULL, date TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL NOT NULL,
  volume REAL, adjusted_close REAL, available_at TEXT NOT NULL, collected_at TEXT NOT NULL,
  source TEXT, historical_adjustment_warning INTEGER,
  PRIMARY KEY(ticker, date)
);
CREATE INDEX IF NOT EXISTS idx_prices_asof ON prices(ticker, available_at);
CREATE TABLE IF NOT EXISTS macro (
  series TEXT NOT NULL, date TEXT NOT NULL, value REAL NOT NULL, vintage TEXT NOT NULL,
  collected_at TEXT NOT NULL, available_at TEXT NOT NULL, pit_safe_history INTEGER NOT NULL,
  PRIMARY KEY(series, date, vintage)
);
CREATE INDEX IF NOT EXISTS idx_macro_asof ON macro(series, available_at, date);
CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY, entity TEXT, event_type TEXT, title TEXT, url TEXT,
  observed_at TEXT, available_at TEXT NOT NULL, collected_at TEXT NOT NULL,
  source TEXT, metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_asof ON events(entity, available_at);
CREATE TABLE IF NOT EXISTS news_articles (
  article_id TEXT PRIMARY KEY, story_id TEXT NOT NULL, entity TEXT NOT NULL, title TEXT NOT NULL,
  url TEXT, publisher TEXT, published_at TEXT, collected_at TEXT NOT NULL,
  available_at TEXT NOT NULL, source TEXT, metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_news_pub ON news_articles(entity,published_at);
CREATE INDEX IF NOT EXISTS idx_news_story ON news_articles(story_id);
CREATE TABLE IF NOT EXISTS news_stories (
  story_id TEXT PRIMARY KEY, entity TEXT NOT NULL, title TEXT NOT NULL,
  publication_date TEXT NOT NULL, first_collected_at TEXT NOT NULL, article_count INTEGER NOT NULL,
  event_kind TEXT, topic TEXT, relevance REAL
);
CREATE INDEX IF NOT EXISTS idx_stories_pub ON news_stories(entity,publication_date);
CREATE TABLE IF NOT EXISTS news_classifications (
  article_id TEXT PRIMARY KEY, status TEXT NOT NULL, event_kind TEXT, topic TEXT,
  relevance REAL NOT NULL, reason TEXT NOT NULL, classifier_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_class_status ON news_classifications(status,event_kind);
CREATE TABLE IF NOT EXISTS news_search_windows (
  ticker TEXT NOT NULL, query_version TEXT NOT NULL, topic TEXT NOT NULL,
  start_date TEXT NOT NULL, end_date TEXT NOT NULL, status TEXT NOT NULL,
  article_count INTEGER NOT NULL, checked_at TEXT NOT NULL, error TEXT,
  PRIMARY KEY(ticker,query_version,topic,start_date,end_date)
);
CREATE TABLE IF NOT EXISTS pipeline_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS news_windows (
  ticker TEXT NOT NULL, start_date TEXT NOT NULL, end_date TEXT NOT NULL,
  status TEXT NOT NULL, article_count INTEGER NOT NULL, checked_at TEXT NOT NULL, error TEXT,
  PRIMARY KEY(ticker,start_date,end_date)
);
CREATE TABLE IF NOT EXISTS documents (
  document_id TEXT PRIMARY KEY, entity TEXT, title TEXT, url TEXT, body TEXT,
  body_truncated INTEGER, available_at TEXT, collected_at TEXT, source TEXT, filing_event_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_docs_asof ON documents(entity, available_at);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, item TEXT, outcome TEXT,
  count INTEGER, detail TEXT, recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state_snapshots (
  asof TEXT NOT NULL, entity TEXT NOT NULL, content_json TEXT NOT NULL,
  created_at TEXT NOT NULL, PRIMARY KEY(asof, entity)
);
"""

class Database:
    def __init__(self, path: Path, news_model=None, ensure_index=True):
        from .news_classification import DEFAULT_MODEL
        self.news_model = Path(news_model or DEFAULT_MODEL).resolve()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # Upgrade existing v0.3 story tables without altering raw articles or filings.
        existing = {r[1] for r in self.conn.execute('PRAGMA table_info(news_stories)')}
        for col, kind in (('event_kind', 'TEXT'), ('topic', 'TEXT'), ('relevance', 'REAL')):
            if col not in existing:
                self.conn.execute(f'ALTER TABLE news_stories ADD COLUMN {col} {kind}')
        existing_classes = {r[1] for r in self.conn.execute('PRAGMA table_info(news_classifications)')}
        for col, kind in (('raw_label','TEXT'), ('event_score','REAL'), ('needs_review','INTEGER DEFAULT 0'), ('label_source','TEXT')):
            if col not in existing_classes:
                self.conn.execute(f'ALTER TABLE news_classifications ADD COLUMN {col} {kind}')
        self.conn.commit()
        from .news_ingestion import migrate_legacy_news, ensure_news_index
        migrate_legacy_news(self)
        if ensure_index:
            ensure_news_index(self)
        # Legacy field was a misleading article-level flag; no longer used.
        if "verified" in [r[1] for r in self.conn.execute("PRAGMA table_info(events)")]:
            self.conn.execute("ALTER TABLE events DROP COLUMN verified")
            self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def write_fundamentals(self, records: list[dict]) -> int:
        columns = ("ticker", "metric", "tag", "unit", "value", "period_start", "period_end",
                   "duration_days", "filed_date", "available_at", "accession", "form",
                   "fiscal_year", "fiscal_period", "frame", "source", "timestamp_quality")
        self._insert("fundamentals", columns, records)
        return len(records)

    def write_prices(self, records: list[dict]) -> int:
        columns = ("ticker", "date", "open", "high", "low", "close", "volume", "adjusted_close",
                   "available_at", "collected_at", "source", "historical_adjustment_warning")
        # Preserve the original observation time, rather than rewriting its history.
        with self.conn:
            self.conn.executemany("""INSERT OR IGNORE INTO prices (ticker,date,open,high,low,close,volume,
                adjusted_close,available_at,collected_at,source,historical_adjustment_warning)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", [tuple(r.get(c) for c in columns) for r in records])
            # Same-day correction accepted only when the source value changes; keep first-seen date.
            for r in records:
                self.conn.execute("""UPDATE prices SET open=?,high=?,low=?,close=?,volume=?,adjusted_close=?,
                    source=?,historical_adjustment_warning=? WHERE ticker=? AND date=? AND
                    (close <> ? OR COALESCE(volume, -1) <> COALESCE(?, -1))""",
                    (r["open"], r["high"], r["low"], r["close"], r["volume"], r["adjusted_close"],
                     r["source"], r["historical_adjustment_warning"], r["ticker"], r["date"],
                     r["close"], r["volume"]))
        return len(records)

    def write_macro(self, records: list[dict]) -> int:
        if not records:
            return 0
        # A current FRED CSV often repeats thousands of unchanged observations.
        # Store new data/revisions only; preserve the first time each value was seen.
        current = [r for r in records if r["vintage"].startswith("retrieved:")]
        archive = [r for r in records if not r["vintage"].startswith("retrieved:")]
        if current:
            series = current[0]["series"]
            previous = self.query("""SELECT date,value FROM
                (SELECT date,value,ROW_NUMBER() OVER (PARTITION BY date ORDER BY available_at DESC) rn
                 FROM macro WHERE series=? AND vintage LIKE 'retrieved:%') WHERE rn=1""", (series,))
            last_values = {x["date"]: x["value"] for x in previous}
            current = [r for r in current if r["date"] not in last_values or
                       abs(r["value"] - last_values[r["date"]]) > 1e-10]
        changed = current + archive
        self._insert("macro", ("series", "date", "value", "vintage", "collected_at", "available_at", "pit_safe_history"), changed,
                     mode="IGNORE")
        return len(changed)

    def write_documents(self, records: list[dict]) -> int:
        columns = ("document_id", "entity", "title", "url", "body", "body_truncated",
                   "available_at", "collected_at", "source", "filing_event_id")
        self._insert("documents", columns, records, mode="IGNORE")
        return len(records)

    def write_events(self, records: list[dict]) -> int:
        columns = ("event_id", "entity", "event_type", "title", "url", "observed_at",
                   "available_at", "collected_at", "source", "metadata")
        clean = [{**r, "metadata": json.dumps(r.get("metadata", {}), sort_keys=True)} for r in records]
        self._insert("events", columns, clean, mode="IGNORE")
        return len(records)

    def _insert(self, table: str, columns, records: list[dict], mode="REPLACE"):
        if not records:
            return
        sql = f"INSERT OR {mode} INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})"
        with self.conn:
            self.conn.executemany(sql, [tuple(r.get(c) for c in columns) for r in records])

    def run_log(self, source: str, item: str, outcome: str, count: int = 0, detail: str = ""):
        with self.conn:
            self.conn.execute("INSERT INTO runs (source,item,outcome,count,detail,recorded_at) VALUES (?,?,?,?,?,?)",
                              (source, item, outcome, count, detail[:1000], datetime.now(timezone.utc).isoformat()))

    def save_state(self, asof: str, entity: str, state: dict):
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO state_snapshots VALUES (?,?,?,?)",
                              (asof, entity, json.dumps(state, indent=2, sort_keys=True),
                               datetime.now(timezone.utc).isoformat()))

    def query(self, sql: str, params=()) -> list[dict]:
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]
