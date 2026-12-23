"""Read-only counts, interactive inspection and explicitly requested data clearing."""
from pathlib import Path
import sqlite3
try:
    import msvcrt
except ImportError:
    msvcrt = None
from news_classifier.labels import LABELS

def print_data_count(path: Path):
    """Read-only table counts: no ingestion, index rebuilding or state writes."""
    if not path.exists():
        print(f"Database not found: {path}")
        return False
    tables = ("fundamentals", "macro", "prices", "events", "documents",
              "news_articles", "news_stories", "news_classifications", "news_search_windows")
    with sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True) as conn:
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts = [(t, conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] if t in existing else 0)
                  for t in tables]
        print("Data counts:", counts[:5])  # Original five-table command, exactly as requested.
        print("News pipeline:", counts[5:])
        if 'news_classifications' in existing:
            counts_by_label = dict(conn.execute("SELECT status, COUNT(*) FROM news_classifications GROUP BY status"))
            print("News triage:", [(label, counts_by_label.pop(label, 0)) for label in LABELS])
            cols={r[1] for r in conn.execute('PRAGMA table_info(news_classifications)')}
            if {'label_source','needs_review'}.issubset(cols):
                print('Label sources:', list(conn.execute('SELECT label_source,COUNT(*) FROM news_classifications GROUP BY label_source')))
                print('Event labels withheld from stories:', conn.execute("SELECT COUNT(*) FROM news_classifications c JOIN news_articles a ON a.article_id=c.article_id LEFT JOIN news_stories s ON s.story_id=a.story_id WHERE c.status='event' AND s.story_id IS NULL").fetchone()[0])
            if counts_by_label:
                print("Legacy classifications (run --news-reclassify):", list(counts_by_label.items()))
    return True


def inspect_news_categories(path: Path):
    """Interactively print article titles for one triage category at a time."""
    with sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True) as conn:
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'news_articles', 'news_classifications'}.issubset(existing):
            return
        categories = {row[0].lower() for row in conn.execute(
            "SELECT DISTINCT status FROM news_classifications")}
        while True:
            chars = []
            print("\nCategories: " + ", ".join(LABELS))
            print("Type a category (Esc to exit): ", end="", flush=True)
            if msvcrt is None:
                try:
                    entry = input()
                except (EOFError, KeyboardInterrupt):
                    return
                if entry.strip().lower() in {"exit", "quit", "\x1b"}:
                    return
                chars = list(entry)
            while msvcrt is not None:
                key = msvcrt.getwch()

                if key == '\x1b':
                    return
                elif key == '\r':
                    print()
                    break
                elif key == '\x08':  # Backspace
                    if chars:
                        chars.pop()
                        print('\b \b', end='', flush=True)

                elif key in ('\x00', '\xe0'):  # Special keys
                    msvcrt.getwch()

                elif key == '\x03':  # Ctrl+C
                    return

                elif key.isprintable():
                    chars.append(key)
                    print(key, end='', flush=True)

            entry = ''.join(chars)
            category = entry.strip().lower().replace(' ', '_').replace('-', '_')
            if category not in LABELS and category not in categories:
                print('Invalid category')
                continue
            for (title,) in conn.execute('''SELECT a.title FROM news_articles AS a
                JOIN news_classifications AS c ON c.article_id = a.article_id
                WHERE LOWER(c.status) = ?
                ORDER BY a.published_at DESC, a.title COLLATE NOCASE''', (category,)):
                print(title)


def clear_events(db_path: Path, scope: str) -> dict:
    """Remove event records while preserving prices, macro data and fundamentals."""
    if not db_path.exists():
        return {"message": f"Database not found: {db_path}"}
    tables = ("news_articles", "news_stories", "news_classifications", "news_search_windows", "news_windows")
    counts = {}
    with sqlite3.connect(db_path) as conn:
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with conn:
            if scope in ("all", "news"):
                for table in tables:
                    if table in existing:
                        counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                        conn.execute(f"DELETE FROM {table}")
                if "pipeline_meta" in existing:
                    conn.execute("DELETE FROM pipeline_meta WHERE key LIKE 'news_%'")
            if "events" in existing:
                where = ("1=1" if scope == "all" else "source='sec_submissions'" if scope == "filings"
                         else "(event_type='news_mention' OR source IN ('gdelt','google_news_rss'))")
                counts["events"] = conn.execute(f"SELECT COUNT(*) FROM events WHERE {where}").fetchone()[0]
                conn.execute(f"DELETE FROM events WHERE {where}")
            if "state_snapshots" in existing:
                counts["state_snapshots"] = conn.execute("SELECT COUNT(*) FROM state_snapshots").fetchone()[0]
                conn.execute("DELETE FROM state_snapshots")
    return counts


