"""Historical news discovery, conservative triage and duplicate-story aggregation.

Raw articles remain in news_articles. Only dated event predictions appear in news_stories
and the state. No headline alone is treated as a verified event or an event date.
"""
from __future__ import annotations
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from hashlib import sha256
import json
import logging
import re
from .news_classification import classify_rows, model_version, LABELS
from collections import Counter

LOG = logging.getLogger(__name__)
QUERY_VERSION = 'focused-v0.4.1'
STOP = set('a an the and or to for of in on at by with from after before amid over as is are was were its his her their says say said how why what this that new following days day report reports reported'.split())

# Different event directions must never be collapsed into one story.
DISTINGUISH = ('blackwell', 'hopper', 'rubin', 'h100', 'h200', 'b100', 'b200', 'gb200', 'china', 'russia', 'us', 'microsoft', 'meta', 'amazon', 'google', 'amd', 'tsmc')

def canonical_title(title: str) -> str:
    title = re.sub(r'\s+[-|]\s+[^-|]{2,70}$', '', (title or '').strip())
    title = re.sub(r'[^a-z0-9 ]+', ' ', title.lower())
    words = []
    for w in title.split():
        if w in STOP:
            continue
        if w.endswith('ing') and len(w) > 6:
            w = w[:-3]
        elif w.endswith('ed') and len(w) > 5:
            w = w[:-2]
        elif w.endswith('es') and len(w) > 6:
            w = w[:-2]
        elif w.endswith('s') and len(w) > 6:
            w = w[:-1]
        words.append(w)
    return ' '.join(words)


def title_similarity(a: str, b: str) -> float:
    aa, bb = set(canonical_title(a).split()), set(canonical_title(b).split())
    if not aa or not bb:
        return 0.0
    overlap = len(aa & bb)
    jaccard = overlap / len(aa | bb)
    containment = overlap / min(len(aa), len(bb))
    sequence = SequenceMatcher(None, ' '.join(sorted(aa)), ' '.join(sorted(bb))).ratio()
    return max(jaccard, 0.65 * containment + 0.35 * sequence if overlap >= 3 else 0.0)


def distinct_subjects(a: str, b: str) -> bool:
    ta, tb = set(canonical_title(a).split()), set(canonical_title(b).split())
    return any((word in ta) != (word in tb) for word in DISTINGUISH)


def article_date(value: str | None) -> str | None:
    if not value or not re.match(r'^\d{4}-\d\d-\d\d', value):
        return None
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return None


def _store_classification(db, row: dict, c, version: str) -> None:
    """Caller owns the transaction; only dated event predictions create stories."""
    day = article_date(row.get('published_at'))
    story_id = 'excluded:' + row['article_id']
    if c.status == 'event' and not day:
        from dataclasses import replace
        c = replace(c, reason=c.reason + '; missing publication date, excluded from stories')
    if c.status == 'event' and day and c.event_kind:
        earliest = (date.fromisoformat(day) - timedelta(days=14)).isoformat()
        latest = (date.fromisoformat(day) + timedelta(days=14)).isoformat()
        candidates = db.query('''SELECT story_id,title,publication_date FROM news_stories WHERE entity=? AND event_kind=?
            AND publication_date BETWEEN ? AND ?''', (row['entity'], c.event_kind, earliest, latest))
        matches = [(x['story_id'], title_similarity(row['title'], x['title'])) for x in candidates
                   if not distinct_subjects(row['title'], x['title'])
                   and title_similarity(row['title'], x['title']) >=
                   (0.78 if abs((date.fromisoformat(day)-date.fromisoformat(x['publication_date'])).days) <= 4 else 0.88)]
        best = max(matches, key=lambda x: x[1]) if matches else (None, 0)
        story_id = (best[0] if best[1] >= 0.78 else 'story:' + sha256(
            (row['entity'] + '|' + c.event_kind + '|' + day + '|' + canonical_title(row['title'])).encode()).hexdigest()[:24])
        db.conn.execute('''INSERT OR IGNORE INTO news_stories
            (story_id,entity,title,publication_date,first_collected_at,article_count,event_kind,topic,relevance)
            VALUES (?,?,?,?,?,0,?,?,?)''', (story_id, row['entity'], row['title'], day,
            row['collected_at'], c.event_kind, c.topic, c.score))
        db.conn.execute('''UPDATE news_stories SET article_count=article_count+1,
            publication_date=MIN(publication_date,?),first_collected_at=MIN(first_collected_at,?),
            relevance=MAX(relevance,?) WHERE story_id=?''',
            (day, row['collected_at'], c.score, story_id))
    db.conn.execute('UPDATE news_articles SET story_id=? WHERE article_id=?', (story_id, row['article_id']))
    db.conn.execute('''INSERT OR REPLACE INTO news_classifications
        (article_id,status,event_kind,topic,relevance,reason,classifier_version,raw_label,event_score,needs_review,label_source)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)''', (row['article_id'], c.status, c.event_kind, c.topic,
        c.score, c.reason, version,c.raw_label,c.event_score,int(c.needs_review),c.label_source))



def ingest_articles(db, articles: list[dict]) -> int:
    """Classify and persist new unique articles atomically using the same model."""
    rows = []
    seen = set()
    for art in articles:
        article_id = art.get('event_id')
        if not art.get('title') or not article_id or article_id in seen:
            continue
        if db.query('SELECT 1 FROM news_articles WHERE article_id=?', (article_id,)):
            continue
        seen.add(article_id)
        meta = art.get('metadata') or {}
        rows.append(dict(article_id=article_id, story_id='unclassified:' + article_id,
            entity=art['entity'], title=art['title'], url=art.get('url'),
            publisher=meta.get('publisher') or meta.get('domain') or '',
            published_at=art.get('observed_at'), collected_at=art['collected_at'],
            available_at=art['available_at'], source=art['source'], metadata=json.dumps(meta)))
    if not rows:
        return 0
    version = model_version(db.news_model)
    classifications = classify_rows(rows, db.news_model, version)
    with db.conn:
        for row, classification in zip(rows, classifications):
            db.conn.execute("""INSERT INTO news_articles
                (article_id,story_id,entity,title,url,publisher,published_at,collected_at,available_at,source,metadata)
                VALUES (:article_id,:story_id,:entity,:title,:url,:publisher,:published_at,:collected_at,:available_at,:source,:metadata)""", row)
            _store_classification(db, row, classification, version)
    return len(rows)


def reclassify_news(db) -> dict:
    """Predict unlabelled headlines, preserve independent labels, then atomically rebuild stories."""
    version = model_version(db.news_model)
    rows = db.query('SELECT * FROM news_articles ORDER BY published_at ASC, article_id ASC')
    LOG.info('Classifying archive of %d stored headlines (preserving independent labels)', len(rows))
    classifications = classify_rows(rows, db.news_model, version)
    counts = Counter(c.status for c in classifications)
    with db.conn:
        db.conn.execute('DELETE FROM news_classifications')
        db.conn.execute('DELETE FROM news_stories')
        db.conn.execute("UPDATE news_articles SET story_id='unclassified:'||article_id")
        for row, classification in zip(rows, classifications):
            _store_classification(db, row, classification, version)
        db.conn.execute('INSERT OR REPLACE INTO pipeline_meta(key,value) VALUES (?,?)',
                        ('news_classifier_version', version))
    stories = db.query('SELECT COUNT(*) AS n FROM news_stories')[0]['n']
    LOG.info('Processed %d articles: %d event labels in %d dated stories', len(rows), counts['event'], stories)
    return {'raw_articles': len(rows), 'classifications': {label: counts[label] for label in LABELS},
            'event_labelled_articles': counts['event'], 'eligible_event_articles': sum(c.status=='event' and bool(c.event_kind) and bool(article_date(r.get('published_at'))) for r,c in zip(rows,classifications)), 'training_labels_preserved': sum(c.label_source=='training_label' for c in classifications), 'model_predictions': sum(c.label_source=='model' for c in classifications), 'distinct_event_stories': stories}


def migrate_legacy_news(db) -> int:
    rows = db.query("SELECT * FROM events WHERE event_type='news_mention'")
    parsed = []
    for r in rows:
        meta = json.loads(r['metadata'] or '{}')
        parsed.append({'event_id': r['event_id'], 'entity': r['entity'], 'event_type': 'news_mention',
                       'title': r['title'], 'url': r['url'], 'observed_at': r['observed_at'],
                       'collected_at': r['collected_at'], 'available_at': r['available_at'],
                       'source': r['source'], 'metadata': meta})
    count = ingest_articles(db, parsed)
    with db.conn:
        db.conn.execute("DELETE FROM events WHERE event_type='news_mention'")
    return count


def ensure_news_index(db) -> None:
    version = model_version(db.news_model)
    rows = db.query('SELECT value FROM pipeline_meta WHERE key=?', ('news_classifier_version',))
    placeholders = ','.join('?' for _ in LABELS)
    missing = db.query(f"""SELECT 1 FROM news_articles a LEFT JOIN news_classifications c
        ON c.article_id=a.article_id WHERE c.article_id IS NULL OR c.classifier_version<>?
        OR c.status NOT IN ({placeholders}) LIMIT 1""", (version, *LABELS))
    if not rows or rows[0]['value'] != version or missing:
        reclassify_news(db)


def date_windows(start: str, end_exclusive: str, days: int):
    current, end = date.fromisoformat(start), date.fromisoformat(end_exclusive)
    if days < 1:
        raise ValueError('news window days must be positive')
    while current < end:
        nxt = min(end, current + timedelta(days=days))
        yield current.isoformat(), nxt.isoformat()
        current = nxt


def backfill_news(db, source, ticker: str, start: str, end_exclusive: str, window_days: int = 7,
                  max_windows: int | None = None, force: bool = False) -> dict:
    """Search focused topics in dated windows; checkpoint by topic + query version.

    This cannot recover a complete historical news archive from free Google RSS.
    """
    from .sources import NEWS_QUERIES
    stats = {'windows': 0, 'requests': 0, 'articles_added': 0, 'event_candidates': 0,
             'empty_windows': 0, 'capped_windows': 0, 'failed_windows': 0}
    end_exclusive = min(end_exclusive, (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat())
    for start_day, end_day in date_windows(start, end_exclusive, window_days):
        if max_windows is not None and stats['windows'] >= max_windows:
            break
        worked = False
        week_lines = []
        for topic in NEWS_QUERIES:
            def collect(a, b):
                nonlocal worked
                done = db.query('''SELECT 1 FROM news_search_windows WHERE ticker=? AND query_version=? AND topic=?
                    AND start_date=? AND end_date=? AND status IN ('ok','empty','split')''',
                    (ticker, QUERY_VERSION, topic, a, b))
                if done and not force:
                    return
                worked = True
                stats['requests'] += 1
                try:
                    records = source.historical_window(ticker, a, b, topic=topic)
                    count = len(records)
                    capped = count >= 95
                    a_date, b_date = date.fromisoformat(a), date.fromisoformat(b)
                    if capped and (b_date - a_date).days > 1:
                        mid = (a_date + timedelta(days=max(1, (b_date - a_date).days // 2))).isoformat()
                        collect(a, mid)
                        collect(mid, b)
                        status = 'split'
                    else:
                        added = ingest_articles(db, records)
                        stats['articles_added'] += added
                        status = 'capped' if capped else 'ok' if count else 'empty'
                        stats['empty_windows'] += int(status == 'empty')
                        stats['capped_windows'] += int(status == 'capped')
                        # Accumulate results for a single summary per outer date window.
                        # When a capped window is split, identify the smaller subwindow.
                        subwindow = '' if (a, b) == (start_day, end_day) else f' [{a} .. {b}]'
                        week_lines.append(f'{topic}{subwindow}: {count} found, {added} new ({status})')
                    with db.conn:
                        db.conn.execute('''INSERT OR REPLACE INTO news_search_windows
                            (ticker,query_version,topic,start_date,end_date,status,article_count,checked_at,error)
                            VALUES (?,?,?,?,?,?,?,?,NULL)''',
                            (ticker,QUERY_VERSION,topic,a,b,status,count,datetime.now(timezone.utc).isoformat()))
                except Exception as exc:
                    stats['failed_windows'] += 1
                    subwindow = '' if (a, b) == (start_day, end_day) else f' [{a} .. {b}]'
                    week_lines.append(f'{topic}{subwindow}: failed ({exc})')
                    with db.conn:
                        db.conn.execute('''INSERT OR REPLACE INTO news_search_windows
                            (ticker,query_version,topic,start_date,end_date,status,article_count,checked_at,error)
                            VALUES (?,?,?,?,?,?,?,?,?)''',
                            (ticker,QUERY_VERSION,topic,a,b,'error',0,datetime.now(timezone.utc).isoformat(),str(exc)[:500]))
            collect(start_day, end_day)
        if week_lines:
            LOG.info('NEWS %s .. %s:\n    %s', start_day, end_day, '\n    '.join(week_lines))
        stats['windows'] += int(worked)
    stats['event_candidates'] = db.query("SELECT COUNT(*) AS n FROM news_classifications WHERE status='event'")[0]['n']
    return stats
