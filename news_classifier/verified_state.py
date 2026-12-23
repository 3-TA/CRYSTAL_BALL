"""Opt-in verified-feed adapter. User attestations are not independent fact checks."""
from datetime import datetime,date,timezone
from .candidates import read_csv,norm
from .archive import clean_headline


def timestamp(value):
    t=datetime.fromisoformat(value.replace('Z','+00:00'))
    if t.tzinfo is None: raise ValueError('Verification and availability timestamps must include a timezone.')
    return t.astimezone(timezone.utc)


def state_events(db,path,asof,entity):
    cutoff=timestamp(asof); by_story={}
    for row in read_csv(path):
        if row.get('verification_status','').lower()!='verified': raise ValueError('Verified feed contains an unverified row.')
        aid=row['article_id']; verified=timestamp(row['verified_at']); event_day=date.fromisoformat(row['event_date'])
        if not row.get('story_key','').strip() or not row.get('verification_notes','').strip() or not row.get('evidence_url','').startswith(('https://','http://')): raise ValueError(f'Verified feed missing provenance: {aid}')
        if event_day>verified.date(): raise ValueError(f'Event occurs after verification: {aid}')
        matches=db.query('SELECT * FROM news_articles WHERE article_id=?',(aid,))
        if not matches or norm(clean_headline(matches[0]))!=norm(row['headline']): raise ValueError(f'Verified feed article mismatch: {aid}')
        article=matches[0]
        if article['entity']!=entity or verified>cutoff or event_day>cutoff.date() or timestamp(article['available_at'])>cutoff: continue
        key=row['story_key'].strip()
        if key in by_story: raise ValueError(f'Duplicate verified story key: {key}')
        by_story[key]={'event_id':key,'entity':entity,'event_type':'verified_event','event_kind':row.get('event_kind') or 'other','title':row['headline'],'event_date':row['event_date'],'published_date':article.get('published_at'),'verified_at':row['verified_at'],'evidence_level':'user_attested_source_verification','url':row['evidence_url'],'article_id':aid,'verification_notes':row['verification_notes']}
    return sorted(by_story.values(),key=lambda r:(r['event_date'],r['event_id']),reverse=True)
