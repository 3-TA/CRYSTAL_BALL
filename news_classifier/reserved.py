"""Guard frozen test-period and development groups from future training operations."""
from .paths import DATASETS
from .candidates import read_csv, norm

def reserved():
    manifest=DATASETS/'nvda_story_group_manifest.csv'
    dev=DATASETS/'nvda_historical_development.csv'
    test=DATASETS/'nvda_chronological_test_200.csv'
    if not any(p.exists() for p in (manifest,dev,test)):return set(),set()
    if not all(p.exists() for p in (manifest,dev,test)):raise ValueError('Incomplete frozen audit files. Restore manifest, development and test CSVs.')
    rows=read_csv(manifest); by={r['article_id']:r for r in rows}
    groups={r['story_group'] for r in rows if r['period']!='historical'}
    groups.update(by[r['article_id']]['story_group'] for p in (dev,test) for r in read_csv(p))
    locked=[r for r in rows if r['story_group'] in groups]
    return {r['article_id'] for r in locked},{norm(r['headline']) for r in locked}

def check(labels):
    ids,names=reserved()
    overlap=[aid for aid,r in labels.items() if aid in ids or norm(r['headline']) in names]
    if overlap:raise ValueError(f'Frozen benchmark leakage: {len(overlap)} training headlines belong to reserved historical-test/embargo/development groups. Use the audited historical training dataset for this experiment.')
