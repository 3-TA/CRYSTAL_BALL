"""Slow, independent Ollama labelling; never read model predictions as labels."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import Counter
from news_classifier.archive import archive_rows, read_labels, sample_rows, clean_headline, write_csv
from news_classifier.paths import DATABASE, LABELLED, PREDICTIONS
from .client import classify_one

FIELDS = ['article_id','headline','label','reason','label_source','prompt_version']


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=DATABASE)
    p.add_argument('--output', type=Path, default=LABELLED)
    p.add_argument('--count', type=int, default=100, help='Number of NEW randomly selected articles to label')
    p.add_argument('--from-review', action='store_true', help='Sample NEW articles from the current event-review queue instead of the whole archive')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', default='qwen3.5:2b')
    p.add_argument('--url', default='http://127.0.0.1:11434')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--num-predict', type=int, default=128)
    p.add_argument('--context', type=int, default=2048)
    p.add_argument('--num-thread', type=int, default=4)
    p.add_argument('--reason', choices=['true','false'], default='true')
    p.add_argument('--dry-run', action='store_true', help='Show the sample without contacting Ollama or writing labels')
    args = p.parse_args(argv)
    if min(args.count,args.workers,args.timeout,args.num_predict,args.context,args.num_thread) <= 0 or args.retries < 0:
        p.error('Counts and inference settings must be positive; retries cannot be negative')
    rows = archive_rows(args.db)
    old = read_labels(args.output, rows) if args.output.exists() else {}
    pool = [r for r in rows if r['article_id'] not in old]
    if args.from_review:
        with (PREDICTIONS/'event_review_queue.csv').open(encoding='utf-8-sig',newline='') as f:
            review_ids={r['article_id'] for r in csv.DictReader(f)}
        pool=[r for r in pool if r['article_id'] in review_ids]
    selected = sample_rows(pool, args.count, args.seed)
    print(f'{len(old)} existing labels retained; selecting {len(selected)} new articles (seed={args.seed}).', flush=True)
    if args.dry_run:
        for row in selected: print(row['article_id'], clean_headline(row))
        return 0
    # Save each successful response atomically. A failed run retains partial progress.
    for r in old.values():
        r.setdefault('label_source','existing_ollama_label'); r.setdefault('prompt_version','legacy')
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(classify_one,i,clean_headline(row), model=args.model,url=args.url,
                    timeout=args.timeout,retries=args.retries,num_predict=args.num_predict,
                    context=args.context,num_thread=args.num_thread,include_reason=args.reason=='true'):row
                for i,row in enumerate(selected)}
        for future in as_completed(jobs):
            row = jobs[future]
            try:
                _, label, reason = future.result()
            except Exception as e:
                failed += 1; print(f'ERROR {e}',flush=True); continue
            old[row['article_id']] = dict(article_id=row['article_id'], headline=clean_headline(row),
                label=label,reason=reason or '',label_source='ollama:'+args.model,prompt_version='strict-v2')
            write_csv(args.output,FIELDS,old.values())
            print(f'{len(old)} total | {label:22} | {clean_headline(row)}',flush=True)
    print(f'Labels in {args.output}: {dict(Counter(r["label"] for r in old.values()))}; failures={failed}')
    return int(failed>0)
