"""Train on independent labels; classify a random sample or the full archive."""
import argparse
from contextlib import closing
from collections import Counter
from pathlib import Path
import sqlite3
from .archive import archive_rows, read_labels, sample_rows, clean_headline, write_csv
from .paths import DATABASE, LABELLED, DEFAULT_MODEL, PREDICTIONS
from .labels import LABELS
from .model import NewsClassifier
from world_state.news_classification import classify_rows, model_version, get_model, training_classification

FIELDS=['article_id','headline','predicted_label','raw_label','score','event_score','event_kind','topic','needs_review','label_source','reason']


def export_row(row,c):
    return dict(article_id=row['article_id'],headline=clean_headline(row),predicted_label=c.status,
        raw_label=c.raw_label,score=c.score,event_score=c.event_score,event_kind=c.event_kind,topic=c.topic,
        needs_review=int(c.needs_review),label_source=c.label_source,reason=c.reason)


def train(args):
    rows=archive_rows(args.db); labels=read_labels(args.labels,rows)
    from .candidates import AUDIT, read_csv, norm
    if AUDIT.exists():
        audit=read_csv(AUDIT); ids={r['article_id'] for r in audit}; headlines={norm(r['headline']) for r in audit}
        overlap=[aid for aid,r in labels.items() if aid in ids or norm(r['headline']) in headlines]
        if overlap: raise ValueError(f'Reserved audit leakage: {len(overlap)} labels overlap the audit. Remove them before training.')
    from .reserved import check
    check(labels)
    chosen=sample_rows(sorted(labels),args.count,args.seed)
    training={aid:labels[aid] for aid in chosen}; counts=Counter(r['label'] for r in training.values())
    if set(counts)!=set(LABELS): raise ValueError(f'Training selection must cover all five labels. Got {dict(counts)}; choose a larger sample or another seed.')
    model=NewsClassifier().fit([r['headline'] for r in training.values()],[r['label'] for r in training.values()])
    model.training_labels=training
    # Exclude every independently labelled ID, even when a random subset was fitted.
    model.independent_labels=labels
    model.save(args.model_output)
    print(f'Trained on {len(training)} of {len(labels)} independent labels, seed={args.seed}. {dict(counts)}')
    print(f'Model saved: {args.model_output}. No archive predictions written; run news classify --all to apply.')
    print('No independent validation metrics: training labels are not ground truth.')
    lookup={r['article_id']:r for r in rows}
    review=[export_row(lookup[aid],training_classification(lookup[aid],r['label'])) for aid,r in labels.items()]
    write_csv(PREDICTIONS/'independent_label_review.csv',FIELDS,[r for r in review if r['needs_review'] or r['predicted_label']=='event'])
    return 0


def classify(args):
    rows=archive_rows(args.db); model=get_model(args.model)
    independent=getattr(model,'independent_labels',model.training_labels)
    eligible=[r for r in rows if r['article_id'] not in independent]
    if args.all:
        # Existing world-state CLI does atomic database replacement and refreshes snapshot.
        from world_state.cli import run
        if args.db.name!='world_state.sqlite': raise ValueError('--all requires a database named world_state.sqlite')
        run(['--news-reclassify','--data-dir',str(args.db.resolve().parent),'--news-model',str(args.model.resolve())])
        with closing(sqlite3.connect(args.db)) as conn:
            conn.row_factory=sqlite3.Row
            stored={r['article_id']:dict(r) for r in conn.execute('SELECT * FROM news_classifications')}
        results=[]; review=[]
        for row in rows:
            c=stored[row['article_id']]
            out=dict(article_id=row['article_id'],headline=clean_headline(row),predicted_label=c['status'],raw_label=c['raw_label'],score=c['relevance'],event_score=c['event_score'],event_kind=c['event_kind'],topic=c['topic'],needs_review=c['needs_review'],label_source=c['label_source'],reason=c['reason'])
            if out['label_source']=='model': results.append(out)
            if out['needs_review'] and (out['raw_label']=='event' or out['predicted_label']=='event' or 'possible missed event' in out['reason'] or out['label_source']=='training_label'): review.append(out)
        output=args.output or PREDICTIONS/'archive_predictions.csv'
        write_csv(PREDICTIONS/'event_review_queue.csv',FIELDS,review)
    else:
        selected=sample_rows(eligible,args.count,args.seed)
        results=[export_row(r,c) for r,c in zip(selected,classify_rows(selected,args.model,model_version(args.model)))]
        output=args.output or PREDICTIONS/'random_sample_predictions.csv'
    write_csv(output,FIELDS,results)
    print(f'Excluded {len(independent)} independently labelled IDs; predicted {len(results)} articles. {dict(Counter(r["predicted_label"] for r in results))}')
    print(f'Saved {output}; SQLite '+('updated' if args.all else 'unchanged'))
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train',help='Train TF-IDF using independent label CSV only')
    t.add_argument('--db',type=Path,default=DATABASE); t.add_argument('--labels','--train-csv',type=Path,default=LABELLED)
    t.add_argument('--count',type=int,help='Random subset of available independent labels, default all')
    t.add_argument('--seed',type=int,default=42); t.add_argument('--model-output',type=Path,default=DEFAULT_MODEL)
    t.set_defaults(fn=train)
    c=sub.add_parser('classify',help='Predict unseen articles; sample is CSV only, all updates SQLite')
    c.add_argument('--db',type=Path,default=DATABASE); c.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    group=c.add_mutually_exclusive_group(required=True); group.add_argument('--count',type=int); group.add_argument('--all',action='store_true')
    c.add_argument('--seed',type=int,default=42); c.add_argument('--output',type=Path); c.set_defaults(fn=classify)
    from .candidates import register
    register(sub)
    from .semantic import register as register_semantic
    register_semantic(sub)
    from .audit_experiment import register as register_audit
    register_audit(sub)
    from .semantic_experiment import register as register_compare
    register_compare(sub)
    args=p.parse_args(argv); return args.fn(args)
