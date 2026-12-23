"""Historical headline classification: binary, local, no dates or prices as features."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, unicodedata, os, tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits
from .archive import archive_rows, clean_headline, write_csv
from .model import NewsClassifier
from .paths import DATABASE, DATASETS, NEWS_DATA
from .labels import LABELS

TRAIN = DATASETS / 'news_chatgpt_1000_audited_labelled.csv'
MODEL = NEWS_DATA / 'models' / 'historical_binary' / 'classifier.joblib'
OUTPUT = NEWS_DATA / 'event_log'
CACHE = NEWS_DATA / 'models' / 'historical_binary' / 'embedding_cache'
KINDS = ('hybrid','tfidf','embeddings')
FORMAT = 'historical-binary-v1'


def norm(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC',s).casefold()))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def json_write(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name); json.dump(obj,f,indent=2,ensure_ascii=False); f.write('\n')
    try: tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_rows(db, csv_path=None):
    if csv_path:
        rows=read_csv(csv_path)
        for r in rows:
            if not r.get('title'): r['title']=r.get('headline','')
    else: rows=archive_rows(db)
    ids=set()
    for r in rows:
        if not r.get('article_id') or not r.get('entity') or not r.get('title') or not clean_headline(r):
            raise ValueError('Archive requires article_id, entity and headline (or title).')
        if r['article_id'] in ids: raise ValueError('Duplicate archive article_id: '+r['article_id'])
        ids.add(r['article_id'])
    if not rows: raise ValueError('Empty archive.')
    return rows


def load_labels(path, rows):
    lookup={r['article_id']:r for r in rows}; out={}
    for r in read_csv(path):
        aid=r.get('article_id',''); label=r.get('label','')
        if aid not in lookup or aid in out: raise ValueError(f'Unknown or duplicate training ID: {aid}')
        if ' '.join(r.get('headline','').split()).casefold() != ' '.join(clean_headline(lookup[aid]).split()).casefold(): raise ValueError(f'Headline mismatch: {aid}')
        if label not in (*LABELS,'not_event'): raise ValueError(f'Unsupported label: {label}')
        out[aid]={'headline':clean_headline(lookup[aid]),'label':int(label=='event'),'original_label':label,'entity':lookup[aid]['entity'],'reason':r.get('reason',''),'label_source':r.get('label_source','independent_label')}
    if set(r['label'] for r in out.values())!={0,1}: raise ValueError('Need both event and non-event training labels.')
    return out


def encode(titles, kind, threads, batch_size, offline):
    if kind=='tfidf': return None
    # Pinned MiniLM encoder and exact-text cache, independent of all previous audit code.
    from .event_encoder import embeddings
    return embeddings(titles,threads,batch_size,CACHE,offline)


def features(kind, lexical, semantic):
    if kind=='tfidf': return lexical
    if kind=='embeddings': return semantic
    from scipy import sparse
    return sparse.hstack([lexical/np.sqrt(2),sparse.csr_matrix(semantic)],format='csr')


def fit(kind,titles,y,sem,seed):
    vec=None; lex=None
    if kind!='embeddings':
        vec=NewsClassifier().estimator.named_steps['features']; lex=vec.fit_transform(titles)
    x=features(kind,lex,sem)
    clf=LogisticRegression(C=10,max_iter=1200,random_state=seed,class_weight='balanced').fit(x,y)
    return vec,clf


def predict(kind,vec,clf,titles,sem):
    lex=vec.transform(titles) if vec is not None else None
    return clf.predict_proba(features(kind,lex,sem))[:,list(clf.classes_).index(1)]


def metric(y,s,threshold):
    pred=s>=threshold; p,r,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(precision=float(p),recall=float(r),f1=float(f),accuracy=float(accuracy_score(y,pred)),average_precision=float(average_precision_score(y,s)),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn))


def train(args):
    rows=source_rows(args.db,args.archive_csv); labels=load_labels(args.labels,rows)
    ids=sorted(labels); titles=[labels[i]['headline'] for i in ids]; y=np.array([labels[i]['label'] for i in ids]); groups=np.array([norm(t) for t in titles]); titles=np.array(titles)
    # No chronological restriction or price data. Group exact normalized duplicates for evaluation only.
    n=min(args.folds,min(len(set(groups[y==v])) for v in (0,1)))
    if n<2: raise ValueError('At least two distinct headline groups per class required for evaluation.')
    splits=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=args.seed).split(titles,y,groups))
    for tr,te in splits:
        if len(set(y[tr]))<2 or len(set(y[te]))<2: raise ValueError('Fold lacks one class; use fewer folds or more labels.')
        assert not (set(groups[tr]) & set(groups[te]))
    print(f'{len(ids)} labels across all dates: {int(y.sum())} event / {int(len(y)-y.sum())} not_event. {n}-fold random duplicate-grouped validation.',flush=True)
    sem=encode(titles.tolist(),args.architecture,args.threads,args.batch_size,args.offline)
    kinds=KINDS if args.compare else (args.architecture,)
    if args.compare and sem is None: sem=encode(titles.tolist(),'hybrid',args.threads,args.batch_size,args.offline)
    results={}; predictions={}
    with threadpool_limits(limits=args.threads):
        for kind in kinds:
            scores=np.zeros(len(y)); foldno=np.zeros(len(y),int)
            for i,(tr,te) in enumerate(splits,1):
                v,c=fit(kind,titles[tr],y[tr],None if sem is None else sem[tr],args.seed)
                scores[te]=predict(kind,v,c,titles[te],None if sem is None else sem[te]); foldno[te]=i
            results[kind]=metric(y,scores,args.threshold); predictions[kind]=scores
            m=results[kind]; print(f'{kind}: recall={m["recall"]:.1%} precision={m["precision"]:.1%} F1={m["f1"]:.3f} AP={m["average_precision"]:.3f} (out-of-fold, labelled sample)',flush=True)
        v,c=fit(args.architecture,titles,y,sem,args.seed)
    # Comparison never chooses an architecture from the evaluation results automatically.
    from .event_encoder import ENCODER, REVISION, versions
    meta=dict(format=FORMAT,architecture=args.architecture,threshold=args.threshold,seed=args.seed,folds=n,labels_sha256=digest(args.labels),training_count=len(ids),training_entities=sorted({r['entity'] for r in labels.values()}),encoder=ENCODER if args.architecture!='tfidf' else None,encoder_revision=REVISION if args.architecture!='tfidf' else None,versions=versions(),trained_at=datetime.now(timezone.utc).isoformat(),validation=results,validation_note='Random grouped CV on existing targeted, subjective labels; no chronological split; exact duplicate grouping only, paraphrases may leak; not archive-wide accuracy.')
    bundle=dict(metadata=meta,vectorizer=v,classifier=c,labels=labels)
    model=Path(args.model_output); model.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=model.parent,suffix='.joblib',delete=False) as f: tmp=Path(f.name)
    try: joblib.dump(bundle,tmp); tmp.replace(model)
    finally: tmp.unlink(missing_ok=True)
    json_write(model.parent/'training_summary.json',meta)
    write_csv(model.parent/'validation_predictions.csv',['article_id','headline','reference_label','fold',*kinds],[dict(article_id=aid,headline=titles[i],reference_label='event' if y[i] else 'not_event',fold=int(foldno[i]),**{k:float(predictions[k][i]) for k in kinds}) for i,aid in enumerate(ids)])
    print(f'Saved {args.architecture} binary model: {model}\nNo archive or legacy model changes. Next: Classify archive.',flush=True)
    return 0


def date_key(s):
    # Date metadata is used only to organise output, never as a feature.
    try:
        d=datetime.fromisoformat((s or '').replace('Z','+00:00'))
        return d.astimezone(timezone.utc).date().isoformat() if d.tzinfo else ''
    except (ValueError,TypeError): return ''


def timestamp_quality(row):
    try: return json.loads(row.get('metadata') or '{}').get('timestamp_quality') or 'unspecified'
    except (ValueError,AttributeError,TypeError): return 'unspecified'


def report_id(row):
    day=date_key(row.get('published_at')); key=[row['entity'],norm(row['headline']),day or row['article_id']]
    return 'evt_'+hashlib.sha256(json.dumps(key,ensure_ascii=False).encode()).hexdigest()[:24]


def build_outputs(rows,scores,bundle,threshold,model_hash):
    refs=bundle['labels']; all_rows=[]; events=defaultdict(list); trained=set(bundle['metadata']['training_entities'])
    for r,s in zip(rows,scores):
        aid=r['article_id']; h=clean_headline(r); ref=refs.get(aid)
        if ref is not None and (ref['entity']!=r['entity'] or ref['headline']!=h): raise ValueError(f'Model training identity changed: {aid}; retrain or use original archive.')
        predicted=int(s>=threshold); final=ref['label'] if ref else predicted
        row=dict(article_id=aid,entity=r['entity'],headline=h,publisher=r.get('publisher',''),url=r.get('url',''),published_at=r.get('published_at',''),published_date_utc=date_key(r.get('published_at')),timestamp_quality=timestamp_quality(r),collected_at=r.get('collected_at',''),available_at=r.get('available_at',''),model_label='event' if predicted else 'not_event',event_score=float(s),label='event' if final else 'not_event',label_source='independent_label' if ref else 'model',reference_label=ref['original_label'] if ref else '',reference_reason=ref['reason'] if ref else '',entity_seen_in_training=int(r['entity'] in trained),verification_status='unverified',model_sha256=model_hash,event_id='')
        if final:
            row['event_id']=report_id(row); events[row['event_id']].append(row)
        all_rows.append(row)
    log=[]
    for eid,group in events.items():
        rep=min(group,key=lambda r:(r['published_at'] or '9999',r['article_id']))
        log.append(dict(event_id=eid,entity=rep['entity'],headline=rep['headline'],published_at=rep['published_at'],published_date_utc=rep['published_date_utc'],timestamp_quality=rep['timestamp_quality'],publisher=rep['publisher'],url=rep['url'],representative_article_id=rep['article_id'],article_count=len(group),max_model_event_score=max(r['event_score'] for r in group),independent_label_count=sum(r['label_source']=='independent_label' for r in group),verification_status='unverified',grouping='exact_normalized_headline_same_utc_date',model_sha256=model_hash))
    return all_rows,sorted(log,key=lambda r:(r['entity'],r['published_at'] or '9999',r['event_id']))


def classify(args):
    rows=source_rows(args.db,args.archive_csv)
    bundle=joblib.load(args.model) # trusted local model only
    meta=bundle.get('metadata',{})
    if meta.get('format')!=FORMAT: raise ValueError('Select a historical binary model trained by news train, not a legacy model.')
    if args.entity: rows=[r for r in rows if r['entity'].upper()==args.entity.upper()]
    if not rows: raise ValueError('No matching articles.')
    titles=[clean_headline(r) for r in rows]; kind=meta['architecture']; threshold=meta['threshold'] if args.threshold is None else args.threshold
    sem=encode(titles,kind,args.threads,args.batch_size,args.offline)
    with threadpool_limits(limits=args.threads): scores=predict(kind,bundle['vectorizer'],bundle['classifier'],titles,sem)
    mh=digest(args.model); all_rows,log=build_outputs(rows,scores,bundle,threshold,mh)
    root=Path(args.output_dir); root.mkdir(parents=True,exist_ok=True)
    run=root/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); run.mkdir()
    write_csv(run/'article_classifications.csv',list(all_rows[0]),all_rows)
    fields=['event_id','entity','headline','published_at','published_date_utc','timestamp_quality','publisher','url','representative_article_id','article_count','max_model_event_score','independent_label_count','verification_status','grouping','model_sha256']
    write_csv(run/'historical_events.csv',fields,log)
    summary=dict(articles=len(all_rows),event_articles=sum(r['label']=='event' for r in all_rows),event_records=len(log),counts_by_entity=dict(Counter(r['entity'] for r in log)),training_count=meta['training_count'],architecture=kind,threshold=threshold,model_sha256=mh,model=str(Path(args.model).resolve()),source=str(Path(args.archive_csv or args.db).resolve()),unknown_training_entities=sorted({r['entity'] for r in all_rows if not r['entity_seen_in_training']}),note='Headline event claims, unverified; scores are not calibrated probabilities. Exact same-day title dedup only. Publication timestamps retained unchanged. Labelled examples included with independent labels.')
    json_write(run/'summary.json',summary); json_write(root/'latest.json',{'run':run.name})
    print(f'{len(all_rows):,} headlines classified; {summary["event_articles"]:,} event reports; {len(log):,} deduplicated event-log records.')
    if summary['unknown_training_entities']: print('WARNING: not validated for entities absent from training: '+', '.join(summary['unknown_training_entities']))
    print(f'Event log: {run / "historical_events.csv"}\nAll headline decisions: {run / "article_classifications.csv"}\nSQLite and source archive unchanged.')
    return 0


def inspect(args):
    root=Path(args.output_dir); run=root/json.loads((root/'latest.json').read_text())['run']; summary=json.loads((run/'summary.json').read_text()); print(json.dumps(summary,indent=2)); print(f'\nMost recent event reports (up to {args.limit}):')
    for r in sorted(read_csv(run/'historical_events.csv'),key=lambda r:r['published_at'],reverse=True)[:args.limit]: print(f'{r["published_at"]} | {r["entity"]} | {r["headline"]}')
    print(f'\nFiles: {run.resolve()}'); return 0


def probability(s):
    v=float(s)
    if not 0<=v<=1: raise argparse.ArgumentTypeError('Must be between 0 and 1.')
    return v


def positive(s):
    v=int(s)
    if v<1: raise argparse.ArgumentTypeError('Must be positive.')
    return v


def common(p):
    p.add_argument('--db',type=Path,default=DATABASE,help='Existing SQLite headline archive; read only.')
    p.add_argument('--archive-csv',type=Path,help='Optional alternative multi-company headline archive CSV.')
    p.add_argument('--threads',type=positive,default=4); p.add_argument('--batch-size',type=positive,default=32); p.add_argument('--offline',action='store_true',help='Only use locally cached MiniLM weights.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train',help='Train binary classifier on labels from any date; grouped random validation.'); common(t)
    t.add_argument('--labels',type=Path,default=TRAIN); t.add_argument('--model-output',type=Path,default=MODEL); t.add_argument('--architecture',choices=KINDS,default='hybrid'); t.add_argument('--compare',action='store_true',help='Compare all three on identical folds; still fit the explicitly chosen architecture.'); t.add_argument('--folds',type=positive,default=5); t.add_argument('--seed',type=int,default=42); t.add_argument('--threshold',type=probability,default=.5); t.set_defaults(fn=train)
    c=sub.add_parser('classify',help='Classify all headlines and export historical event log; includes training labels.'); common(c); c.add_argument('--model',type=Path,default=MODEL); c.add_argument('--all',action='store_true',help='Optional compatibility flag; full archive is the default.'); c.add_argument('--entity',help='Optional company filter, e.g. NVDA.'); c.add_argument('--threshold',type=probability,help='Override saved model threshold.'); c.add_argument('--output-dir',type=Path,default=OUTPUT); c.set_defaults(fn=classify)
    i=sub.add_parser('inspect',help='Show latest event-log summary and recent event headlines.'); i.add_argument('--output-dir',type=Path,default=OUTPUT); i.add_argument('--limit',type=positive,default=25); i.set_defaults(fn=inspect)
    a=p.parse_args(argv); return a.fn(a)
