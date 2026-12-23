"""Controlled CPU semantic-model comparison. Never deploys or writes to SQLite.
All selection is on development data; the already-inspected later test is diagnostic.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, accuracy_score
from threadpoolctl import threadpool_limits

from .archive import archive_rows, clean_headline, write_csv
from .audit_experiment import verify_inputs, metrics, calibrate, selected, LOCK
from .model import NewsClassifier
from .paths import DATABASE, NEWS_DATA
from .event_policy import DIRECT, INDIRECT, INFRA, RULES
from world_state.news_classification import decide

ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '8b3219a92973c328a8e22fadcfa821b5dc75636a'
ROOT = NEWS_DATA / 'evaluation' / 'semantic_v1'
ARCHITECTURES = ('tfidf', 'embeddings', 'hybrid')
TARGET = .95


def versions():
    result = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'torch', 'sentence-transformers', 'transformers', 'tokenizers'):
        try: result[name] = metadata.version(name)
        except metadata.PackageNotFoundError: result[name] = None
    return result


def embeddings(titles, threads, batch_size, cache_dir, offline=False):
    """Cache exact ordered text and pinned encoder/version; never cache labels."""
    meta = {'model': ENCODER, 'revision': REVISION, 'versions': versions(), 'normalized': True, 'dtype': 'float32'}
    key = hashlib.sha256(json.dumps([meta, list(titles)], ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (key + '.npy')
    def valid(a):
        return a.shape == (len(titles), 384) and a.dtype == np.float32 and np.isfinite(a).all() and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-3)
    if path.exists():
        try:
            arr = np.load(path, allow_pickle=False)
            if valid(arr):
                print(f'Loaded {len(titles)} cached embeddings.', flush=True)
                return arr
        except (OSError, ValueError): pass
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError('Semantic dependencies missing. From NVDA run: python -m pip install -r requirements_semantic.txt (see README_semantic_experiment.txt).') from e
    torch.set_num_threads(threads)
    print(f'Encoding {len(titles)} headlines on CPU with {ENCODER} (first run downloads weights).', flush=True)
    encoder = SentenceTransformer(ENCODER, revision=REVISION, device='cpu', trust_remote_code=False, local_files_only=offline, model_kwargs={'use_safetensors': True})
    arr = np.asarray(encoder.encode(list(titles), batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True), dtype=np.float32)
    if not valid(arr): raise ValueError('Invalid embedding matrix.')
    # Exclusive temporary name to avoid simultaneous-run collisions.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.npy', delete=False) as f:
        tmp = Path(f.name)
        np.save(f, arr, allow_pickle=False)
    try: tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)
    return arr


def feature_matrix(kind, lexical, semantic):
    if kind == 'tfidf': return lexical
    if kind == 'embeddings': return semantic
    # Two lexical blocks have unit norm each; give the semantic block equal
    # total norm to the lexical blocks combined. Fixed before evaluation.
    return sparse.hstack([lexical / np.sqrt(2), sparse.csr_matrix(semantic)], format='csr')


def fit_models(x, labels):
    base = NewsClassifier().estimator.named_steps['classifier']
    multi = clone(base).fit(x, labels)
    binary = clone(base).set_params(class_weight='balanced').fit(x, np.asarray(labels) == 'event')
    return multi, binary


def score(refs, source, multi, binary, x):
    probs = multi.predict_proba(x)
    bp = binary.predict_proba(x)[:, list(binary.classes_).index(True)]
    classes = list(multi.classes_)
    result = []
    for r, p, b in zip(refs, probs, bp):
        article = source[r['article_id']]
        title = clean_headline(article)
        old = decide(title, classes, p, article.get('publisher') or '')
        e = float(p[classes.index('event')]); b = float(b)
        signals = []
        if old.status == 'event': signals.append('legacy_event')
        if old.raw_label == 'event': signals.append('raw_event')
        if 'possible missed event' in old.reason: signals.append('legacy_review')
        if DIRECT.search(title) or (INDIRECT.search(title) and INFRA.search(title)):
            signals.extend('rule:'+kind for kind, _, pattern in RULES if pattern.search(title))
        result.append({**r, 'raw_label':old.raw_label, 'legacy_label':old.status, 'event_score':e, 'binary_score':b, 'signals':';'.join(signals)})
    return result


def binary_calibrate(rows):
    options = []
    for t in np.linspace(0, 1, 101):
        m = metrics(rows, lambda r: r['binary_score'] >= t)
        options.append({'threshold':float(t), **m})
    eligible = [r for r in options if r['recall'] is not None and r['recall'] >= TARGET]
    return min(eligible, key=lambda r:(r['selected_rate'], -r['recall'], -(r['precision'] or 0), -r['threshold'])), options


def predictions(rows, locked):
    e, b = locked['union']['event_threshold'], locked['union']['binary_threshold']
    t = locked['binary']['threshold']
    for r in rows:
        r['default_candidate'] = int(selected(r, .15, .35))
        r['union_candidate'] = int(selected(r, e, b))
        r['binary_candidate'] = int(r['binary_score'] >= t)
    return rows


def report(rows):
    result = {'raw':metrics(rows, lambda r:r['raw_label']=='event')}
    for name in ('default','union','binary'):
        result[name] = metrics(rows, lambda r:r[name+'_candidate'])
    y = [r['reference_label'] for r in rows]; p = [r['raw_label'] for r in rows]; w = [float(r['sampling_weight']) for r in rows]
    result['five_class_accuracy'] = accuracy_score(y, p, sample_weight=w)
    result['five_class_macro_f1'] = f1_score(y,p,average='macro',sample_weight=w,zero_division=0)
    result['binary_average_precision'] = average_precision_score([a=='event' for a in y], [r['binary_score'] for r in rows], sample_weight=w)
    return result


def print_metrics(name, m):
    def pct(v): return 'n/a' if v is None else f'{v:.1%}'
    print(f'  {name:9s} recall={pct(m["recall"])} precision={pct(m["precision"])} selected={pct(m["selected_rate"])} event hits={m["event_hits"]}/{m["event_rows"]}', flush=True)


def experiment(args, encode=embeddings):
    if not 1 <= args.threads <= 16 or not 1 <= args.batch_size <= 128:
        raise ValueError('CPU threads must be 1–16; batch size 1–128.')
    start = time.monotonic()
    archive = archive_rows(args.db)
    train, dev, test, _, source = verify_inputs(archive)
    training = list(train.values()); labels = [r['label'] for r in training]
    all_refs = training + dev + test
    titles = [clean_headline(source[r['article_id']]) for r in all_refs]
    n, d = len(training), len(dev)
    print(f'Frozen comparison: {n} training / {d} development / {len(test)} previously inspected later test headlines.', flush=True)
    print('No active model or database writes. Test results are diagnostic, not fresh confirmation.', flush=True)
    root = ROOT
    root.mkdir(parents=True, exist_ok=True)
    out = root / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(exist_ok=False)
    with threadpool_limits(limits=args.threads):
        lexical = clone(NewsClassifier().estimator.named_steps['features'])
        lex_train = lexical.fit_transform(titles[:n])
        # Fit vocabulary/IDF on training only, never on development/test.
        lex_dev = lexical.transform(titles[n:n+d]); lex_test = lexical.transform(titles[n+d:])
        lex = sparse.vstack([lex_train,lex_dev,lex_test],format='csr')
        kinds = ('tfidf',) if args.baseline_only else ARCHITECTURES
        sem = None if args.baseline_only else encode(titles,args.threads,args.batch_size,root/'embedding_cache',args.offline)
        result = {'status':'development_comparison_not_production_validation','encoder': None if args.baseline_only else {'model':ENCODER,'revision':REVISION},'versions':versions(),'training_rows':n,'development_rows':d,'later_test_rows':len(test),'split_lock_sha256':hashlib.sha256(LOCK.read_bytes()).hexdigest(),'class_counts':dict(Counter(labels)), 'development_target_recall':TARGET, 'models':{},'notes':['Same audited historical training IDs for every architecture.','Test has already been inspected; not a new independent final test.','Approximate story grouping and ambiguous headline labels remain limitations.','Scores are uncalibrated; thresholds are decision rules, not event probabilities.','No automatic deployment.']}
        fitted = {}
        # No test labels are used in fitting, selecting architectures or thresholds.
        for kind in kinds:
            print(f'\nFitting {kind} five-class and binary classifiers...',flush=True)
            x = feature_matrix(kind,lex,sem)
            multi,binary = fit_models(x[:n],labels)
            ds = score(dev,source,multi,binary,x[n:n+d])
            union,ugrid=calibrate(ds); b,bgrid=binary_calibrate(ds)
            locked={'union':union,'binary':b}
            predictions(ds,locked)
            result['models'][kind]={'locked':locked,'development':report(ds)}
            write_csv(out/(kind+'_development.csv'),list(ds[0]),ds)
            write_csv(out/(kind+'_union_grid.csv'),list(ugrid[0]),ugrid)
            write_csv(out/(kind+'_binary_grid.csv'),list(bgrid[0]),bgrid)
            joblib.dump({'architecture':kind,'lexical':lexical if kind!='embeddings' else None,'multiclass':multi,'binary':binary,'encoder':result['encoder'] if kind!='tfidf' else None,'thresholds':locked,'training_ids':list(train),'versions':result['versions']},out/(kind+'_experimental.joblib'),compress=3)
            fitted[kind]=(multi,binary,locked)
        choices=[(kind,policy,result['models'][kind]['development'][policy]) for kind in kinds for policy in ('union','binary')]
        eligible=[c for c in choices if c[2]['recall'] is not None and c[2]['recall']>=TARGET]
        best=min(eligible,key=lambda c:(c[2]['selected_rate'],-c[2]['recall'],-(c[2]['precision'] or 0),c[0],c[1]))
        result['development_choice']={'architecture':best[0],'policy':best[1],'metrics':best[2]}
        (out/'locked_selection.json').write_text(json.dumps({'choice':result['development_choice'],'thresholds':{k:v['locked'] for k,v in result['models'].items()}},indent=2),encoding='utf-8')
        # Only now compute diagnostic test predictions/metrics.
        for kind,(multi,binary,locked) in fitted.items():
            x=feature_matrix(kind,lex,sem)
            ts=predictions(score(test,source,multi,binary,x[n+d:]),locked)
            result['models'][kind]['later_test']=report(ts)
            clear=[r for r in ts if r['uncertain']=='0']
            result['models'][kind]['later_test_clear_only']=report(clear)
            write_csv(out/(kind+'_later_test.csv'),list(ts[0]),ts)
            print(f'\n{kind}: later test (diagnostic)',flush=True)
            for name in ('raw','default','union','binary'): print_metrics(name,result['models'][kind]['later_test'][name])
    result['elapsed_seconds']=round(time.monotonic()-start,2)
    (out/'semantic_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(f'\nDevelopment-selected configuration: {best[0]} / {best[1]}. NOT promoted.',flush=True)
    print('Saved report:',out/'semantic_summary.json',flush=True)
    print('Active model and SQLite unchanged. A fresh untouched test is needed before deployment.',flush=True)
    return 0


def register(sub):
    p=sub.add_parser('compare-semantic',help='Compare TF-IDF, frozen sentence embeddings and hybrid classifiers on the historical experiment')
    p.add_argument('--db',type=Path,default=DATABASE,help='Read-only archive matching the frozen split')
    p.add_argument('--threads',type=int,default=4,help='CPU threads (1–16); default 4')
    p.add_argument('--batch-size',type=int,default=32,help='Headlines per embedding batch (1–128); reduce if RAM is limited')
    p.add_argument('--offline',action='store_true',help='Use cached model files only; do not download weights')
    p.add_argument('--baseline-only',action='store_true',help='Run TF-IDF only for troubleshooting; not a semantic comparison')
    p.set_defaults(fn=experiment)
