"""Frozen historical experiment: fit two comparable models, calibrate on development only,
then score the later headline test. Never modifies SQLite or the active model."""
import csv
import json
import math
import hashlib
from collections import Counter
from pathlib import Path
from .paths import DATASETS, DATABASE, NEWS_DATA
from .archive import archive_rows, read_labels, clean_headline, write_csv
from .candidates import norm, score_archive, read_csv
from .model import NewsClassifier

TRAIN=DATASETS/'news_audited_historical_train.csv'
AUDIT_REPORT=DATASETS/'training_label_audit_1000.csv'
DEV=DATASETS/'nvda_historical_development.csv'
TEST=DATASETS/'nvda_chronological_test_200.csv'
MANIFEST=DATASETS/'nvda_story_group_manifest.csv'
LOCK=DATASETS/'nvda_audit_experiment_manifest.json'
OUT=NEWS_DATA/'evaluation'/'audit_v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_inputs(archive):
    lock=json.loads(LOCK.read_text(encoding='utf-8'))
    for name, digest in lock['files'].items():
        if sha(DATASETS/name)!=digest: raise ValueError(f'Frozen experiment input changed: {name}. Preserve this experiment; use a separate new one.')
    groups={r['article_id']:r for r in read_csv(MANIFEST)}
    by_id={r['article_id']:r for r in archive}
    train=read_labels(TRAIN,archive); dev=read_csv(DEV); test=read_csv(TEST); report=read_csv(AUDIT_REPORT)
    if len(groups)!=lock['archive_count']: raise ValueError('Manifest ID count mismatch.')
    sets=[]; ids=[]
    for name,rs in [('training',list(train.values())),('development',dev),('test',test)]:
        g=set(); seen=set()
        for r in rs:
            aid=r['article_id']; meta=groups.get(aid)
            if not meta or aid not in by_id or aid in seen or norm(r['headline'])!=norm(clean_headline(by_id[aid])) or norm(r['headline'])!=norm(meta['headline']): raise ValueError(f'{name}: invalid article {aid}')
            if (by_id[aid].get('published_at') or '')!=meta['published_at']: raise ValueError(f'{name}: publication date changed: {aid}')
            if meta['period']!=('test_period' if name=='test' else 'historical'): raise ValueError(f'{name}: date split violation {aid}')
            if name!='training':
                if r['reference_label'] not in ('event','minor','market_reaction','non_event_discussion','irrelevant'): raise ValueError('Invalid reference label')
                w=float(r['sampling_weight']);
                if not math.isfinite(w) or w<=0: raise ValueError('Invalid weight')
            seen.add(aid);g.add(meta['story_group'])
        sets.append(g);ids.append(seen)
    for i in range(3):
        for j in range(i):
            if sets[i]&sets[j] or ids[i]&ids[j]: raise ValueError('Reserved group or article overlap')
    # No lexical group with any article in the embargo or holdout may occur in training or dev.
    reserved={r['story_group'] for r in groups.values() if r['period']!='historical'}
    if reserved & (sets[0]|sets[1]): raise ValueError('Chronological group leakage')
    previous={r['article_id']:r['previous_label'] for r in report}
    if not set(train)<=set(previous): raise ValueError('Original label provenance missing')
    return train,dev,test,previous,by_id

def fit(labels):
    model=NewsClassifier().fit([r['headline'] for r in labels.values()],[r['label'] for r in labels.values()])
    model.training_labels=labels;model.independent_labels=labels
    return model

def selected(r,e,b):
    # Mirrors focused mode: fixed signals are retained; thresholds only change score signals.
    fixed=set(filter(None,r['signals'].split(';')))-{'multiclass_score','binary_score'}
    return bool(fixed or float(r['event_score'])>=e or float(r['binary_score'])>=b)

def metrics(rows,pred):
    tp=fp=fn=tn=0.; n=hits=events=0
    for r in rows:
        w=float(r['sampling_weight']); y=r['reference_label']=='event'; p=bool(pred(r)); n+=1;hits+=int(y and p);events+=int(y)
        if y and p:tp+=w
        elif p:fp+=w
        elif y:fn+=w
        else:tn+=w
    return {'rows':n,'event_rows':events,'event_hits':hits,'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,'selected_rate':(tp+fp)/(tp+fp+fn+tn) if n else None,'weighted_tp':tp,'weighted_fp':fp,'weighted_fn':fn,'weighted_tn':tn}

def calibrate(rows):
    # Fixed in advance; only development labels are seen here. No test score is used in selection.
    grid=[round(i/100,2) for i in range(0,101,5)]
    options=[]
    for e in grid:
        for b in grid:
            m=metrics(rows,lambda r:selected(r,e,b));options.append({'event_threshold':e,'binary_threshold':b,**m})
    eligible=[x for x in options if x['recall'] is not None and x['recall']>=.95]
    if not eligible: raise ValueError('No calibration grid point meets development recall target.')
    best=min(eligible,key=lambda x:(x['selected_rate'],-x['recall'],-(x['precision'] or 0),-x['event_threshold'],-x['binary_threshold']))
    return best,options

def run(args):
    archive=archive_rows(args.db); train,dev,test,original,lookup=verify_inputs(archive)
    out=Path(args.output_dir)
    if out.resolve()==DATASETS.resolve() or DATASETS.resolve() in out.resolve().parents: raise ValueError('Use a separate evaluation output folder.')
    out.mkdir(parents=True,exist_ok=True)
    result={'training_rows':len(train),'development_rows':len(dev),'test_rows':len(test),'models':{},'notes':['Headline labels, not verified events.','Approximate lexical groups and date embargo; paraphrased story leakage remains possible.','Test weights apply to one random representative per eligible lexical group, not all archive articles.','Test is dominated by late-2026 headlines; repeated event families remain.','Development weights inherited from original audit; calibration is diagnostic.']}
    # Both fits use exactly the same IDs. Old 1,000-model is not tested because it saw later-period training articles.
    old={a:{**r,'label':original[a]} for a,r in train.items()}
    fits={name:fit(labels) for name,labels in [('original_labels',old),('audited_labels',train)]}
    prepared={}
    for name,model in fits.items():
        scored=score_archive([lookup[r['article_id']] for r in dev],model,.15,.35,'focused')
        by={r['article_id']:r for r in scored}; ds=[{**by[r['article_id']],**{k:r[k] for k in ('reference_label','sampling_weight')}} for r in dev]
        best,grid=calibrate(ds); prepared[name]=(model,best)
        result['models'][name]={'label_counts':dict(Counter(r['label'] for r in model.training_labels.values())),'development_default':metrics(ds,lambda r:r['candidate']),'calibration':best}
        write_csv(out/(name+'_calibration.csv'),list(grid[0]),grid)
        model.save(out/(name+'_classifier.joblib'))
    # Both thresholds frozen before looking at test outcomes.
    (out/'locked_thresholds.json').write_text(json.dumps({k:{'event_threshold':v[1]['event_threshold'],'binary_threshold':v[1]['binary_threshold']} for k,v in prepared.items()},indent=2),encoding='utf-8')
    for name,(model,best) in prepared.items():
        scored=score_archive([lookup[r['article_id']] for r in test],model,.15,.35,'focused')
        by={r['article_id']:r for r in scored}; ts=[{**by[r['article_id']],**{k:r[k] for k in ('reference_label','sampling_weight','uncertain','story_group','review_cluster','stratum')}} for r in test]
        e,b=best['event_threshold'],best['binary_threshold']
        # Re-evaluate exact scores at the thresholds, avoiding six-decimal rounding edge cases.
        exact=score_archive([lookup[r['article_id']] for r in test],model,e,b,'focused'); final={r['article_id']:r['candidate'] for r in exact}
        for r in ts:r['calibrated_candidate']=final[r['article_id']]
        m=result['models'][name];m['test_raw']=metrics(ts,lambda r:r['raw_label']=='event');m['test_default']=metrics(ts,lambda r:r['candidate']);m['test_calibrated']=metrics(ts,lambda r:r['calibrated_candidate']);m['test_calibrated_clear_only']=metrics([r for r in ts if r['uncertain']=='0'],lambda r:r['calibrated_candidate'])
        write_csv(out/(name+'_test_predictions.csv'),list(ts[0]),ts)
    (out/'audit_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Historical experiment: {len(train)} train / {len(dev)} development / {len(test)} later test headlines.')
    for name,m in result['models'].items():
        c=m['calibration'];print(f'\n{name}: locked thresholds {c["event_threshold"]:.2f}, {c["binary_threshold"]:.2f}')
        for k in ('test_raw','test_default','test_calibrated','test_calibrated_clear_only'):
            v=m[k];print(f'  {k}: recall={v["recall"]:.1%}, precision={v["precision"]:.1%}, selected={v["selected_rate"]:.1%}, event hits={v["event_hits"]}/{v["event_rows"]}')
    print('Saved report:',out/'audit_summary.json');print('Active model and SQLite unchanged. Do not tune on test results.')
    return 0

def register(sub):
    p=sub.add_parser('audit-baseline',help='Run frozen chronological benchmark experiment without replacing active model')
    p.add_argument('--db',type=Path,default=DATABASE,help='Read-only SQLite archive matching the frozen experiment')
    p.add_argument('--output-dir',type=Path,default=OUT,help='Separate directory for reports and experimental models; active model is not modified')
    p.set_defaults(fn=run)
