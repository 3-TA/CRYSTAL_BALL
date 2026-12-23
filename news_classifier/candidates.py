"""High-recall candidate screening; never promotes a headline to a verified event.
The legacy five-class classifier and strict world-state feed are not mutated.
"""
from collections import Counter
from pathlib import Path
import csv
import re
import math
import random
from sklearn.base import clone
from sklearn.utils import class_weight
from .archive import archive_rows, clean_headline, write_csv
from .event_policy import DIRECT, INDIRECT, INFRA, RULES, UNCERTAIN, COMMENTARY
from .paths import PREDICTIONS, DATASETS
from world_state.news_classification import get_model, decide

AUDIT = DATASETS / 'nvda_270_headline_validation_audit.csv'
CANDIDATES = PREDICTIONS / 'event_candidates.csv'
SCREEN = PREDICTIONS / 'candidate_screen.csv'
REVIEW = PREDICTIONS / 'semantic_review.csv'
REVIEW_INPUT = PREDICTIONS / 'semantic_review_input.csv'
TARGETS = PREDICTIONS / 'targeted_training_input.csv'
VERIFIED = PREDICTIONS / 'verified_event_feed.csv'
FIELDS = ['article_id','headline','publisher','published_at','url','raw_label','legacy_label','event_score','binary_score','candidate','signals','priority','label_source']
ACTION = re.compile(r'\b(?:buy[ s]*|bought|acquir\w*|invest\w*|partner\w*|agreement\w*|deal\w*|contract\w*|order\w*|cancel\w*|halt\w*|suspend\w*|resum\w*|delay\w*|cut\w*|slash\w*|restrict\w*|ban\w*|block\w*|approv\w*|licen[cs]\w*|curb\w*|export\w*|launch\w*|unveil\w*|introduc\w*|ship\w*|production|manufactur\w*|capex|spending|earnings|guidance|revenue|resign\w*|appoint\w*|lawsuit\w*|investigat\w*|fine[ds]?|stock split|price cut|tariff\w*|sanction\w*|expan\w*|scrap\w*|commit\w*|shortage\w*|ceo|cfo)\b',re.I)


def norm(text):
    return ' '.join(re.findall(r'\w+',text.casefold()))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def validate_threshold(value):
    if not math.isfinite(value) or not 0 <= value <= 1: raise ValueError('Thresholds must be between 0 and 1.')


def binary_model(model):
    labels=model.training_labels
    y=[int(r['label']=='event') for r in labels.values()]
    if len(set(y)) != 2: raise ValueError('Binary detector needs both event and non-event training examples.')
    # Clone the feature pipeline, not the fitted weights. Class balance favours recall.
    estimator=clone(model.estimator)
    estimator.set_params(classifier__class_weight='balanced')
    estimator.fit([r['headline'] for r in labels.values()],y)
    return estimator


def score_archive(rows,model,event_threshold=.15,binary_threshold=.35,profile='focused',include_labelled=False):
    validate_threshold(event_threshold); validate_threshold(binary_threshold)
    independent=getattr(model,'independent_labels',model.training_labels)
    binary=binary_model(model)
    selected=[r for r in rows if include_labelled or r['article_id'] not in independent]
    result=[]
    for start in range(0,len(selected),256):
        chunk=selected[start:start+256]; titles=[clean_headline(r) for r in chunk]
        probs=model.predict_proba(titles); bp=binary.predict_proba(titles)[:,list(binary.classes_).index(1)]
        for r,title,p,b in zip(chunk,titles,probs,bp):
            old=decide(title,model.classes_,p,r.get('publisher') or '')
            e=float(p[model.classes_.index('event')]); b=float(b)
            signals=[]
            if old.status=='event': signals.append('legacy_event')
            if old.raw_label=='event': signals.append('raw_event')
            if 'possible missed event' in old.reason: signals.append('legacy_review')
            if e>=event_threshold: signals.append('multiclass_score')
            if b>=binary_threshold: signals.append('binary_score')
            link=bool(DIRECT.search(title) or (INDIRECT.search(title) and INFRA.search(title)))
            families=[kind for kind,_,pattern in RULES if pattern.search(title)] if link else []
            if families: signals.extend('rule:'+kind for kind in families)
            if profile=='broad' and link and ACTION.search(title): signals.append('broad_action')
            # Commentary and uncertainty may reduce rank, but NEVER veto selection.
            priority=max(e,b)+.12*bool(families)+.12*(old.raw_label=='event')-.12*bool(UNCERTAIN.search(title) or COMMENTARY.search(title))
            label=independent.get(r['article_id'],{}).get('label')
            if label=='event': signals.append('independent_event')
            result.append(dict(article_id=r['article_id'],headline=title,publisher=r.get('publisher',''),published_at=r.get('published_at',''),url=r.get('url',''),raw_label=old.raw_label,legacy_label=old.status,event_score=round(e,6),binary_score=round(b,6),candidate=int(bool(signals)),signals=';'.join(signals),priority=round(priority,6),label_source='independent:'+label if label else 'model'))
    return result


def screen(args):
    rows=archive_rows(args.db); model=get_model(args.model)
    independent=getattr(model,'independent_labels',model.training_labels)
    print(f'Active model: {args.model}; fitted {len(model.training_labels)} of {len(independent)} independent labels.',flush=True)
    result=score_archive(rows,model,args.event_threshold,args.binary_threshold,args.profile,args.include_labelled)
    candidates=sorted((r for r in result if r['candidate']),key=lambda r:(-r['priority'],r['article_id']))
    if len({args.output.resolve(),args.screen_output.resolve(),args.db.resolve(),args.model.resolve()})!=4: raise ValueError('Use distinct candidate and full-screen output paths.')
    write_csv(args.screen_output,FIELDS,result); write_csv(args.output,FIELDS,candidates)
    print(f'{len(candidates):,} / {len(result):,} articles selected ({len(candidates)/max(1,len(result)):.1%}); no database writes.')
    print('Signals:',dict(Counter(s for r in candidates for s in r['signals'].split(';'))))
    print(f'Candidate queue: {args.output}\nComplete screen: {args.screen_output}')
    return 0


def evaluate(args):
    model=get_model(args.model); independent=getattr(model,'independent_labels',model.training_labels)
    refs=read_csv(args.audit); rows=archive_rows(args.db); lookup={r['article_id']:r for r in rows}
    if any(r.get('reference_source')=='chatgpt_headline_review_v2' for r in refs):
        raise ValueError('Use news audit-baseline for the frozen chronological test. Ordinary evaluate does not enforce the historical split or locked thresholds.')
    known={norm(r['headline']) for r in independent.values()}; seen=set()
    for ref in refs:
        aid=ref['article_id']
        if aid in seen or aid not in lookup or norm(ref['headline'])!=norm(clean_headline(lookup[aid])): raise ValueError(f'Invalid audit row: {aid}')
        if aid in independent or norm(ref['headline']) in known: raise ValueError(f'Audit leakage: {aid}; retrain without audit headlines.')
        if ref['reference_label'] not in ('event','minor','market_reaction','non_event_discussion','irrelevant'): raise ValueError(f'Invalid audit label: {aid}')
        w=float(ref['sampling_weight'])
        if not math.isfinite(w) or w<=0: raise ValueError(f'Invalid audit weight: {aid}')
        seen.add(aid)
    scores=score_archive(rows,model,args.event_threshold,args.binary_threshold,args.profile)
    by_id={r['article_id']:r for r in scores}; out=[]
    for ref in refs: out.append({**by_id[ref['article_id']], 'reference_label':ref['reference_label'],'sampling_weight':ref['sampling_weight']})
    print(f'Weighted headline benchmark: {len(out)} audit rows; not verified ground truth. Model trained on {len(model.training_labels)} labels.')
    def report(name,pred,full):
        tp=fp=fn=0.; unweighted=0
        for r in out:
            w=float(r['sampling_weight']); actual=r['reference_label']=='event'; guess=bool(pred(r))
            if actual and guess: tp+=w; unweighted+=1
            elif guess: fp+=w
            elif actual: fn+=w
        recall=tp/(tp+fn) if tp+fn else 0.; precision=tp/(tp+fp) if tp+fp else 0.
        print(f'{name:26s} selected={full:5d}  recall={recall:6.1%}  precision={precision:6.1%}  audit event hits={unweighted}')
    report('Legacy strict',lambda r:r['legacy_label']=='event',sum(r['legacy_label']=='event' for r in scores))
    report('Raw five-class',lambda r:r['raw_label']=='event',sum(r['raw_label']=='event' for r in scores))
    report('New candidate screen',lambda r:r['candidate'],sum(r['candidate'] for r in scores))
    if args.output.resolve() in {args.audit.resolve(),args.db.resolve(),args.model.resolve()}: raise ValueError('Output must differ from source paths.')
    write_csv(args.output,FIELDS+['reference_label','sampling_weight'],out)
    print('Saved benchmark:',args.output,'; do not train on this file.')
    return 0


def review_export(args):
    rows=read_csv(args.candidates)
    if args.count is not None and args.count<=0: raise ValueError('Count must be positive.')
    existing={r['article_id'] for r in read_csv(args.existing)} if args.existing.exists() else set()
    selected=[r for r in rows if r['candidate']=='1' and r['article_id'] not in existing]
    selected=selected[:args.count]
    if args.output.resolve() in {args.candidates.resolve(),args.existing.resolve()}: raise ValueError('Output must differ from candidate and review store paths.')
    # Blind review: no probabilities, old labels or rule names.
    fields=['article_id','headline','publisher','published_at','url']
    write_csv(args.output,fields,selected)
    print(f'Exported {len(selected)} blind review headlines; existing reviewed IDs excluded. {args.output}')
    return 0


def targeted(args):
    rows=read_csv(args.screen); model=get_model(args.model)
    independent=getattr(model,'independent_labels',model.training_labels)
    audit=read_csv(args.audit); excluded=set(independent)|{r['article_id'] for r in audit}
    names={norm(r['headline']) for r in list(independent.values())+audit}
    from .reserved import reserved
    reserved_ids,reserved_names=reserved(); excluded.update(reserved_ids); names.update(reserved_names)
    rng=random.Random(args.seed); pool=[]
    for r in rows:
        if r['article_id'] in excluded or norm(r['headline']) in names: continue
        pool.append(r)
    rng.shuffle(pool); result=[]; chosen=set()
    if args.count<=0: raise ValueError('Count must be positive.')
    def add(seq,n):
        added=0
        for r in seq:
            if added>=n or len(result)>=args.count: break
            title=norm(r['headline'])
            if title in names or r['article_id'] in chosen: continue
            names.add(title); chosen.add(r['article_id']); result.append(r); added+=1
    # Spread across rule families instead of repeatedly selecting earnings.
    groups={kind:[r for r in pool if 'rule:'+kind in r['signals'].split(';')] for kind,_,_ in RULES}
    for group in groups.values(): add(group,max(1,args.count//(2*len(groups))))
    add(sorted((r for r in pool if r['candidate']=='1'),key=lambda r:abs(float(r['binary_score'])-.5)),args.count//4)
    add([r for r in pool if r['candidate']=='0'],args.count//4)
    add(pool,args.count)
    if len(result)<args.count: print(f'Only {len(result)} unique eligible headlines available.')
    rng.shuffle(result)
    if args.output.resolve() in {args.screen.resolve(),args.audit.resolve(),args.model.resolve()}: raise ValueError('Output must differ from source paths.')
    write_csv(args.output,['article_id','headline','publisher','published_at','url'],result)
    print(f'Exported {len(result)} blind targeted training headlines. Audit and training IDs/headlines excluded. {args.output}')
    return 0


SEMANTIC_FIELDS=['article_id','headline','label','reason','label_source','prompt_version','event_kind','needs_review']

def import_review(args):
    from .archive import read_labels
    archive=archive_rows(args.db)
    incoming=read_labels(args.labels,archive)
    if args.output.resolve() in {args.labels.resolve(),args.db.resolve(),args.candidates.resolve()}: raise ValueError('Choose a separate review store, not the input label file.')
    merged=read_labels(args.output,archive) if args.output.exists() else {}
    queue={r['article_id'] for r in read_csv(args.candidates) if r['candidate']=='1'}
    for aid,r in incoming.items():
        if aid not in queue: raise ValueError(f'Not in current candidate queue: {aid}')
        if not r.get('reason','').strip(): raise ValueError(f'Missing review reason: {aid}')
        if aid in merged and merged[aid]['label']!=r['label'] and not args.replace: raise ValueError(f'Conflicting review for {aid}; use --replace intentionally.')
        merged[aid]={**r,'label_source':r.get('label_source') or 'external_semantic_review','prompt_version':r.get('prompt_version') or 'candidate-v1'}
    write_csv(args.output,SEMANTIC_FIELDS,merged.values())
    print(f'Imported {len(incoming)} reviews; {len(merged)} total. {dict(Counter(r["label"] for r in merged.values()))}')
    print('Semantic labels are not source verification; no database changes.')
    return 0


def verified_export(args):
    from .archive import read_labels
    from datetime import datetime, date
    archive=archive_rows(args.db); lookup={r['article_id']:r for r in archive}
    reviewed=read_labels(args.review,archive)
    events=[{**r,'publisher':lookup[aid].get('publisher'),'published_at':lookup[aid].get('published_at'),'url':lookup[aid].get('url')} for aid,r in reviewed.items() if r['label']=='event']
    fields=['article_id','headline','publisher','published_at','url','event_kind','reason','verification_status','event_date','verified_at','evidence_url','story_key','verification_notes']
    if args.output.resolve() in {args.review.resolve(),args.db.resolve()}: raise ValueError('Output must differ from semantic review store.')
    if not args.verification:
        # A blank template is deliberate: an LLM headline label does not verify a report.
        write_csv(args.output,fields,events); print(f'Exported {len(events)} semantic events for source verification. Fill verification fields; no event is verified yet.')
        return 0
    verified=read_csv(args.verification); seen=set(); stories={}; known={r['article_id']:r for r in events}
    for v in verified:
        aid=v['article_id']
        if aid in seen or aid not in known or norm(v['headline'])!=norm(known[aid]['headline']): raise ValueError(f'Invalid verification row: {aid}')
        seen.add(aid)
        if v.get('verification_status','').strip().lower()!='verified': continue
        for field in ('event_date','verified_at','evidence_url','story_key','verification_notes'):
            if not v.get(field,'').strip(): raise ValueError(f'{aid}: missing {field}')
        event_day=date.fromisoformat(v['event_date']); verified_at=datetime.fromisoformat(v['verified_at'].replace('Z','+00:00'))
        if verified_at.tzinfo is None or event_day>verified_at.date(): raise ValueError(f'{aid}: invalid verification date/time')
        if not v['evidence_url'].startswith(('https://','http://')): raise ValueError(f'{aid}: evidence URL required')
        row={**known[aid],**{k:v[k] for k in ('verification_status','event_date','verified_at','evidence_url','story_key','verification_notes')}}
        key=v['story_key'].strip(); existing=stories.get(key)
        if existing and existing['event_date']!=row['event_date']: raise ValueError(f'Conflicting event dates for story {key}')
        if not existing or verified_at<datetime.fromisoformat(existing['verified_at'].replace('Z','+00:00')): stories[key]=row
    if args.output.resolve()==args.verification.resolve(): raise ValueError('Output must differ from verification input.')
    write_csv(args.output,fields,sorted(stories.values(),key=lambda r:(r['event_date'],r['story_key'])))
    print(f'Exported {len(stories)} explicitly verified distinct stories. User-supplied evidence not independently fetched; SQLite unchanged.')
    return 0


def register(sub):
    from .paths import DATABASE, DEFAULT_MODEL
    from argparse import ArgumentTypeError
    def probability(s):
        try: n=float(s); validate_threshold(n); return n
        except ValueError as e: raise ArgumentTypeError(str(e)) from e
    def common(p):
        p.add_argument('--db',type=Path,default=DATABASE,help='SQLite article archive (read only)')
        p.add_argument('--model',type=Path,default=DEFAULT_MODEL,help='Trusted trained five-class model; binary detector fits its training labels')
        p.add_argument('--event-threshold',type=probability,default=.15,help='Minimum five-class event score; 0 selects everything, 1 disables this signal except exact 1')
        p.add_argument('--binary-threshold',type=probability,default=.35,help='Minimum class-balanced binary score; lower means more candidates')
        p.add_argument('--profile',choices=['focused','broad'],default='focused',help='Broad adds general action words; focused uses specific rules and model signals only')
    p=sub.add_parser('candidates',help='Screen archive for event candidates without changing SQLite'); common(p)
    p.add_argument('--include-labelled',action='store_true',help='Also screen independent training labels (useful for full archive review)')
    p.add_argument('--output',type=Path,default=CANDIDATES,help='Ranked event candidates CSV')
    p.add_argument('--screen-output',type=Path,default=SCREEN,help='Complete screening CSV including rejected headlines'); p.set_defaults(fn=screen)
    p=sub.add_parser('evaluate',help='Measure weighted event recall and precision on reserved audit'); common(p)
    p.add_argument('--audit',type=Path,default=AUDIT,help='Reserved validation CSV; never train on it')
    p.add_argument('--output',type=Path,default=PREDICTIONS/'candidate_benchmark.csv',help='Per-headline benchmark predictions'); p.set_defaults(fn=evaluate)
    p=sub.add_parser('review-export',help='Export blind semantic review batches')
    p.add_argument('--candidates',type=Path,default=CANDIDATES,help='Candidate queue CSV')
    p.add_argument('--existing',type=Path,default=REVIEW,help='Already reviewed CSV; skip its IDs')
    p.add_argument('--count',type=int,default=200,help='Maximum articles in this batch')
    p.add_argument('--output',type=Path,default=REVIEW_INPUT,help='Blind CSV to upload for independent semantic review'); p.set_defaults(fn=review_export)
    p=sub.add_parser('review-import',help='Validate and merge independently reviewed candidate labels')
    p.add_argument('--db',type=Path,default=DATABASE,help='SQLite archive (read only)')
    p.add_argument('--labels',type=Path,required=True,help='Returned label CSV: article_id, headline, label, reason')
    p.add_argument('--candidates',type=Path,default=CANDIDATES,help='Current candidate queue')
    p.add_argument('--output',type=Path,default=REVIEW,help='Persistent semantic review CSV')
    p.add_argument('--replace',action='store_true',help='Permit explicit replacement of conflicting existing labels'); p.set_defaults(fn=import_review)
    p=sub.add_parser('targeted',help='Export diverse candidates and uncertain examples for training')
    p.add_argument('--screen',type=Path,default=SCREEN,help='Complete candidate screening CSV')
    p.add_argument('--model',type=Path,default=DEFAULT_MODEL,help='Trusted trained classifier to identify existing training labels')
    p.add_argument('--audit',type=Path,default=AUDIT,help='Reserved audit to exclude from training')
    p.add_argument('--count',type=int,default=500,help='Target number of new unique headlines')
    p.add_argument('--seed',type=int,default=42,help='Reproducible sample seed')
    p.add_argument('--output',type=Path,default=TARGETS,help='Blind training input CSV'); p.set_defaults(fn=targeted)
    p=sub.add_parser('merge-labels',help='Merge reviewed training batches without touching source files or audit')
    p.add_argument('--db',type=Path,default=DATABASE,help='Read-only SQLite archive')
    p.add_argument('--base',type=Path,default=DATASETS/'news_chatgpt_500_labelled.csv',help='Existing training dataset')
    p.add_argument('--labels',type=Path,required=True,help='New independently labelled training batch')
    p.add_argument('--audit',type=Path,default=AUDIT,help='Reserved audit to exclude from training')
    p.add_argument('--output',type=Path,default=DATASETS/'news_training_merged.csv',help='New combined label dataset; use for retraining'); p.set_defaults(fn=merge_labels)
    p=sub.add_parser('verify-export',help='Export semantic events for verification or assemble a verified story feed')
    p.add_argument('--db',type=Path,default=DATABASE,help='SQLite archive (read only)')
    p.add_argument('--review',type=Path,default=REVIEW,help='Imported semantic review CSV')
    p.add_argument('--verification',type=Path,help='Optional filled verification template; blank exports an empty verification template')
    p.add_argument('--output',type=Path,default=PREDICTIONS/'verification_queue.csv',help='Destination; use verified_event_feed.csv when assembling verified stories'); p.set_defaults(fn=verified_export)


def merge_labels(args):
    from .archive import read_labels
    archive=archive_rows(args.db)
    base=read_labels(args.base,archive); new=read_labels(args.labels,archive)
    audit=read_csv(args.audit); excluded={r['article_id'] for r in audit}; names={norm(r['headline']) for r in audit}
    if args.output.resolve() in {args.base.resolve(),args.labels.resolve(),args.audit.resolve(),args.db.resolve()}: raise ValueError('Choose a new output file; inputs are preserved.')
    merged=dict(base)
    for aid,r in new.items():
        if aid in merged and merged[aid]['label']!=r['label']: raise ValueError(f'Conflicting labels for {aid}; adjudicate before merging.')
        merged[aid]=r
    from .reserved import check
    check(merged)
    title_labels={}
    for aid,r in merged.items():
        title=norm(r['headline'])
        if aid in excluded or title in names: raise ValueError(f'Reserved audit leakage: {aid}')
        if title in title_labels and title_labels[title]!=r['label']: raise ValueError(f'Conflicting duplicate headline labels: {r["headline"]}')
        title_labels[title]=r['label']
    write_csv(args.output,SEMANTIC_FIELDS,merged.values())
    print(f'Merged {len(merged)} labels, including {len(set(new)-set(base))} new IDs. {dict(Counter(r["label"] for r in merged.values()))}')
    return 0
