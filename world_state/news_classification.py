"""Preserve training labels; gate model-predicted events before world-state use."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from dataclasses import dataclass
from news_classifier.paths import DEFAULT_MODEL
from news_classifier.labels import LABELS
from news_classifier.archive import clean_headline
from news_classifier.event_policy import VERSION, EVENT_THRESHOLD, EVENT_MARGIN, event_evidence, strong_evidence

@dataclass(frozen=True)
class Classification:
    status: str
    event_kind: str
    topic: str
    score: float
    reason: str
    raw_label: str = ''
    event_score: float | None = None
    needs_review: bool = False
    label_source: str = 'model'

@lru_cache(maxsize=4)
def _model_version(path,size,mtime):
    return VERSION + ':' + sha256(path.read_bytes()).hexdigest()

def model_version(path):
    path=Path(path).resolve(); stat=path.stat()
    return _model_version(path,stat.st_size,stat.st_mtime_ns)

@lru_cache(maxsize=2)
def _load_model(path,version):
    from news_classifier.model import NewsClassifier
    model=NewsClassifier.load(path)
    if set(model.classes_) != set(LABELS): raise ValueError('Training must cover all five classes')
    return model

def get_model(path):
    return _load_model(Path(path).resolve(),model_version(path))

def training_classification(row,label):
    title=clean_headline(row); evidence,why=event_evidence(title)
    kind,topic=evidence if label=='event' and evidence else ('','')
    review=(label=='event' and not evidence) or (label!='event' and bool(evidence))
    return Classification(label,kind,topic,1.0,'Preserved independent training label; score=1 is a source marker, not model confidence; '+why,label,None,review,'training_label')

def decide(title,classes,p,publisher=""):
    ranked=sorted(range(len(classes)),key=lambda i:float(p[i]),reverse=True)
    idx=ranked[0]; raw=str(classes[idx]); event_idx=classes.index('event'); e=float(p[event_idx]); margin=float(p[idx]-p[ranked[1]])
    evidence,why=event_evidence(title)
    label=raw; kind=topic=''; review=float(p[idx])<0.5 or margin<0.15
    reason='Model score (uncalibrated)'
    if raw=='event':
        if strong_evidence(title,publisher,evidence):
            kind,topic=evidence; review=True
            reason+='; narrow explicit-action override; candidate requires source verification'
        elif evidence and e>=EVENT_THRESHOLD and margin>=EVENT_MARGIN:
            kind,topic=evidence
            reason+='; strict event gate passed'
        else:
            idx=next(i for i in ranked if classes[i]!='event')
            label=str(classes[idx]); review=True
            reason+=f'; event withheld: {why}; event_score={e:.4f}; margin={margin:.4f}; provisional fallback'
    elif strong_evidence(title,publisher,evidence):
        label='event'; idx=event_idx; kind,topic=evidence; review=True
        reason+='; narrow explicit-action override; candidate requires source verification'
    elif evidence or e>=0.20:
        review=True; reason+='; possible missed event, review'
    return Classification(label,kind,topic,round(float(p[idx]),4),reason,raw,round(e,4),review,'model')

def classify_rows(rows,path,version,batch_size=256):
    if not rows:return []
    model=_load_model(Path(path).resolve(),version)
    result=[None]*len(rows); pending=[]
    for i,row in enumerate(rows):
        labelled=getattr(model,'independent_labels',model.training_labels).get(row['article_id'])
        if labelled is not None:
            if ' '.join(clean_headline(row).split()).casefold() != ' '.join(labelled['headline'].split()).casefold():
                raise ValueError('Stored training headline changed: '+row['article_id'])
            result[i]=training_classification(row,labelled['label'])
        else: pending.append((i,row))
    for start in range(0,len(pending),batch_size):
        chunk=pending[start:start+batch_size]; titles=[clean_headline(r) for _,r in chunk]
        probs=model.predict_proba(titles)
        for (i,row),title,p in zip(chunk,titles,probs): result[i]=decide(title,model.classes_,p,row.get("publisher") or "")
    return result
