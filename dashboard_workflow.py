"""Persistent, standard-library-only workflow state and blind batch matching."""
import csv
import json
import re
from datetime import datetime
from pathlib import Path

LABELS={'event','minor','market_reaction','non_event_discussion','irrelevant'}

def normal(text): return ' '.join(re.findall(r'\w+', text.casefold()))

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def labelled(path):
    try:
        with Path(path).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if not {'article_id','headline','label'}<=set(reader.fieldnames or []): return None
            rr=list(reader)
        if not rr or any(not r.get('article_id') or not r.get('headline') or r.get('label') not in LABELS for r in rr): return None
        ids={r['article_id']:normal(r['headline']) for r in rr}
        return ids if len(ids)==len(rr) else None
    except (OSError,ValueError,UnicodeError,csv.Error): return None

def matches(batch, returned):
    try:
        a=rows(batch); b=labelled(returned)
        return bool(a and b and len(a)==len(b) and {r['article_id']:normal(r['headline']) for r in a}==b)
    except (OSError,ValueError,UnicodeError,csv.Error,KeyError): return False

def stamp(path):
    try:
        st=Path(path).stat(); return [st.st_size,st.st_mtime_ns]
    except OSError: return None

class Workflow:
    def __init__(self, root):
        self.root=Path(root); self.path=self.root/'dashboard_workflow_state.json'
        self.pred=self.root/'data/news/predictions'; self.datasets=self.root/'data/news/datasets'
        try: self.data=json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError,ValueError): self.data={}
        if not isinstance(self.data,dict): self.data={}
    def save(self):
        tmp=self.path.with_suffix('.tmp'); tmp.write_text(json.dumps(self.data,indent=2),encoding='utf-8'); tmp.replace(self.path)
    def get(self,k,default=None): return self.data.get(k,default)
    def set(self,**kwargs): self.data.update(kwargs); self.save()
    def absolute(self,path): return self.root/Path(path)
    def relative(self,path):
        p=Path(path).resolve()
        try: return p.relative_to(self.root).as_posix()
        except ValueError: return str(p)
    def unique(self,folder,prefix):
        return self.relative(folder/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv'))
    def training(self):
        p=self.get('training')
        if p and labelled(self.absolute(p)): return p
        # Only a suggestion for an existing installation; never auto-use Ollama or audit.
        options=[]; exact=[]
        # Match the trusted installed active model's actual label provenance when possible.
        model_path=self.root/'data/news/models/active_tfidf/classifier.joblib'
        known=None
        if model_path.is_file():
            try:
                from news_classifier.model import NewsClassifier
                model=NewsClassifier.load(model_path)
                known={aid:(normal(r['headline']),r['label']) for aid,r in getattr(model,'independent_labels',model.training_labels).items()}
            except Exception: pass  # Missing dependencies/model: explicit file selection remains available.
        for p in self.datasets.glob('*.csv'):
            ids=labelled(p)
            if not ids: continue
            if known is not None and set(ids)==set(known):
                if {r['article_id']:(normal(r['headline']),r['label']) for r in rows(p)}==known:
                    exact.append((p.stat().st_mtime_ns,str(p)))
            if p.name.startswith('news_chatgpt_') and p.name.endswith('labelled.csv'):
                options.append((len(ids),p.stat().st_mtime_ns,str(p)))
        if exact:
            value=self.relative(max(exact)[1]); self.set(training=value); return value
        # A suggested training input, not a claim that the active model was trained on it.
        return self.relative(max(options)[2]) if options else ''
    def returned(self,kind):
        batch=self.get(kind+'_batch')
        if not batch: return ''
        batch=self.absolute(batch)
        prev=self.get(kind+'_returned')
        if prev and matches(batch,self.absolute(prev)): return prev
        candidates=[]
        for folder in (self.datasets,self.pred,self.root,Path.home()/'Downloads'):
            try:
                for p in folder.glob('*.csv'):
                    if p.resolve()==batch.resolve(): continue
                    if matches(batch,p): candidates.append((p.stat().st_mtime_ns,str(p)))
            except OSError: pass
        if not candidates: return ''
        value=self.relative(max(candidates)[1]); self.set(**{kind+'_returned':value}); return value
