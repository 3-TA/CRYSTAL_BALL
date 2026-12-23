"""Small CPU-only TF-IDF classifier fitted exclusively on independent labels."""
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


class NewsClassifier:
    def __init__(self):
        self.estimator = Pipeline([
            ('features', FeatureUnion([
                ('words',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,strip_accents='unicode',max_features=30000)),
                ('characters',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,sublinear_tf=True,max_features=50000)),
            ])),
            # Preserve observed label frequencies, rather than forcing equal class weights.
            ('classifier', LogisticRegression(C=10,max_iter=1200,random_state=42)),
        ])
        self.training_labels = {}

    def fit(self, headlines, labels):
        self.estimator.fit(headlines, labels)
        return self

    def predict_proba(self, headlines):
        return self.estimator.predict_proba(headlines)

    @property
    def classes_(self):
        return list(self.estimator.classes_)

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp'); joblib.dump(self,tmp); tmp.replace(path)

    @staticmethod
    def load(path):
        # Load only trusted local joblib files.
        model=joblib.load(path)
        if not isinstance(model,NewsClassifier) or not model.training_labels:
            raise ValueError('Model lacks independent training-label provenance; retrain with news train.')
        return model
