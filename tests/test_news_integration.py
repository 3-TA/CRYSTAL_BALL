"""Offline regression tests; all write tests use temporary files."""
import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from collections import Counter

from news_classifier.archive import archive_rows, read_labels, sample_rows, clean_headline
from news_classifier.paths import DATABASE, DEFAULT_MODEL, LABELLED, PREDICTIONS
from news_classifier.labels import LABELS
from news_classifier.event_policy import event_evidence
from world_state.news_classification import Classification, decide, get_model, classify_rows, model_version
from world_state.database import Database
from world_state.news_ingestion import ingest_articles, reclassify_news


class NewsIntegrationTests(unittest.TestCase):
    def test_archive_coverage(self):
        rows=archive_rows(DATABASE); labels=read_labels(LABELLED,rows)
        with sqlite3.connect(DATABASE) as db:
            self.assertEqual(db.execute('pragma integrity_check').fetchone()[0],'ok')
            stored=dict(db.execute('select article_id,status from news_classifications'))
            independent=dict(db.execute("select article_id,status from news_classifications where label_source='training_label'"))
            self.assertEqual(independent,{aid:r['label'] for aid,r in labels.items()})
            self.assertEqual(len(stored),len(rows))
            self.assertEqual(db.execute("select count(*) from news_articles a join news_stories s on a.story_id=s.story_id join news_classifications c on c.article_id=a.article_id where c.status<>'event' or c.event_kind='' ").fetchone()[0],0)
            self.assertEqual(db.execute("select value from pipeline_meta where key='news_classifier_version'").fetchone()[0],model_version(DEFAULT_MODEL))
        with (PREDICTIONS/'archive_predictions.csv').open(encoding='utf8') as f:
            predictions={r['article_id']:r['predicted_label'] for r in csv.DictReader(f)}
        self.assertFalse(set(predictions)&set(labels))
        self.assertEqual(predictions,{aid:status for aid,status in stored.items() if aid not in labels})

    def test_sample_reproducible_and_excludes_labels(self):
        rows=archive_rows(DATABASE); labels=read_labels(LABELLED,rows)
        pool=[r for r in rows if r['article_id'] not in labels]
        a=sample_rows(pool,100,42); b=sample_rows(pool,100,42)
        self.assertEqual(a,b); self.assertEqual(len({r['article_id'] for r in a}),100)
        self.assertFalse({r['article_id'] for r in a}&labels.keys())

    def test_training_rows_not_sent_to_model(self):
        model=get_model(DEFAULT_MODEL); rows=archive_rows(DATABASE); labelled=[r for r in rows if r['article_id'] in model.independent_labels]
        with patch.object(model,'predict_proba',side_effect=AssertionError('Training article sent to model')):
            result=classify_rows(labelled,DEFAULT_MODEL,model_version(DEFAULT_MODEL))
        self.assertTrue(all(c.label_source=='training_label' for c in result))

    def test_strict_event_decisions(self):
        classes=list(LABELS)
        p=[.05,.10,.05,.05,.75]
        for title in ['Nvidia Blackwell chip may face delays','Jaguar Land Rover Announces Partnership With NVIDIA','Nvidia shares fall after report of CEO investigation','Nvidia to unveil Blackwell at conference next week','Streamline AI development with NVIDIA NeMo']:
            self.assertNotEqual(decide(title,classes,p).status,'event',title)
        self.assertEqual(decide('NVIDIA Announces Financial Results for First Quarter Fiscal 2026',classes,p).status,'event')
        self.assertEqual(decide('US restricts exports of Nvidia AI chips to Middle East',classes,[.1,.5,.2,.1,.1]).status,'event')
        self.assertNotEqual(decide('Nvidia CEO says no further restrictions are needed for chip exports',classes,[.1,.5,.2,.1,.1]).status,'event')

    def test_transaction_rollback_and_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.sqlite'
            with Database(path) as db:
                base=dict(entity='NVDA',collected_at='2025-01-03T00:00:00Z',available_at='2025-01-03T00:00:00Z',source='test',metadata={})
                articles=[dict(base,event_id='test:'+str(i),title='NVIDIA example '+label,observed_at='2025-01-02') for i,label in enumerate(LABELS)]
                expected=[Classification(label,'earnings_report' if label=='event' else '', 'earnings' if label=='event' else '',.8,'test') for label in LABELS]
                with patch('world_state.news_ingestion.classify_rows',return_value=expected):
                    self.assertEqual(ingest_articles(db,articles),5); self.assertEqual(ingest_articles(db,articles),0)
                self.assertEqual(db.query('select count(*) n from news_stories')[0]['n'],1)
                previous=db.query('select * from news_classifications order by article_id')
                with patch('world_state.news_ingestion._store_classification',side_effect=RuntimeError('rollback')):
                    with self.assertRaises(RuntimeError):reclassify_news(db)
                self.assertEqual(previous,db.query('select * from news_classifications order by article_id'))

    def test_ollama_append_mock(self):
        from ollama_labeler.cli import main
        rows=archive_rows(DATABASE)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'labels.csv'
            with patch('ollama_labeler.cli.classify_one',side_effect=lambda i,headline,**kwargs:(i,'minor','mock')):
                self.assertEqual(main(['--count','3','--output',str(out)]),0)
                first=read_labels(out,rows)
                self.assertEqual(main(['--count','2','--output',str(out)]),0)
                second=read_labels(out,rows)
            self.assertEqual(len(first),3);self.assertEqual(len(second),5)
            self.assertTrue(first.keys()<=second.keys())

if __name__=='__main__': unittest.main()
