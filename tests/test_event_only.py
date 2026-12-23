"""Tests for the new independent historical classifier; no network or actual DB writes."""
import csv, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from news_classifier import event_only as e

class EventOnlyTests(unittest.TestCase):
    def test_label_mapping_all_dates(self):
        rows=[dict(article_id='a',entity='A',title='Company launches product',published_at='2022-01-01'),dict(article_id='b',entity='A',title='Should you buy shares?',published_at='2026-11-28')]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'labels.csv';e.write_csv(p,['article_id','headline','label'],[dict(article_id='a',headline=rows[0]['title'],label='event'),dict(article_id='b',headline=rows[1]['title'],label='non_event_discussion')]);labels=e.load_labels(p,rows);self.assertEqual([v['label'] for v in labels.values()],[1,0])
    def test_all_articles_and_reference_precedence(self):
        rows=[dict(article_id=str(i),entity='A' if i!=3 else 'B',title='Company launches product',published_at='2024-01-01T12:00:00Z' if i!=2 else '2024-01-02T12:00:00Z') for i in range(4)]
        bundle={'labels':{'0':dict(entity='A',headline=rows[0]['title'],label=1,original_label='event',reason='launch')},'metadata':{'training_entities':['A']}}
        out,log=e.build_outputs(rows,[.1,.9,.9,.9],bundle,.5,'hash')
        self.assertEqual(len(out),4);self.assertEqual(len(log),3);self.assertEqual(out[0]['label'],'event');self.assertEqual(out[0]['model_label'],'not_event');self.assertEqual(out[0]['event_id'],out[1]['event_id']);self.assertEqual(out[3]['entity_seen_in_training'],0)
        self.assertTrue(all(r['verification_status']=='unverified' for r in log))
    def test_timestamp_does_not_change_score(self):
        titles=['Acme buys new company','Acme reports earnings','Acme launches chip','Should I buy Acme shares','Acme stock price falls','Acme investment opinion']
        y=np.array([1,1,1,0,0,0]); sem=np.eye(6,dtype=np.float32)
        for kind in e.KINDS:
            v,c=e.fit(kind,titles,y,sem,42); p=e.predict(kind,v,c,titles,sem); self.assertEqual(p.shape,(6,));self.assertTrue(((p>=0)&(p<=1)).all())
            rows=[dict(article_id='x',entity='A',title=titles[0],published_at='2022-01-01T00:00:00Z')]
            b={'labels':{},'metadata':{'training_entities':['A']}}
            a,_=e.build_outputs(rows,[p[0]],b,.5,'h');rows[0]['published_at']='2026-11-01T00:00:00Z';z,_=e.build_outputs(rows,[p[0]],b,.5,'h');self.assertEqual(a[0]['label'],z[0]['label']);self.assertEqual(a[0]['event_score'],z[0]['event_score'])
    def test_csv_multicompany(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'archive.csv'; e.write_csv(p,['article_id','entity','headline'],[dict(article_id='a',entity='A',headline='Acme news'),dict(article_id='b',entity='B',headline='Beta news')]);rows=e.source_rows(None,p);self.assertEqual([r['entity'] for r in rows],['A','B'])
    def test_threshold_validation(self):
        import argparse
        with self.assertRaises(argparse.ArgumentTypeError):e.probability('1.1')
        with self.assertRaises(argparse.ArgumentTypeError):e.probability('nan')

if __name__=='__main__':unittest.main()
