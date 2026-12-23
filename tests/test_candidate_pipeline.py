"""Offline regression tests for candidate selection, semantic review, and verified state."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from news_classifier.candidates import score_archive, import_review, verified_export, review_export, norm
from news_classifier.semantic import request_batch
from news_classifier.verified_state import state_events
from news_classifier.archive import write_csv
from news_classifier.model import NewsClassifier
from news_classifier.labels import LABELS


class CandidateTests(unittest.TestCase):
    def test_no_rule_veto(self):
        titles=['Nvidia announces financial results','Nvidia holds routine webinar','Nvidia shares surge','Why buy Nvidia stock','Local football game']
        model=NewsClassifier().fit(titles,['event','minor','market_reaction','non_event_discussion','irrelevant'])
        model.training_labels={str(i):{'headline':t,'label':label} for i,(t,label) in enumerate(zip(titles,['event','minor','market_reaction','non_event_discussion','irrelevant']))}
        model.independent_labels=model.training_labels
        rows=[{'article_id':'x','title':'Nvidia reportedly slashes production of AI chips','publisher':''}]
        result=score_archive(rows,model,event_threshold=1,binary_threshold=1,profile='broad')
        self.assertEqual(result[0]['candidate'],1)
        self.assertIn('broad_action',result[0]['signals'])
        self.assertEqual(score_archive([{'article_id':'0','title':titles[0]}],model),[])

    def test_api_ids_and_request_blinding(self):
        mock=SimpleNamespace(ok=True,json=lambda:{'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'{"labels":[{"article_id":"a","label":"event","reason":"New action","event_kind":"policy","needs_review":false}]}'}]}]})
        with patch('news_classifier.semantic.requests.post',return_value=mock) as post:
            labels,usage=request_batch('test',[{'article_id':'a','headline':'Nvidia export decision','raw_label':'minor'}],'fake',10)
            self.assertEqual(labels[0]['label'],'event')
            self.assertNotIn('raw_label',post.call_args.kwargs['json']['input'])
            with self.assertRaises(ValueError): request_batch('test',[{'article_id':'b','headline':'another'}],'fake',10)

    def test_verified_time_cutoff(self):
        article={'article_id':'a','title':'Nvidia announces deal','entity':'NVDA','available_at':'2025-01-01T00:00:00+00:00','published_at':'2025-01-01','publisher':''}
        db=SimpleNamespace(query=lambda *args:[article])
        row=dict(article_id='a',headline=article['title'],verification_status='verified',event_date='2025-01-01',verified_at='2025-01-03T00:00:00+00:00',evidence_url='https://example.com/source',story_key='deal-1',verification_notes='Source checked')
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'feed.csv'; write_csv(path,list(row),[row])
            self.assertEqual(state_events(db,path,'2025-01-02T00:00:00+00:00','NVDA'),[])
            self.assertEqual(len(state_events(db,path,'2025-01-04T00:00:00+00:00','NVDA')),1)
            row['verification_status']='pending'; write_csv(path,list(row),[row])
            with self.assertRaises(ValueError): state_events(db,path,'2025-01-04T00:00:00+00:00','NVDA')

if __name__=='__main__': unittest.main()
