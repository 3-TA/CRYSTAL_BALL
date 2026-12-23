"""Offline tests: synthetic vectors check plumbing, not semantic quality."""
import unittest
import numpy as np
from scipy import sparse
from news_classifier.semantic_experiment import feature_matrix, fit_models, binary_calibrate, predictions

class SemanticExperimentTests(unittest.TestCase):
    def test_feature_weights_and_shapes(self):
        lexical=sparse.csr_matrix([[1.,1.],[1.,1.]])
        semantic=np.array([[1.,0.],[0.,1.]])
        np.testing.assert_allclose(feature_matrix('hybrid',lexical,semantic).toarray(),
                                   [[2**-.5,2**-.5,1.,0.],[2**-.5,2**-.5,0.,1.]])
        self.assertIs(feature_matrix('tfidf',lexical,semantic),lexical)
        self.assertIs(feature_matrix('embeddings',lexical,semantic),semantic)

    def test_binary_and_multiclass_shapes(self):
        x=np.eye(5).repeat(3,axis=0)
        y=np.repeat(['event','minor','irrelevant','market_reaction','non_event_discussion'],3)
        m,b=fit_models(x,y)
        self.assertEqual(m.predict_proba(x).shape,(15,5))
        self.assertEqual(b.predict_proba(x).shape,(15,2))
        self.assertIn(True,b.classes_)

    def test_binary_threshold_and_union_preserve_rules(self):
        rows=[dict(reference_label='event',sampling_weight=1,binary_score=.7,event_score=.1,signals=''),
              dict(reference_label='minor',sampling_weight=1,binary_score=.3,event_score=.1,signals='rule:earnings_report')]
        best,_=binary_calibrate(rows)
        self.assertEqual(best['recall'],1)
        self.assertEqual(best['precision'],1)
        result=predictions(rows,{'binary':best,'union':{'event_threshold':1.,'binary_threshold':best['threshold']}})
        self.assertEqual([r['binary_candidate'] for r in result],[1,0])
        self.assertEqual([r['union_candidate'] for r in result],[1,1])

if __name__=='__main__': unittest.main()
