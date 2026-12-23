import unittest
from .evaluate import metrics,cutoff,outer,scores

class EvalTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(metrics([0,0,1,1],[0,1,0,1]),[1,1,1,1,.5,.5,.5])
    def test_one_class(self):
        self.assertIsNone(cutoff([1,1],[.2,.3]))
    def test_negative(self):
        self.assertEqual(cutoff([0,1],[-7,-3]),-3)
    def test_no_test_influence(self):
        m={i:dict(fold=i//2,visual_fake=i%2) for i in range(4)}
        self.assertEqual(outer(m,[1,2,3,4],1),2)
        self.assertEqual(outer(m,[1,2,-100,0],1),2)
    def test_wrong_fold(self):
        with self.assertRaises(ValueError):
            scores([dict(clip_id='a',fold='1')],{'a':dict(fold='2')})
    def test_missing(self):
        r=dict(clip_id='a',fold='1',available='0',score='')
        self.assertIsNone(scores([r],{'a':r})['a'])
