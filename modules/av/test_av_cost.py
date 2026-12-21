import unittest
from .av_cost import analyze


class CostTests(unittest.TestCase):
    def setUp(self):
        self.f=[(t,(t%1000)/1000) for t in range(0,4000,40)]

    def test_no_events(self):
        _,rows=analyze('c',4000,self.f,[])
        self.assertEqual(len(rows),5)
        self.assertTrue(all(row[2:]==(0,0) for row in rows))

    def test_missing(self):
        for val in [None,.2]:
            _,rows=analyze('c',4000,[(t,val) for t,x in self.f],[(900,'m')])
            self.assertEqual(rows[0][3],0)

    def test_offset_penalty(self):
        def event(t):
            return analyze('c',4000,self.f,[(t,'p')])[0][0]
        self.assertLess(event(1000)[4],event(920)[4])
        self.assertEqual(event(920)[3],80)

    def test_edge(self):
        d,_=analyze('c',4000,self.f,[(3990,'b')])
        self.assertEqual(d[0][5],0)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            analyze('c',4000,self.f,[(500,'b'),(500,'p')])
