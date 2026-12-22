import unittest
from .prepare import ALL,PILOT,index,split
from .compare import compare

class ReviewTests(unittest.TestCase):
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            index('clip_id\nc001\nc001\n')

    def test_split(self):
        ids=sorted(ALL-PILOT-{'c037','c017','c050','c034'})+['c037','c017','c050','c034']
        rows={cid:dict(fold=str(i//2%5+1),source_id=str(i//2),person_id=str(i//2),
                  group_id=str(i//2),relative_path=cid,audio_source_id='',visual_fake=str(i%2))
              for i,cid in enumerate(ids)}
        split(rows)
        rows[ids[0]]['audio_source_id']=rows[ids[2]]['audio_source_id']='shared'
        with self.assertRaisesRegex(ValueError,'audio_source_id'):
            split(rows)

    def test_ablation(self):
        out=compare([[(1,.25)]*12,[(0,1)]*12,[(0,0)]*12])
        self.assertAlmostEqual(out['weighted'][0],.2)
        self.assertAlmostEqual(out['equal'][0],.5)
        self.assertAlmostEqual(out['without_eyes'][0],1)
        self.assertAlmostEqual(out['without_av'][0],0)

    def test_no_evidence(self):
        self.assertTrue(all(v==(None,None) for v in compare([[(0,0)]*10]*3).values()))
