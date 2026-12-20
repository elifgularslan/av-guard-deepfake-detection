"""Experimental combination of calibrated branch scores. No fitted weights."""
import numpy as np


def fuse(scores, quality, hop=0.5):
    """Rows are windows, columns are AV, eyes, audio. Missing values use quality 0."""
    s,q = map(lambda x: np.asarray(x,dtype=float),(scores,quality))
    if s.shape!=q.shape or s.ndim!=2 or s.shape[1]!=3 or hop<=0 or not len(s):
        raise ValueError('Expected nonempty T x 3 and positive hop')
    if not np.all(np.isfinite(q)) or np.any((q<0)|(q>1)):
        raise ValueError('Invalid quality')
    s = np.where(q>0,s,0)
    if not np.all(np.isfinite(s)) or np.any((s<0)|(s>1)):
        raise ValueError('Invalid score')
    valid = q.sum(axis=1)>0
    curve = np.divide((s*q).sum(axis=1),q.sum(axis=1),out=np.full(len(s),np.nan),where=valid)
    # A run of centers spanning about 5 s, with at least 80% coverage.
    n = min(len(s),max(1,round(5/hop)))
    coverage = np.convolve(valid.astype(float),np.ones(n),'valid')
    total = np.convolve(np.nan_to_num(curve),np.ones(n),'valid')
    ok = coverage>=.8*n
    if not ok.any():
        return curve,None,None
    rolling = np.divide(total,coverage,out=np.full_like(total,-1),where=ok)
    j = int(rolling.argmax())
    return curve,float(rolling[j]),j*hop
