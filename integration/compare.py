"""Compare experimental window fusion rules using held-out branch predictions."""
import argparse
import csv
from pathlib import Path
import numpy as np
from contract import grid,read_branch,BRANCHES
from fusion import fuse
from .prepare import index,split,write

def compare(arrays):
    scores,quality=np.asarray(arrays,dtype=float).transpose(2,1,0)
    variants={'weighted':quality,'equal':(quality>0).astype(float)}
    for i,branch in enumerate(BRANCHES):
        q=quality.copy()
        q[:,i]=0
        variants['without_'+branch]=q
    return {name:fuse(scores,q)[1:] for name,q in variants.items()}

def run(root,manifest):
    rows=index(manifest.read_text(encoding='utf-8-sig'))
    split(rows)
    result=[]
    available=dict.fromkeys(BRANCHES,0)
    for cid,r in sorted(rows.items()):
        fold=r['fold']
        arrays=[]
        for branch in BRANCHES:
            path=root/('fold_'+fold)/branch/(cid+'.csv')
            values=read_branch(path,cid,grid(int(r['duration_ms'])))
            arrays.append(values)
            available[branch]+=sum(q>0 for _,q in values)
        for name,(score,start) in compare(arrays).items():
            result.append([cid,fold,name,score,start,int(score is not None)])
    if not all(available.values()):
        raise ValueError(f'Empty branch or placeholder: {available}')
    dst=root/'fusion_review.csv'
    if dst.exists():
        raise FileExistsError(dst)
    write(dst,['clip_id','fold','variant','score','start_s','available'],result)
    print('Usable windows',available)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('manifest',type=Path)
    run(**vars(p.parse_args()))
