"""Single-clip exploratory AV score, independent of paired clips, masks and labels."""
import argparse
import csv
from pathlib import Path
import re
import numpy as np
from contract import grid, HEADER, read_branch
from .baselines import compare, b1
from .run import annotations, save, extract
from .phoneme_pilot import read, make_recognizer
from .syncnet_b2 import media
from audit import probe

RADIUS = 200


def analyze(cid, duration, frames, events):
    if duration < 2000 or not frames:
        raise ValueError('Invalid input length')
    ts = np.array([t for t, _ in frames], dtype=float)
    x = np.array([v if v is not None else np.nan for _, v in frames])
    if not np.isfinite(ts).all() or (np.diff(ts)<=0).any() or ts[0]<0 or ts[-1]>=duration:
        raise ValueError('Invalid frame timestamps')
    valid = np.isfinite(x)
    if np.any(x[valid]<0):
        raise ValueError('Invalid MAR')
    if len({t for t,_ in events})!=len(events) or any(p not in ('p','b','m') or not 0<=t<duration for t,p in events):
        raise ValueError('Invalid phoneme events')
    lo,hi = np.percentile(x[valid],[10,90]) if valid.sum()>=10 else (0.,0.)
    details=[]
    for t,p in events:
        roi=np.abs(ts-t)<=RADIUS
        ix=np.flatnonzero(valid & roi)
        if (hi-lo<.02 or len(ix)<3 or not ts[ix[0]]<=t<=ts[ix[-1]]
                or np.diff(ts[ix]).max()>100 or len(ix)<.6*roi.sum()):
            details.append((t,p,None,None,None,0.))
            continue
        open_ratio=np.clip((x[ix]-lo)/(hi-lo),0,1)
        cost=.65*open_ratio+.35*np.abs(ts[ix]-t)/RADIUS
        j=int(np.argmin(cost))
        q=(len(ix)/roi.sum())*min(1.,(ts[ix[-1]]-ts[ix[0]])/(2*RADIUS))
        details.append((t,p,float(open_ratio[j]),int(ts[ix[j]]-t),float(cost[j]),float(q)))
    for_grid=[]
    for start in grid(duration):
        part=[r for r in details if start<=r[0]<start+2000]
        usable=[r for r in part if r[5]>0]
        if not usable:
            for_grid.append((cid,start,0.,0.))
            continue
        score=np.average([r[4] for r in usable],weights=[r[5] for r in usable])
        quality=sum(r[5] for r in part)/len(part)*min(1.,len(usable)/2)
        for_grid.append((cid,start,round(float(score),6),round(quality,6)))
    return details,for_grid


def export(out,cid,duration,frames,events):
    details,rows=analyze(cid,duration,frames,events)
    save(out/'events'/f'{cid}.csv',['time_ms','phoneme','opening','offset_ms','cost','quality'],details)
    dst=out/'av'/f'{cid}.csv'
    save(dst,HEADER,rows)
    read_branch(dst,cid,grid(duration))
    valid=[r for r in details if r[5]>0]
    # Each phoneme counted once even where the 2-s windows overlap.
    score=np.average([r[4] for r in valid],weights=[r[5] for r in valid]) if valid else None
    baseline=b1(compare(frames,events,.05,120))
    return [cid,len(events),len(valid),len(rows),sum(r[3]>0 for r in rows),baseline,score]


def inventory(path,root):
    seen=set()
    for r in read(path):
        cid=r['clip_id']
        d=int(r['duration_ms'])
        p=(root/r['relative_path']).resolve()
        if (not re.fullmatch('c[0-9]{3}',cid) or cid in seen or not p.is_relative_to(root.resolve())
                or len(grid(d))!=int(r['expected_windows'])):
            raise ValueError('Invalid inventory entry '+cid)
        seen.add(cid)
        yield cid,d,p


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--inventory',type=Path)
    arg.add_argument('--root',type=Path,default=Path('data'))
    arg.add_argument('--model',type=Path,default=Path('local/face_landmarker.task'))
    arg.add_argument('--out',type=Path)
    args=arg.parse_args()
    out=args.out or Path('outputs/av_cost_batch' if args.inventory else 'outputs/pilot29/av_cost')
    results=[]
    if args.inventory:
        jobs=list(inventory(args.inventory,args.root))
        if not jobs or not args.model.is_file():
            raise ValueError('Need inventory and face_landmarker.task')
        missing=[str(p) for _,_,p in jobs if not p.is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
        recognize=make_recognizer()
        for cid,d,p in jobs:
            print('Processing',cid,flush=True)
            w,h,pts,has_audio=probe(p)
            if abs(pts[-1]*1000-d)>2:
                raise ValueError(f'{cid}: duration mismatch')
            frames=extract(p,args.model,w,h,[round(t*1000) for t in pts[:-1]])
            pcm=media(p) if has_audio else None
            events=[] if pcm is None else [(t,ph) for t,ph,_ in recognize(pcm[:d*16].astype('float32')/32768,d)]
            save(out/'mar'/f'{cid}.csv',['time_ms','mar'],frames)
            results.append(export(out,cid,d,frames,events))
    else:
        root=Path('outputs/pilot29')
        for name,cid,d in [('original','c026',20666),('fake','c042',20500)]:
            frames=[(int(r['time_ms']),float(r['mar']) if r['mar'] else None)
                    for r in read(root/f'{name}_mar.csv')]
            events=annotations(root/'phonemes'/'auto'/'events'/f'{name}.csv',d)
            results.append(export(out,cid,d,frames,events))
    save(out/'summary.csv',['clip_id','events','measured','windows','usable','B1','av_cost'],results)
    print((out/'summary.csv').read_text())


if __name__=='__main__':
    main()
