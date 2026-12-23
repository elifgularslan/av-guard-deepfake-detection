"""Review v5, fixed phoneme times, no model fitting or video recoding."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .av_cost import analyze
from .baselines import b1,compare
from .run import save

def resample(frames,hz,linear=False):
    """Sample only within support. Keep missing values and gaps over 100 ms."""
    times,values=map(np.asarray,zip(*frames))
    out=[]
    for t in np.rint(np.arange(int(times[-1]*hz//1000)+1)*1000/hz).astype(int):
        i=int(times.searchsorted(t))
        if i==len(times) or t<times[0]:
            continue
        if times[i]==t:
            v=values[i]
        elif times[i]-times[i-1]>100:
            v=None
        elif linear:
            a,b=values[i-1:i+1]
            v=None if a is None or b is None else a+(b-a)*(t-times[i-1])/(times[i]-times[i-1])
        else:
            v=values[i-1] if t-times[i-1]<=times[i]-t else values[i]
        out.append((int(t),v))
    return out

def scores(k,d,frames,events):
    details,_=analyze(k,d,frames,events)
    good=[r for r in details if r[5]>0]
    cost=np.average([r[4] for r in good],weights=[r[5] for r in good]) if good else None
    return b1(compare(frames,events,.05,120)),cost,len(good)

def auc(p,n):
    return sum((float(a)>float(b))+.5*(a==b) for a in p for b in n)/(len(p)*len(n))

def run(archive,manifest,out):
    with manifest.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=52 or {r['clip_id'] for r in rows}!={f'c{i:03}' for i in range(1,55)}-{'c026','c042'}:
        raise ValueError('Expected 52 review clips without Video29')
    pairs={}
    results={}
    clips=[]
    with ZipFile(archive) as z:
        def read(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
        reference={r['clip_id']:r for r in read('summary.csv')}
        for r in rows:
            k=r['clip_id']
            d=int(r['duration_ms'])
            pairs.setdefault(r['source_id'],{})[int(r['visual_fake'])]=(k,r['method'])
            f=[(int(a['time_ms']),float(a['mar']) if a['mar'] else None) for a in read('mar/'+k+'.csv')]
            e=[(int(a['time_ms']),a['phoneme']) for a in read('events/'+k+'.csv')]
            for label,fr in [('native',f),('nearest24',resample(f,24)),('nearest25',resample(f,25)),
                             ('nearest30',resample(f,30)),('linear24',resample(f,24,True))]:
                b,c,n=scores(k,d,fr,e)
                if label=='native' and not np.allclose([b,c],[float(reference[k][v]) for v in ('B1','av_cost')],atol=1e-8,rtol=0):
                    raise ValueError('Native scores differ for '+k)
                results.setdefault(label,{})[k]=(b,c)
                clips.append((k,label,round(len(f)*1000/d,3),b,c,n))
    if len(pairs)!=26 or any(set(pair)!={0,1} for pair in pairs.values()):
        raise ValueError('Incomplete pairs')
    summary=[]
    for group in ('all','VideoReTalking','Wav2Lip'):
        selected=[(p[0][0],p[1][0]) for p in pairs.values() if group=='all' or p[1][1]==group]
        for label,values in results.items():
            row=[group,label,len(selected)]
            for j in range(2):
                matches=[(a,b) for a,b in selected if all(v[k][j] is not None for k in (a,b) for v in results.values())]
                pos=[values[b][j] for a,b in matches]
                neg=[values[a][j] for a,b in matches]
                row.extend([len(matches),round(auc(pos,neg),6) if matches else None,sum(int(a>b) for a,b in zip(pos,neg))])
            summary.append(row)
            print(*row)
    out.mkdir(parents=True,exist_ok=False)
    save(out/'sampling.csv',['subset','grid','pairs','B1_pairs','B1_auc','B1_higher','AV_pairs','AV_auc','AV_higher'],summary)
    save(out/'clips.csv',['clip_id','grid','native_fps_est','B1','av_cost','measured_av'],clips)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ['archive','manifest','out']:
        parser.add_argument(arg,type=Path)
    run(**vars(parser.parse_args()))
