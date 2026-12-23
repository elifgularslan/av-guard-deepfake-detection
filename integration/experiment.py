"""Run the v6 pilot-excluded comparison. Never fit on pooled OOF scores."""
import argparse, csv, io, shutil, tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sklearn.metrics import roc_auc_score,roc_curve
from .prepare import index,split,write
from .evaluate import metrics,outer,scores,load
from .compare import run as combine
from contract import grid,read_branch,BRANCHES
from fusion import fuse

def validate_manifest(meta,proxy,intervals):
    if set(proxy)!=set(meta) or set(intervals)!={k for k,r in meta.items() if r['audio_change']=='1'}:
        raise ValueError('Clip or interval mismatch')
    for k,r in meta.items():
        if dict(r,audio_fake=r['audio_change'])!=proxy[k]:
            raise ValueError('Manifest mismatch '+k)
        if k in intervals:
            iv=intervals[k]
            if not 0<=int(iv['audio_start_ms'])<int(iv['audio_end_ms'])<=int(r['duration_ms']):
                raise ValueError(k)

def read_audio(archive,meta,root):
    paths=[f"fold_{r['fold']}/audio/{k}.csv" for k,r in meta.items()]+['baselines/B3.csv']
    with ZipFile(archive) as z:
        if sorted(z.namelist())!=sorted(paths+['manifest_audio_change.csv','audio_intervals_52.csv']):
            raise ValueError('Unexpected or duplicate ZIP entries')
        validate_manifest(meta,*[index(z.read(n).decode('utf-8-sig')) for n in ('manifest_audio_change.csv','audio_intervals_52.csv')])
        for name in paths:
            dst=root/name
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_bytes(z.read(name))
    return scores(load(root/'baselines/B3.csv'),meta)

def single(data):
    s,q=np.asarray(data).T
    return float(np.average(s,weights=q)) if sum(q)>0 else None

def rolling(data):
    a=np.zeros((len(data),3))
    q=a.copy()
    a[:,0],q[:,0]=np.asarray(data).T
    return fuse(a,q)[1]

def run(archive,manifest,source,out):
    meta=index(manifest.read_text(encoding='utf-8-sig'))
    split(meta)
    if out.exists():raise FileExistsError('Choose a fresh output directory')
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        methods={n:scores(load(source/d/(n+'.csv')),meta) for n,d in [('B1','baselines'),('B2','baselines'),('av_cost','scores'),('eyes','scores')]}
        methods['B3']=read_audio(archive,meta,root)
        quality=[]
        for k,r in meta.items():
            rel=Path('fold_'+r['fold'])
            for b in BRANCHES:
                name=rel/b/(k+'.csv')
                if b!='audio':
                    (root/name).parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(source/name,root/name)
                data=read_branch(root/name,k,grid(int(r['duration_ms'])))
                quality.append([k,b,len(data),sum(q>0 for _,q in data),np.mean([q for _,q in data])])
                methods.setdefault(b+'_rolling',{})[k]=rolling(data)
                if b=='audio':methods.setdefault('audio',{})[k]=single(data)
                if b=='eyes' and not np.isclose(single(data),methods['eyes'][k]):
                    raise ValueError('Eye mismatch '+k)
        combine(root,manifest)
        variants=load(root/'fusion_review.csv')
        for n in ('equal','weighted','without_av','without_eyes','without_audio'):
            methods[n]=scores([r for r in variants if r['variant']==n],meta)
        report(meta,methods,out)
        write(out/'quality.csv',['clip_id','branch','windows','usable','mean_quality'],quality)
        shutil.copyfile(root/'fusion_review.csv',out/'fusion_review.csv')

def report(meta,methods,out):
    ids=sorted(meta)
    common=[k for k in ids if all(v[k] is not None for v in methods.values())]
    if not common:raise ValueError('No common cases')
    y={k:int(r['visual_fake']) for k,r in meta.items()}
    gen={r['source_id']:r['method'] for r in meta.values() if r['visual_fake']=='1'}
    main=[k for k in ids if all(v[k] is not None for n,v in methods.items() if not n.endswith('_rolling'))]
    stats,details=[],[]
    for name,v in methods.items():
        thresholds={f:outer(meta,v,f) if name in ('B1','B2','av_cost') else (0. if name=='B3' else .5) for f in {r['fold'] for r in meta.values()}}
        pred={}
        for k in ids:
            f=meta[k]['fold']
            t=thresholds[f]
            pred[k]=int(v[k]>=t) if v[k] is not None and t is not None else None
            details.append([name,k,f,y[k],v[k],t,pred[k]])
        for scope,keys in [('available',[k for k in ids if v[k] is not None]),('common',common),('main',main if not name.endswith('_rolling') else [])]+[(g,[k for k in main if gen[meta[k]['source_id']]==g]) for g in sorted(set(gen.values()))]:
            if not keys or any(v[k] is None for k in keys):
                continue
            truth=[y[k] for k in keys]
            auc=roc_auc_score(truth,[v[k] for k in keys]) if len(set(truth))==2 else None
            p=[pred[k] for k in keys]
            row=metrics(truth,p) if keys and None not in p else [None]*7
            acc=(row[0]+row[3])/len(keys) if row[0] is not None else None
            stats.append([name,scope,len(keys),auc,acc,*row])
    out.mkdir(parents=True)
    write(out/'metrics.csv','method scope clips auc accuracy tn fp fn tp precision recall f1'.split(),stats)
    write(out/'decisions.csv','method clip_id fold visual_fake score threshold prediction'.split(),details)
    print('common',len(common),'of',len(ids))
    from .experiment_plot import plot
    plot(out,stats,methods,main,y)
    write(out/'errors.csv','clip_id fold visual_fake score threshold prediction'.split(),[r[1:] for r in details if r[0]=='weighted' and r[-1] is not None and r[-1]!=r[3]])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['archive','manifest','source','out']:
        p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
