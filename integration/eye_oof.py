"""Exploratory blink-only predictions for unseen source groups."""
import argparse,csv,io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,confusion_matrix
from .prepare import index,split,write
from contract import grid,read_branch,HEADER

def keyed(text):
    out={}
    for r in csv.DictReader(io.StringIO(text)):
        k=(r['clip_id'],int(r['start_ms']))
        if k in out:
            raise ValueError('Duplicate eye window')
        out[k]=r
    return out

def extract(archive,rows):
    with ZipFile(archive) as z:
        a,b=[keyed(z.read(n+'.csv').decode('utf-8-sig')) for n in ('windows','coverage')]
    if a.keys()!=b.keys():
        raise ValueError('Eye windows differ')
    expected={(k,s) for k,r in rows.items() for s in grid(int(r['duration_ms']))}
    if expected!={key for key in a if key[0] in rows}:
        raise ValueError('Incorrect grid')
    items=[]
    for k,s in sorted(expected):
        x,y=a[k,s],b[k,s]
        if any(x[n]!=y[n] for n in ('blink_onsets','mean_blink_ms')):
            raise ValueError((k,s))
        n=int(x['blink_onsets'])
        q=float(y['blink_coverage'])
        d=float(x['mean_blink_ms']) if x['mean_blink_ms'] else np.nan
        if n<0 or not 0<=q<=1 or (n and not 0<d<2000) or abs(float(x['visible_fraction'])-q)>1e-5:
            raise ValueError((k,s))
        items.append((k,s,n,d if n else np.nan,q))
    return items

def predict(features,labels,ids,quality,train,test):
    if set(ids[train]) & set(ids[test]):
        raise ValueError('Clip leakage')
    x=features.copy()
    med=np.nanmedian(x[train,1])
    if not np.isfinite(med):
        raise ValueError('Missing training durations')
    x[np.isnan(x[:,1]),1]=med
    # Give each clip unit total weight. Never learn from quality or identity.
    weights=quality[train].copy()
    for k in set(ids[train]):
        ix=ids[train]==k
        weights[ix]/=weights[ix].sum()
    scale=StandardScaler().fit(x[train],sample_weight=weights)
    model=LogisticRegression(max_iter=1000,solver='lbfgs')
    model.fit(scale.transform(x[train]),labels[train],sample_weight=weights)
    return model.predict_proba(scale.transform(x[test]))[:,1]

def run(archive,manifest,out):
    rows=index(manifest.read_text(encoding='utf-8-sig'))
    split(rows)
    items=extract(archive,rows)
    ids=np.array([r[0] for r in items])
    x=np.array([r[2:4] for r in items],float)
    q=np.array([r[4] for r in items])
    fold=np.array([rows[k]['fold'] for k in ids])
    y=np.array([int(rows[k]['visual_fake']) for k in ids])
    scores=np.zeros(len(items))
    for f in sorted(set(fold)):
        train=(fold!=f)&(q>0)
        test=(fold==f)&(q>0)
        if test.any():
            scores[test]=predict(x,y,ids,q,train,test)
    out.mkdir(exist_ok=False,parents=True)
    clips=[]
    for k,r in sorted(rows.items()):
        i=np.flatnonzero(ids==k)
        dst=out/('fold_'+r['fold'])/'eyes'/(k+'.csv')
        write(dst,HEADER,[(k,items[j][1],scores[j],q[j]) for j in i])
        read_branch(dst,k,grid(int(r['duration_ms'])))
        v=np.average(scores[i],weights=q[i]) if q[i].sum()>0 else None
        clips.append([k,r['fold'],v,int(v is not None)])
    write(out/'scores/eyes.csv',['clip_id','fold','score','available'],clips)
    truth=[int(rows[k]['visual_fake']) for k,_,_,ok in clips if ok]
    values=[v for _,_,v,ok in clips if ok]
    cm=confusion_matrix(truth,np.array(values)>=.5,labels=[0,1]).ravel()
    auc=roc_auc_score(truth,values) if len(set(truth))==2 else None
    write(out/'eyes_metrics.csv','scored windows usable auc threshold tn fp fn tp'.split(),
          [[len(values),len(items),int((q>0).sum()),auc,.5,*cm]])
    print('Eyes only',len(values),'clips',len(items),'windows | AUC',auc,'| TN FP FN TP',cm)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('archive','manifest','out'):
        p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
