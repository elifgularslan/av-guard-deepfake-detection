"""Review split only. Fixed-score baselines use outer-training thresholds."""
import argparse
import math
import csv
from pathlib import Path
from .prepare import index,split,write

FIXED=('B1','B2','av_cost')
VARIANTS=('weighted','equal','without_av','without_audio','without_eyes')

def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def scores(rows,meta):
    out={}
    for row in rows:
        k=row['clip_id']
        if k not in meta or k in out or meta[k]['fold']!=row['fold']:
            raise ValueError('Unexpected clip, duplicate or wrong fold: '+k)
        if row['available']=='0' and not row['score'].strip():
            out[k]=None
        elif row['available']=='1' and math.isfinite(float(row['score'])):
            out[k]=float(row['score'])
        else:
            raise ValueError('Bad availability or score: '+k)
    if set(out)!=set(meta):
        raise ValueError('Missing clips. Mark unavailable rows explicitly.')
    return out

def ratio(a,b):
    return a/b if b else None

def metrics(y,p):
    tn,fp,fn,tp=[sum(2*a+b==i for a,b in zip(y,p,strict=True)) for i in range(4)]
    return [tn,fp,fn,tp,ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn)]

def cutoff(y,s):
    if set(y)!={0,1}:
        return None
    # Deterministic tie rule, larger threshold wins.
    def key(t):
        return (metrics(y,[int(x>=t) for x in s])[-1],t)
    return max(set(s),key=key)

def outer(meta,values,fold):
    ids=[k for k,r in meta.items() if r['fold']!=fold and values[k] is not None]
    return cutoff([int(meta[k]['visual_fake']) for k in ids],[values[k] for k in ids])

def run(root,manifest,out,b3=False,fusion=False,thresholds=None):
    from sklearn.metrics import roc_auc_score,roc_curve
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta=index(manifest.read_text(encoding='utf-8-sig'))
    split(meta)
    methods={n:scores(load(root/('scores' if n=='av_cost' else 'baselines')/(n+'.csv')),meta) for n in FIXED}
    if b3:
        methods['B3']=scores(load(root/'baselines/B3.csv'),meta)
    if fusion:
        data=load(root/'fusion_review.csv')
        if {r['variant'] for r in data}!=set(VARIANTS):
            raise ValueError('Unexpected fusion variants')
        for n in VARIANTS:
            methods[n]=scores([r for r in data if r['variant']==n],meta)
    folds=sorted({r['fold'] for r in meta.values()})
    cuts={(n,f):outer(meta,methods[n],f) for n in FIXED for f in folds}
    if thresholds:
        for r in load(thresholds):
            key=r['method'],r['fold']
            if key in cuts or key[0] not in methods or key[1] not in folds or not math.isfinite(float(r['threshold'])):
                raise ValueError('Invalid or duplicate external threshold')
            cuts[key]=float(r['threshold'])
    preds=[]
    stats=[]
    fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
    ax.plot([0,1],[0,1],'--',color='0.7',label='Chance')
    common={k for k in meta if all(v[k] is not None for v in methods.values())}
    for n,vals in methods.items():
        pred={}
        for k,r in sorted(meta.items()):
            f=r['fold']
            t=cuts.get((n,f))
            pred[k]=None if t is None or vals[k] is None else int(vals[k]>=t)
            preds.append([n,k,f,r['visual_fake'],vals[k],t,pred[k]])
        for scope,ids in [('available',set(meta)),('common',common)]:
            keys=sorted(k for k in ids if vals[k] is not None)
            y=[int(meta[k]['visual_fake']) for k in keys]
            s=[vals[k] for k in keys]
            auc=None
            if len(set(y))==2:
                auc=roc_auc_score(y,s)
                if scope=='common':
                    x,z,_=roc_curve(y,s)
                    ax.plot(x,z,label=f'{n}  {auc:.3f}',lw=2)
            decisions=[pred[k] for k in keys]
            ok=bool(keys) and None not in decisions and len(set(y))==2
            stats.append([n,scope,len(keys),len(keys)/len(meta),auc,*(metrics(y,decisions) if ok else [None]*7)])
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'AV-Guard  |  Exploratory ROC  |  {len(common)} common clips')
    ax.legend(loc='lower right',fontsize=9)
    ax.grid(alpha=.15)
    out.mkdir(parents=True,exist_ok=False)
    fig.savefig(out/'roc.png',dpi=160)
    plt.close(fig)
    matrices=[r for r in stats if r[1]=='common' and r[5] is not None]
    if matrices:
        fig,axes=plt.subplots((len(matrices)+2)//3,3,squeeze=False,figsize=(10,3.4*((len(matrices)+2)//3)),layout='constrained')
        for ax in axes.flat:
            ax.set_visible(False)
        for ax,row in zip(axes.flat,matrices):
            ax.set_visible(True)
            tn,fp,fn,tp=row[5:9]
            ax.imshow([[tn,fp],[fn,tp]],cmap='Blues',vmin=0,vmax=max(1,tn+fp,fn+tp))
            for j,value in enumerate((tn,fp,fn,tp)):
                ax.text(j%2,j//2,str(value),ha='center',va='center',fontsize=16,color='white' if value>.55*max(tn+fp,fn+tp) else '#102638')
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Original','Edited'],yticklabels=['Original','Edited'],xlabel='Predicted',ylabel='Actual',title=row[0])
        fig.savefig(out/'confusion.png',dpi=150)
        plt.close(fig)
    write(out/'metrics.csv','method scope clips coverage roc_auc tn fp fn tp precision recall f1'.split(),stats)
    write(out/'decisions.csv','method clip_id fold visual_fake score threshold prediction'.split(),preds)
    write(out/'thresholds.csv',['method','fold','threshold'],[(*k,v) for k,v in sorted(cuts.items())])
    print('Provisional visual labels | common clips',len(common),'|',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','manifest','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--b3',action='store_true')
    p.add_argument('--fusion',action='store_true')
    p.add_argument('--thresholds',type=Path)
    run(**vars(p.parse_args()))
