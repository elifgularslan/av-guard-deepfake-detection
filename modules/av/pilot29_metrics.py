"""Paired, descriptive Video 29 analysis. Run after modules.av.pilot29.
python -m modules.av.pilot29_metrics  (or pass the folder containing four CSVs)
The annotated mask is used for evaluation only. No audio or classification.
"""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(path,header,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def main(root):
    def load(name):
        return np.loadtxt(root/(name+'.csv'),delimiter=',',skiprows=1,ndmin=2)
    x,a=load('original_mar').T
    t,b=load('fake_mar').T
    spans=load('mask_intervals')
    with (root/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
        meta={r['clip']:r for r in csv.DictReader(f)}
    for label,ts,v,fps in [('original',x,a,30),('fake',t,b,24)]:
        r=meta[label]
        if not (np.isfinite(v).all() and len(v)==int(r['frames'])==int(r['valid_frames'])
                and abs(np.median(v)-float(r['median_mar']))<1e-6
                and abs(float(r['duration_s'])-len(ts)/fps)<.001
                and max(abs(ts-1000*np.arange(len(ts))/fps))<=.501):
            raise ValueError('Expected full coverage and constant frame rate for Video 29')
    # Rounded timestamps can straddle mask boundaries. Verify 24 fps then use frame indices.
    on=np.zeros(len(t),bool)
    for start,end in spans:
        i,j=np.rint([start*24,end*24]).astype(int)
        if not (0<=i<j<=len(t)) or on[i:j].any() or max(abs(i/24-start),abs(j/24-end))>.00001:
            raise ValueError('Invalid interval')
        on[i:j]=True
    first,last=np.flatnonzero(on)[[0,-1]]
    pre=np.arange(len(t))<first
    post=np.arange(len(t))>last
    gap=~(pre|post|on)
    fit=post&(t>=10000)&(t<15000)
    hold=post&(t>=15000)
    def reference(ms):
        return np.interp(t+ms,x,a,left=np.nan,right=np.nan)
    def metrics(g,ref):
        u,v=ref[g],b[g]
        if not np.isfinite(u).all(): raise ValueError('Out of range')
        return np.mean(abs(u-v)),np.corrcoef(u,v)[0,1]
    # Fixed valid samples for the entire lag search. No DTW or mask-based retiming.
    offsets=np.arange(-250,251)
    def sweep(g):
        use=g&(t>=x[0]+250)&(t<=x[-1]-250)
        errors=np.array([metrics(use,reference(d))[0] for d in offsets])
        return int(offsets[errors.argmin()]),errors
    d0,e0=sweep(pre)
    d1,e1=sweep(fit)
    raw=reference(0)
    rows=[]
    for name,g,d in [('mask_on',on,0),('mask_off',~on,0),('before',pre,0),
                     ('after',post,0),('fit_10_15',fit,0),('fit_10_15',fit,d1),
                     ('holdout_15_end',hold,0),('holdout_15_end',hold,d1),
                     ('after',post,d1)]:
        ref=reference(d)
        mae,corr=metrics(g,ref)
        u,v=ref[g],b[g]
        row=[name,d,int(g.sum()),g.sum()/24,mae,corr,u.mean(),v.mean(),u.std(),v.std(),
             (u<=.05).mean(),(v<=.05).mean()]
        rows.append(row)
        print(name,d,'ms',g.sum(),'MAE %.5f r %.5f'%(mae,corr))
    print('Pre-fit, post-fit offsets (ms):',d0,d1,'| internal gap frames:',gap.sum())
    out=root/'metrics'
    out.mkdir(exist_ok=True)
    save(out/'comparison.csv',['segment','original_offset_ms','n_fake','seconds','mae','pearson_r',
         'mean_original','mean_fake','sd_original','sd_fake','closed_original_le_005','closed_fake_le_005'],rows)
    save(out/'offsets.csv',['original_offset_ms','mae_pre_trimmed','mae_fit_10_15'],zip(offsets,e0,e1))
    # Derivatives are computed on the shared 24 Hz grid. Never differentiate across a mask edge.
    motion=[]
    for name,g,d in [('before',pre,0),('mask_on',on,0),('after',post,0),('after',post,d1)]:
        for label,y in [('original',reference(d)),('fake',b)]:
            ok=g[1:]&g[:-1]
            speed=np.abs(np.diff(y)*24)[ok]
            acc=np.abs(np.diff(y,2)*24**2)[ok[:-1]&ok[1:]]
            motion.append([name,d,label,len(speed),speed.mean(),len(acc),acc.mean()])
    save(out/'motion.csv',['segment','offset_ms','clip','n_speed','mean_abs_speed_per_s','n_acc','mean_abs_acc_per_s2'],motion)
    ink='#173248';teal='#00776d';red='#a94327'
    fig,axs=plt.subplots(3,1,figsize=(11,8.5),gridspec_kw={'height_ratios':[1,1,1.15]})
    fig.subplots_adjust(left=.105,right=.95,top=.83,bottom=.135,hspace=.88)
    fig.text(.067,.933,'Video 29  /  Dudak hareketlerinde zaman kayması',size=20,weight='bold',color=ink)
    fig.text(.067,.884,'Orijinal',color=teal,weight='bold',size=12)
    fig.text(.19,.884,'Değiştirilmiş',color=red,weight='bold',size=12)
    fig.text(.38,.884,'Karşılaştırma aralığı 16–19 s   •   Kayma tahmini 10–15 s',color=ink,size=11)
    for ax,d,title in zip(axs[:2],[0,d1],['Aynı zaman damgasında',f'Orijinalden {d1} ms sonraki değerle']):
        use=(t>=16000)&(t<=19000)
        ax.plot(t[use]/1000,reference(d)[use],color=teal,lw=2.6)
        ax.plot(t[use]/1000,b[use],color=red,lw=2,linestyle='--')
        ax.set(xlim=(16,19),ylim=(0,.65),ylabel='MAR',xlabel='Değiştirilmiş videodaki zaman (s)')
        ax.set_title(title,loc='left',weight='bold',color=ink)
    ax=axs[2]
    ax.plot(offsets,e0,color=teal,lw=2,label='İlk bölüm (0,25–3 s)')
    ax.plot(offsets,e1,color=red,lw=2,label='Sonraki bölüm (10–15 s)')
    for d,e,c in [(d0,e0,teal),(d1,e1,red)]:
        ax.scatter(d,e.min(),color=c,zorder=4)
        ax.annotate(f'{d:+d} ms',(d,e.min()),xytext=(7,8),textcoords='offset points',color=c,weight='bold')
    ax.set(xlabel='Orijinal videoda aranan zaman farkı (ms)',ylabel='Ortalama mutlak hata',xlim=(-250,250),ylim=(0,.245))
    ax.legend(frameon=False,loc='upper left',ncol=2,fontsize=9)
    ax.set_title('En iyi zaman farkı bölümden bölüme değişiyor',loc='left',weight='bold',color=ink)
    for ax in axs:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.23)
    fig.text(.067,.03,'İki görüntü kaydı karşılaştırıldı. Ses–dudak gecikmesi ve sahtecilik olasılığı bu analizle ölçülmedi.',fontsize=10,color=ink)
    fig.savefig(out/'alignment.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/pilot29'))
