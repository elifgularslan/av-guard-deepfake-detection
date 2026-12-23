"""Charts for the 52-clip review and matched-window ablation."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
import numpy as np

def plot(out,stats,methods,main,y):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#142e42','axes.labelcolor':'#142e42'})
    labels={'B1':'B1 · Fonem','B2':'B2 · SyncNet','B3':'B3 · LFCC-GMM','weighted':'Kalite ağırlıklı','equal':'Eşit ağırlıklı',
            'without_av':'Ses + göz','without_eyes':'Ses + AV','without_audio':'AV + göz','eyes_rolling':'Göz','audio_rolling':'Ses','av_rolling':'AV'}
    d={(r[0],r[1]):r for r in stats}
    fig,(ax,cm)=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[1.5,1]})
    fig.subplots_adjust(left=.09,right=.97,bottom=.21,top=.80,wspace=.36)
    fig.text(.045,.90,f'AV-Guard   /   {len(main)} klipte görsel değişiklik tespiti',size=19,weight='bold')
    ax.plot([0,1],[0,1],ls='--',color='#a2aeb8')
    for n,c in zip(['B1','B2','B3','weighted'],['#748196','#447bca','#c16622','#00796d']):
        x,z,_=roc_curve([y[k] for k in main],[methods[n][k] for k in main])
        ax.plot(x,z,label=f"{labels[n]}   {d[n,'main'][3]:.3f}",color=c,lw=2.5)
    ax.legend(loc='lower right',frameon=False,fontsize=10)
    ax.set(xlabel='Yanlış pozitif oranı',ylabel='Doğru pozitif oranı',title='ROC eğrileri ve AUC')
    a=np.array(d['weighted','main'][5:9]).reshape(2,2)
    cm.imshow(a,cmap='GnBu',vmin=0,vmax=max(1,a.max()))
    for (i,j),v in np.ndenumerate(a):
        cm.text(j,i,str(v),ha='center',va='center',fontsize=26,weight='bold',color='white' if v>a.max()*.6 else '#14364b')
    lab=['Orijinal','Değiştirilmiş']
    cm.set(xticks=[0,1],yticks=[0,1],xticklabels=lab,yticklabels=lab,xlabel='Tahmin',ylabel='Gerçek',title='Üçlü füzyon · Eşik 0,50')
    fig.text(.045,.045,'Video29 pilotu hariç. Ses etiketleri dalga biçimi değişimine dayanır. Klonlama yöntemi doğrulanmamıştır.',fontsize=10)
    fig.savefig(out/'comparison.png',dpi=180)
    plt.close(fig)
    order=['weighted','equal','without_av','without_eyes','without_audio','audio_rolling','eyes_rolling','av_rolling']
    fig,ax=plt.subplots(figsize=(10,5.8))
    fig.subplots_adjust(left=.22,right=.95,bottom=.2,top=.81)
    fig.text(.04,.91,'Hangi dallar birlikte daha iyi sıralıyor?',size=19,weight='bold')
    fig.text(.04,.85,f"{d['weighted','common'][2]} ortak klip   /   Her yöntemde aynı zaman toplama kuralı",size=12)
    vals=[d[n,'common'][3] for n in order]
    ax.barh(range(8),vals,color=['#00796d']+['#447bca']*4+['#748196']*3,height=.60)
    ax.axvline(.5,ls='--',color='#29364a')
    for i,v in enumerate(vals):ax.text(v+.01,i,f'{v:.3f}',va='center')
    ax.set(yticks=range(8),yticklabels=[labels[n] for n in order],xlim=(0,1.03),xlabel='ROC-AUC')
    ax.invert_yaxis()
    fig.text(.04,.04,'AV, ses ve dudak uyumu puanıdır. Kesikli çizgi rastgele sıralama düzeyini gösterir.',size=10)
    fig.savefig(out/'ablation.png',dpi=180)
    plt.close(fig)
