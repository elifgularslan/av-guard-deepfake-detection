"""Paired Pilot 29 diagnostic, not a detector. Run after pilot29.py.
Positive lag d compares edited(t) with source(t+d). Requires zero stream origins.
Dependencies: NumPy, Matplotlib. No audio samples exported.
"""
import csv
import sys
import wave
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS=16000

def wav(path):
    with wave.open(str(path),'rb') as f:
        if f.getparams()[:3]!=(1,2,FS) or f.getcomptype()!='NONE':
            raise ValueError('Expected mono 16-bit PCM at 16 kHz')
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768

def search(a,b,start,end,limit=250):
    """Pearson r for complete overlap only, FFT numerator and moving variance."""
    i,j=round(start*FS),round(end*FS)
    pad=round(limit*FS/1000)
    lo=max(0,i-pad)
    z=a[lo:j+pad]
    y=b[i:j]
    n=j-i
    if n<=1 or len(y)!=n or len(z)<n:
        raise ValueError('Invalid region')
    y=y-y.mean()
    size=1<<(len(z)+n-2).bit_length()
    numer=np.fft.irfft(np.fft.rfft(z,size)*np.fft.rfft(y[::-1],size),size)[n-1:len(z)]
    def rolling(v):
        c=np.r_[0.,v.cumsum()]
        return c[n:]-c[:-n]
    denom=np.sqrt(np.maximum(rolling(z*z)-rolling(z)**2/n,0)*np.sum(y*y))
    r=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>1e-10)
    if not np.isfinite(r).any():
        raise ValueError('No usable audio variation')
    k=int(np.nanargmax(r))
    return (k+lo-i)*1000/FS,float(r[k])

def audio_r(a,b,start,end,d):
    i,j=round(start*FS),round(end*FS)
    lag=round(d*FS/1000)
    if i+lag<0 or j+lag>len(a) or j>len(b):
        raise ValueError('Lag outside recording')
    return float(np.corrcoef(a[i+lag:j+lag],b[i:j])[0,1])

def main(root):
    a,b=[wav(root/'audio'/f'{n}.wav') for n in ('original','fake')]
    (x,u),(t,v)=[np.loadtxt(root/f'{n}_mar.csv',delimiter=',',skiprows=1).T for n in ('original','fake')]
    if any(not np.isfinite(y).all() for y in [x,u,t,v]) or any(np.any(np.diff(y)<=0) for y in (x,t)):
        raise ValueError('Expected complete ordered measurements for Pilot 29')
    spans=np.loadtxt(root/'mask_intervals.csv',delimiter=',',skiprows=1,ndmin=2)
    if not np.allclose([spans[0,0],spans[-1,1]],[3.,9.875]):
        raise ValueError('Unexpected mask boundaries')
    def mar(start,end,lag):
        select=(t>=start*1000)&(t<end*1000)
        y=np.interp(t[select]+lag,x,u,left=np.nan,right=np.nan)
        if not np.isfinite(y).all():
            raise ValueError('Visual lag outside recording')
        return float(np.mean(abs(v[select]-y))),float(np.corrcoef(v[select],y)[0,1])
    def fit(start,end):
        return min(range(-250,251),key=lambda d:mar(start,end,d)[0])
    dv=fit(10,15)
    da,_=search(a,b,10,15)
    out=root/'audio_check'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,l,h in [('before',.25,3),('edit_span',3,9.875),('fit',10,15),('holdout',15,20.5)]:
        if name=='holdout':
            aud,vis=da,dv
        else:
            aud=search(a,b,l,h)[0]
            vis=fit(l,h)
        r=audio_r(a,b,l,h,aud)
        usable=name!='edit_span'
        rows.append([name,l,h,audio_r(a,b,l,h,0),r,aud if usable else '',
                     vis if usable else '',vis-aud if usable else '',
                     mar(l,h,vis)[1] if usable else ''])
        print(name,'audio r',round(r,5),'audio / video / relative ms',rows[-1][5:8])
    with (out/'timing.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['region','start_s','end_s','audio_r_zero','audio_r_fit_or_fixed',
                    'audio_lag_ms','visual_lag_ms','relative_video_lead_ms','visual_r'])
        w.writerows(rows)
    windows=[search(a,b,i,i+1) for i in range(20)]
    with (out/'per_second.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['start_s','peak_audio_r','lag_ms_if_r_ge_0.9'])
        for i,(lag,r) in enumerate(windows):
            w.writerow([i,r,lag if r>=.9 else ''])
    ink='#173248'
    fig,(top,bot)=plt.subplots(2,1,figsize=(11,6.5),gridspec_kw={'height_ratios':[1.2,1]})
    fig.subplots_adjust(top=.79,bottom=.15,left=.1,right=.95,hspace=.75)
    fig.text(.065,.925,'Video 29  /  Ses ve dudak hareketlerinin zamanlaması',weight='bold',fontsize=18,color=ink)
    fig.text(.065,.868,'Orijinal ve değiştirilmiş kayıtlar karşılaştırıldı. Sarı alanlar etkin maske sürelerini gösterir.',fontsize=11)
    for l,h in spans:
        top.axvspan(l,h,color='#ffdf8d',alpha=.6)
    top.bar(np.arange(20)+.5,[r for d,r in windows],width=.76,color='#00796e')
    top.set(xticks=range(0,21,2),xlim=(0,20.5),ylim=(0,1.06),ylabel='En yüksek r',xlabel='Değiştirilmiş kaydın zamanı (s)')
    top.set_title('Ses dalgalarının benzerliği  ·  1 saniyelik tam pencereler, ±250 ms arama',loc='left',fontsize=11,weight='bold')
    bot.set_title('10–15 s aralığında tahmin edilen zaman farkı  ·  15–20,5 s aralığında sınandı',loc='left',fontsize=11,weight='bold')
    bot.barh([1,0],[dv,da],color=['#a94327','#00796e'],height=.48)
    bot.axvline(0,color=ink,lw=1)
    bot.set(yticks=[1,0],yticklabels=['Görüntü','Ses'],xlim=(-100,210),ylim=(-.6,1.6),xlabel='Orijinaldeki eşleşme zamanı − değiştirilmiş kayıttaki zaman (ms)')
    for y,d in [(1,dv),(0,da)]:
        bot.text(d+(5 if d>=0 else -5),y,f'{d:+g} ms',ha='left' if d>=0 else 'right',va='center',weight='bold')
    for ax in [top,bot]:
        ax.spines[['top','left','right']].set_visible(False)
    fig.text(.065,.035,'İşaretler iki kayıt arasındaki yönü gösterir. Zayıf ses eşleşmesinde gecikme yorumlanmaz.',fontsize=10,color=ink)
    fig.savefig(out/'timing.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/pilot29'))
