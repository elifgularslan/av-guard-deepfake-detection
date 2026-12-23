"""Run from AV-Guard project root. Original media and model stay local."""
import sys
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path.cwd()
if not (ROOT / "modules/av/run.py").is_file():
    sys.exit("Open PowerShell in av-scam-detection first.")
sys.path.insert(0, str(ROOT))
from audit import probe
from modules.av.run import extract, save

MEDIA = ROOT / 'data/pilot29'
MODEL = ROOT / 'local/face_landmarker.task'
OUT = ROOT / 'outputs/pilot29'


def mask_intervals(path, fake):
    w,h,t,_ = probe(path)
    fw,fh,ft,_ = probe(fake)
    if (w,h)!=(fw,fh) or len(t)!=len(ft) or np.max(np.abs(t-ft))>.002:
        raise ValueError("Mask and fake size or relative timestamps differ.")
    active = []
    cmd = ['ffmpeg','-v','error','-xerror','-noautorotate','-i',str(path),
           '-map','0:v:0','-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for i in range(len(t)-1):
                buf = proc.stdout.read(w*h)
                if len(buf)!=w*h:
                    raise ValueError('Short mask frame')
                pixels = np.frombuffer(buf,np.uint8)
                count = np.count_nonzero(pixels)
                if count!=np.count_nonzero(pixels==255):
                    raise ValueError('Non-binary mask')
                active.append(count>0)
            if proc.stdout.read(1) or proc.wait():
                raise ValueError('Mask decoding error')
        finally:
            if proc.poll() is None:
                proc.kill()
    transitions = np.flatnonzero(np.diff(np.array([0,*active,0],dtype=int)))
    return [(float(t[i]),float(t[j])) for i,j in transitions.reshape(-1,2)]


def plot(series, spans, dest):
    seconds = sum(b-a for a,b in spans)
    fig,axes=plt.subplots(2,1,figsize=(12,6.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.97,bottom=.18,top=.80,hspace=.42)
    fig.text(.09,.925,'Video 29   /   Dudak açıklığı',fontsize=21,weight='bold',color='#15364c')
    fig.text(.09,.864,f'Gölge, değiştirilmiş videonun maskesinde etkin olan {seconds:.2f} saniyeyi gösterir.',fontsize=11)
    for ax,(label,t,y),color in zip(axes, series, ['#006b77','#97432a']):
        ax.set_title(label,loc='left',weight='bold',color=color)
        ax.set_title(f'Geçerli ölçüm  {np.isfinite(y).sum()} / {len(y)}',loc='right',fontsize=10)
        ax.plot(t,y,color=color,lw=1.5)
        ax.set_ylabel('MAR')
        ax.grid(axis='y',color='#e2ebee')
        ax.spines[['top','right','left']].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylim(bottom=0)
    for a,b in spans:
        axes[1].axvspan(a,b,color='#f8cf71',alpha=.47,lw=0)
    axes[-1].set_xlabel('Kendi ilk görüntü karesinden itibaren süre (s)')
    axes[-1].set_xlim(left=0)
    fig.text(.09,.038,'Boşluklar eksik ölçümdür. Kayıtların içerik hizası doğrulanmadı. MAR tek başına sahtecilik kararı vermez.',fontsize=10)
    fig.savefig(dest,dpi=170)
    plt.close(fig)


def main():
    for path in (MEDIA/'original.mp4',MEDIA/'fake.mp4',MEDIA/'mask.avi',MODEL):
        if not path.is_file():
            raise FileNotFoundError(path)
    series,summary=[],[]
    for name,label in [('original','Orijinal'),('fake','Değiştirilmiş')]:
        video=MEDIA/(name+'.mp4')
        w,h,t,audio=probe(video)
        times=[round(s*1000) for s in t[:-1]]
        if not audio or np.any(np.diff(times)<=0):
            raise ValueError('Missing audio or non-increasing timestamps')
        print(f'{name}: {len(times)} frames, {t[-1]:.3f} s. Extracting landmarks...',flush=True)
        frames=extract(video,MODEL,w,h,times)
        save(OUT/(name+'_mar.csv'),['time_ms','mar'],frames)
        y=np.array([v for _,v in frames],dtype=float)
        valid=np.isfinite(y)
        n=int(valid.sum())
        if not n:
            raise ValueError(f'{name}: no usable single-face measurements')
        print(f'{name}: {n}/{len(y)} valid ({valid.mean():.1%}), median MAR {np.nanmedian(y):.4f}')
        summary.append([name,len(y),n,round(valid.mean(),5),round(t[-1],6),round(np.nanmedian(y),6)])
        series.append((label,t[:-1],y))
    spans=mask_intervals(MEDIA/'mask.avi',MEDIA/'fake.mp4')
    save(OUT/'mask_intervals.csv',['start_s','end_s_exclusive'],spans)
    save(OUT/'summary.csv',['clip','frames','valid_frames','coverage','duration_s','median_mar'],summary)
    plot(series,spans,OUT/'mar_comparison.png')
    print(f'Mask active: {sum(b-a for a,b in spans):.3f} s in {len(spans)} intervals')
    print(OUT/'mar_comparison.png')


if __name__=='__main__':
    main()
