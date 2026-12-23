"""Paired audio diagnostic and error audit for the frozen V6 predictions."""
import argparse
import csv
import tempfile
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from contract import grid, read_branch
from .prepare import index, split, write
from .experiment import read_audio


def regions(starts, data, a, b, margin=250):
    inside, outside = [], []
    for t, (s, q) in zip(starts, data, strict=True):
        if q <= 0:
            continue
        if t >= a + margin and t + 2000 <= b - margin:
            inside.append(s)
        elif t + 2000 <= a - margin or t >= b + margin:
            outside.append(s)
    return inside, outside


def errors(rows, meta):
    seen, result = set(), []
    for r in rows:
        if r['method'] != 'weighted':
            continue
        k = r['clip_id']
        y, s = int(r['visual_fake']), float(r['score'])
        if (k in seen or r['fold'] != meta[k]['fold'] or str(y) != meta[k]['visual_fake']
                or not 0 <= s <= 1 or float(r['threshold']) != .5
                or int(r['prediction']) != int(s >= .5)):
            raise ValueError('Inconsistent prediction ' + k)
        seen.add(k)
        if y != int(s >= .5):
            result.append((k, 'FN' if y else 'FP', s, s - .5, r['fold']))
    if seen != set(meta):
        raise ValueError('Missing predictions')
    return sorted(result)


def chart(out, pairs, misses):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(13, 6.6))
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.97, top=.79, bottom=.19, wspace=.28)
    fig.text(.04,.92,'AV-Guard   /   Ses değişimi ve füzyon hataları',fontsize=20,weight='bold',color='#17334a')
    for ax, rows, title in [(left,pairs,'12 Wav2Lip klibinde ortalama ses skoru'),
                             (right,misses,'Üçlü füzyonun hatalı kararları')]:
        ax.set_title(title, loc='left', pad=16, weight='bold')
        ax.set_yticks(range(len(rows)),[r[0] for r in rows])
        ax.set_xlim(-.035,1.04)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    for i, (_,_,_,x,y) in enumerate(pairs):
        left.plot([x,y],[i,i],color='#acbbca',lw=2)
        left.scatter(y,i,s=88,facecolors='white',edgecolor='#aa4524',lw=2,zorder=3,label='Aralık dışı' if not i else None)
        left.scatter(x,i,s=34,color='#007670',zorder=4,label='Aralık içi' if not i else None)
    left.legend(loc='upper center',bbox_to_anchor=(.5,-.08),frameon=False,ncol=2)
    right.axvline(.5,color='#455663',ls='--')
    for i, (_,kind,s,_,_) in enumerate(misses):
        right.barh(i,s,height=.56,color='#aa4524' if kind=='FP' else '#236694')
        right.text(s+.012,i,f'{s:.3f}',va='center',fontsize=10)
    right.set_yticks(range(len(misses)),[r[0]+'  '+r[1] for r in misses])
    right.set_xlabel('Karar eşiği 0,50',labelpad=10)
    fig.text(.04,.035,'Ses aralıkları dalga biçimi karşılaştırmasına dayanır.   •   FP = yanlış alarm      FN = kaçırılan değişiklik',fontsize=11)
    fig.savefig(out/'audit52.png',dpi=150)


def run(manifest, archive, decisions, out):
    meta = index(manifest.read_text(encoding='utf-8-sig'))
    split(meta)
    with decisions.open(encoding='utf-8-sig',newline='') as f:
        misses = errors(csv.DictReader(f),meta)
    pairs = []
    with tempfile.TemporaryDirectory() as folder, ZipFile(archive) as z:
        root = Path(folder)
        read_audio(archive,meta,root)
        intervals = index(z.read('audio_intervals_52.csv').decode('utf-8-sig'))
        for k,r in sorted(meta.items()):
            ts = grid(int(r['duration_ms']))
            data = read_branch(root/('fold_'+r['fold'])/'audio'/(k+'.csv'),k,ts)
            if r['method'] != 'Wav2Lip':
                continue
            iv = intervals[k]
            x,y = regions(ts,data,int(iv['audio_start_ms']),int(iv['audio_end_ms']))
            if not x or not y:
                raise ValueError('No paired evidence for '+k)
            pairs.append((k,len(x),len(y),mean(x),mean(y)))
    if len(pairs) != 12:
        raise ValueError('Expected 12 Wav2Lip edits')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'intervals.csv',['clip_id','n_in','n_out','mean_in','mean_out'],pairs)
    write(out/'errors.csv',['clip_id','type','score','score_minus_threshold','fold'],misses)
    counts = []
    for field in ('source_id','person_id','group_id','audio_source_id'):
        vals = [r[field].strip().casefold() for r in meta.values()]
        counts.append((field,len(set(vals)-{''}),vals.count(''),'unverified' if not any(vals) else 'no overlap among known IDs'))
    write(out/'groups.csv',['field','distinct_known','missing','check'],counts)
    chart(out,pairs,misses)
    print('Errors',len(misses),'higher inside',sum(x>y for *_,x,y in pairs),'/',len(pairs))
    print('Mean inside / outside',mean(r[3] for r in pairs),mean(r[4] for r in pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('manifest','archive','decisions','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
