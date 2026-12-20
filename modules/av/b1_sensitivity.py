"""Run from repository root with python -m modules.av.b1_sensitivity."""
import argparse
from pathlib import Path
import csv
from .baselines import compare, b1


def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def evaluate(root, mode):
    base=root/'phonemes'/mode
    output=[]
    for clip in ['original','fake']:
        frames=[(int(r['time_ms']),float(r['mar']) if r['mar'] else None)
                for r in load(root/(clip+'_mar.csv'))]
        events=[(int(r['time_ms']),r['phoneme']) for r in load(base/'events'/(clip+'.csv'))]
        for radius in [80,100,120,140,160,180,200]:
            matches=compare(frames,events,.05,radius)
            valid=[m for m in matches if m[4] is not None]
            value=b1(matches)
            output.append([clip,radius,.05,len(events),len(valid),sum(m[4] for m in valid),value])
            print(clip, radius, 'ms',len(valid),'measured', 'B1',f'{value:.4f}' if value is not None else 'NA')
    with (base/'sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['clip','radius_ms','mar_threshold','events','measured','mismatches','score'])
        w.writerows(output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('outputs/pilot29'))
    p.add_argument('--mode',choices=['auto','reviewed'],default='auto')
    args=p.parse_args()
    evaluate(args.root,args.mode)
