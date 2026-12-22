"""Route the AV54 archive by the review split. No fitting or label inference."""
import argparse
import csv
import io
import math
import tempfile
import zipfile
from pathlib import Path
from contract import grid,read_branch

PILOT={'c026','c042'}
ALL={f'c{i:03}' for i in range(1,55)}
FOLDS=set('12345')

def index(text):
    result={}
    for row in csv.DictReader(io.StringIO(text)):
        key=row['clip_id']
        if not key or key in result:
            raise ValueError(f'Duplicate or empty clip: {key}')
        result[key]=row
    return result

def split(rows):
    locks={}
    pairs={}
    if set(rows)!=ALL-PILOT or {r['fold'] for r in rows.values()}!=FOLDS:
        raise ValueError('Expected 52 non-pilot clips across folds 1 to 5')
    for key,r in rows.items():
        for field in ('source_id','person_id','group_id','relative_path','audio_source_id'):
            value=r[field].strip().replace(chr(92),'/').casefold()
            if not value:
                if field=='audio_source_id':
                    continue
                raise ValueError(f'{key}: missing {field}')
            if locks.setdefault((field,value),r['fold'])!=r['fold']:
                raise ValueError(f'{field} crosses folds at {key}')
        pairs.setdefault(r['source_id'],[]).append(r['visual_fake'])
    if any(sorted(v)!=['0','1'] for v in pairs.values()):
        raise ValueError('Expected one original and one edit per source')
    for a,b in [('c037','c017'),('c050','c034')]:
        if rows[a]['source_id']!=rows[b]['source_id']:
            raise ValueError('Recheck cross-pair '+a)

def write(path,header,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def prepare(archive,manifest,out):
    rows=index(manifest.read_text(encoding='utf-8-sig'))
    split(rows)
    if out.exists():
        raise FileExistsError('Choose a new output directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp, zipfile.ZipFile(archive) as z:
        root=Path(temp)/'results'
        if len(set(z.namelist()))!=len(z.namelist()):
            raise ValueError('Duplicate archive entries')
        def read(name):
            return z.read(name).decode('utf-8-sig')
        s,c,b=[index(read(name+'.csv')) for name in ('summary','B1_raw','B2_raw')]
        if any(set(x)!=ALL for x in [s,b,c]) or sum(int(v['windows']) for v in s.values())!=2035:
            raise ValueError('Expected AV54 archive')
        metrics={'B1':[],'B2':[],'av_cost':[]}
        coverage=[]
        for key,r in sorted(rows.items()):
            fold=r['fold']
            dst=root/('fold_'+fold)/'av'/(key+'.csv')
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_bytes(read('av/'+key+'.csv').encode())
            values=read_branch(dst,key,grid(int(r['duration_ms'])))
            n=sum(q>0 for _,q in values)
            if len(values)!=int(s[key]['windows']) or n!=int(s[key]['usable']):
                raise ValueError(f'{key}: window mismatch')
            coverage.append((key,fold,len(values),n))
            if c[key]['available']!='1' or float(c[key]['score'])!=float(s[key]['B1']):
                raise ValueError(f'{key}: B1 mismatch')
            if b[key]['boundary']!='0' or float(b[key]['B2'])!=-float(b[key]['confidence']):
                raise ValueError(f'{key}: invalid B2')
            for name,table in [('B1',s),('B2',b),('av_cost',s)]:
                value=float(table[key][name])
                if not math.isfinite(value) or (name!='B2' and not 0<=value<=1):
                    raise ValueError(f'{key}: invalid {name}')
                metrics[name].append((key,fold,value,1))
        for name,records in metrics.items():
            write(root/('scores' if name=='av_cost' else 'baselines')/(name+'.csv'),
                  ['clip_id','fold','score','available'],records)
        write(root/'coverage.csv',['clip_id','fold','windows','usable'],coverage)
        root.rename(out)
    print('Review only | clips',len(rows),'windows',sum(x[2] for x in coverage),'usable',sum(x[3] for x in coverage))
    print('Unknown audio labels',sum(not r['audio_fake'].strip() for r in rows.values()),
          '| unknown audio sources',sum(not r['audio_source_id'].strip() for r in rows.values()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('archive','manifest','out'):
        parser.add_argument(name,type=Path)
    prepare(**vars(parser.parse_args()))
