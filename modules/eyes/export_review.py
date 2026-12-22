"""Export private eye measurements, never labels, images or placeholder scores."""
from pathlib import Path
import argparse
import csv
import zipfile
from .quality import read_csv, HEADER

def export(adaptive, quality, manifest, out):
    inventory = read_csv(manifest)
    durations = {r['clip_id']:int(r['duration_ms']) for r in inventory}
    if len(durations)!=len(inventory) or not durations:
        raise ValueError('Duplicate or missing clip')
    grid = {(cid,t) for cid,d in durations.items() for t in range(0,d-1999,500)}
    for row in inventory:
        if sum(c==row['clip_id'] for c,t in grid)!=int(row['expected_windows']):
            raise ValueError('Expected window count mismatch')
    def verify(rows,key,expected):
        if len(rows)!=len(expected) or {key(x) for x in rows}!=expected:
            raise ValueError('Missing, duplicate or unknown IDs')
    paths=[adaptive/'clips.csv',adaptive/'windows.csv',quality/'coverage.csv',adaptive/'events.csv']
    clips,windows,coverage,events=map(read_csv,paths)
    verify(clips,lambda x:x['clip_id'],set(durations))
    key=lambda x:(x['clip_id'],int(x['start_ms']))
    verify(windows,key,grid)
    verify(coverage,key,grid)
    raw={key(x):x for x in windows}
    for x in coverage:
        if any(x[k]!=raw[key(x)][k] for k in ('blink_onsets','mean_blink_ms')):
            raise ValueError('Mismatched quality and adaptive runs')
        if int(x['n_accepted']) and x['reflection_eligible']!='1':
            raise ValueError('Ineligible reflection')
    if any(x['clip_id'] not in durations for x in events):
        raise ValueError('Unknown event')
    fields=[
        'clip_id left_threshold right_threshold fixed_count adaptive_count blink_rate_per_min mean_blink_ms ibi_cv visible_fraction'.split(),
        'clip_id start_ms blink_onsets mean_blink_ms visible_fraction'.split(),
        HEADER, 'clip_id onset_ms duration_ms'.split()]
    for path,cols in zip(paths,fields):
        with path.open(encoding='utf-8-sig',newline='') as f:
            if next(csv.reader(f))!=cols:
                raise ValueError(f'Unexpected columns in {path.name}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p,p.name)
    print(out,len(clips),'clips',len(windows),'windows',len(events),'blink candidates')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--adaptive',type=Path,required=True)
    p.add_argument('--quality',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('modules/eyes/local/manifest_local.csv'))
    p.add_argument('--out',type=Path,default=Path('outputs/Serra_Eyes_Features.zip'))
    a=p.parse_args()
    export(a.adaptive,a.quality,a.manifest,a.out)
