"""Offline blink feature comparison. No labels, fitting, or detector scores."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
from statistics import mean, stdev
from .batch import events, starts

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)

def threshold(values):
    vals = sorted(x for x in values if x is not None)
    if not vals:
        return None
    p = .9 * (len(vals)-1)
    i = int(p)
    v = vals[i] + (p-i)*(vals[math.ceil(p)]-vals[i])
    return .65*v if v > 0 else None

def analyze(cid, frames, duration):
    if any(not math.isfinite(t) or not 0 <= t < duration or (i and frames[i-1][0]>=t)
           for i,(t,l,r) in enumerate(frames)):
        raise ValueError(f'{cid}: sıra veya zaman hatası')
    if any(x is not None and (not math.isfinite(x) or x < 0)
           for _,l,r in frames for x in (l,r)):
        raise ValueError(f'{cid}: geçersiz EAR')
    lt,rt = (threshold(row[i] for row in frames) for i in (1,2))
    scaled = [(t,l*.21/lt if lt and l is not None else None,
               r*.21/rt if rt and r is not None else None) for t,l,r in frames]
    blink = list(events(scaled))
    # Separate visible segments. Never infer an inter-blink interval across lost tracking.
    spans, segment = [], {}
    group = 0
    for i,(t,l,r) in enumerate(frames):
        if l is None or r is None:
            group += 1
            continue
        segment[t] = group
        end = frames[i+1][0] if i+1 < len(frames) else duration
        spans.append((t,min(t+120,end)))
        if end-t > 120:
            group += 1
    visible = sum(b-a for a,b in spans)
    ibis = [b-a for (a,_),(b,_) in zip(blink,blink[1:]) if segment[a]==segment[b]]
    valid = bool(lt and rt and visible)
    summary = (cid, lt, rt, len(list(events(frames))) if visible else None,
               len(blink) if valid else None, len(blink)*60000/visible if valid else None,
               mean(d for _,d in blink) if blink else None,
               stdev(ibis)/mean(ibis) if len(ibis)>=2 else None, visible/duration)
    windows = []
    for start in starts(duration):
        end = start+2000
        coverage = sum(max(0,min(end,b)-max(start,a)) for a,b in spans)
        ds = [d for t,d in blink if start<=t<end]
        windows.append((cid,start,len(ds) if valid and coverage else None,
                        mean(ds) if ds else None,coverage/2000))
    return summary, windows, [(cid,t,d) for t,d in blink]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--manifest', type=Path,default=Path('modules/eyes/local/manifest_local.csv'))
    args = p.parse_args()
    manifest = read(args.manifest)
    durations = {r['clip_id']:int(r['duration_ms']) for r in manifest}
    if len(durations)!=54 or len(manifest)!=54 or any(
        len(starts(durations[r['clip_id']]))!=int(r['expected_windows']) for r in manifest):
        raise ValueError('Manifest kontrolü başarısız')
    files = {}
    for path in args.folder.glob('frames_*.csv'):
        rows = read(path)
        ids = {r['clip_id'] for r in rows}
        if len(ids)!=1 or next(iter(ids)) in files:
            raise ValueError(f'Klip eşlemesi geçersiz: {path}')
        files[ids.pop()] = rows
    if files.keys()!=durations.keys():
        raise ValueError('Manifest ve kare dosyalarının kimlikleri farklı')
    stats, windows, details = [],[],[]
    for cid,duration in durations.items():
        frames = [(float(r['timestamp_ms']),float(r['left_ear']) if r['left_ear'] else None,
                   float(r['right_ear']) if r['right_ear'] else None) for r in files[cid]]
        s,w,e = analyze(cid,frames,duration)
        stats.append(s)
        windows.extend(w)
        details.extend(e)
    old = read(args.folder/'windows.csv')
    if len(old)!=2035 or len(windows)!=2035 or set((r['clip_id'],int(r['start_ms'])) for r in old)!=set(r[:2] for r in windows):
        raise ValueError('Sabit ve uyarlanabilir pencere anahtarları uyuşmuyor')
    out = args.folder/datetime.now().strftime('adaptive_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    save(out/'clips.csv','clip_id left_threshold right_threshold fixed_count adaptive_count blink_rate_per_min mean_blink_ms ibi_cv visible_fraction',stats)
    save(out/'windows.csv','clip_id start_ms blink_onsets mean_blink_ms visible_fraction',windows)
    save(out/'events.csv','clip_id onset_ms duration_ms',details)
    print(f'{len(stats)} klip | {len(windows)} pencere | {len(details)} uyarlanabilir kırpma adayı')
    print('Sabit ve uyarlanabilir pencere anahtarları eşleşti.')
    print('Ölçülemeyen pencere:',sum(r[2] is None for r in windows))
    print('Yerel çıktı:',out)

if __name__=='__main__':
    main()
