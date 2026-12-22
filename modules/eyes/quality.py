"""Local, label-free coverage diagnostics. No model, fusion score or training.
Run with python -m modules.eyes.quality ADAPTIVE_DIRECTORY.
Optional --review CSV: clip_id,timestamp_ms,decision (accept/reject/pending).
Accept only individually verified bilateral highlights without glasses or occlusion.
"""
import argparse
import csv
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

HEADER = ('clip_id start_ms blink_onsets mean_blink_ms blink_coverage '
          'n_samples n_candidates candidate_fraction n_accepted reflection_coverage '
          'verified_distance_median pose_count face_count_invalid small_count reflection_eligible glasses_excluded_count').split()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def number(x):
    v = float(x)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f'Invalid measurement: {x}')
    return v


def summarize(row, samples, reflection_eligible=True):
    start = int(row['start_ms'])
    part = [s for s in samples if start <= s[0] < start+2000]
    counts = Counter(s[1] for s in part)
    approved = [distance for _,status,distance,decision in part
                if reflection_eligible and status == 'candidate' and decision == 'accept']
    v = number(row['visible_fraction'])
    if v > 1.000001:
        raise ValueError('visible_fraction > 1')
    # Zero blinks is a valid observation. An empty count means no measurement.
    coverage = min(1.,v) if row['blink_onsets'] != '' else 0.
    n = len(part)
    return [row['clip_id'],start,row['blink_onsets'],row['mean_blink_ms'],
            round(coverage,6),n,counts['candidate'],
            round(counts['candidate']/n,6) if n else None,
            len(approved),round(len(approved)/n,6) if n else 0.,
            median(approved) if approved else None,
            counts['pose'],counts['face_count'],counts['small'],
            int(reflection_eligible),
            counts['candidate'] if not reflection_eligible else 0]


def process(folder, manifest, review=None, glasses_review=None):
    expected = {}
    for r in read_csv(manifest):
        cid = r['clip_id']
        duration = int(r['duration_ms'])
        if not cid or cid in expected or len(range(0,duration-1999,500))!=int(r['expected_windows']):
            raise ValueError(f'Manifest: {cid}')
        expected[cid] = duration
    keys = {(cid,t) for cid,d in expected.items() for t in range(0,d-1999,500)}
    windows = read_csv(folder/'windows.csv')
    received = [(r['clip_id'],int(r['start_ms'])) for r in windows]
    if (len(expected),len(keys)) != (54,2035) or set(received)!=keys or len(received)!=len(keys):
        raise ValueError('Klip veya pencere anahtarları eksik, fazla ya da tekrarlı.')
    excluded = set()
    if glasses_review:
        seen = set()
        for r in read_csv(glasses_review):
            cid = r['clip_id']
            if cid not in expected or cid in seen:
                raise ValueError(f'Invalid glasses review: {cid}')
            seen.add(cid)
            if r['glasses'] not in ('0','1') or r['reflection_eligible'] not in ('0','1'):
                raise ValueError(f'Invalid glasses flag: {cid}')
            if r['glasses'] == '1' or r['reflection_eligible'] == '0':
                excluded.add(cid)

        # Unreviewed clips cannot supply verified corneal evidence.
        excluded.update(set(expected) - seen)
    else:
        excluded.update(expected)

    decisions = {}
    for r in read_csv(review) if review else []:
        k = (r['clip_id'],number(r['timestamp_ms']))
        decision = r['decision'].strip().lower() or 'pending'
        if decision not in ('accept','reject','pending') or k in decisions:
            raise ValueError(f'Review: {k}')
        decisions[k] = decision
    samples, audit = {}, []
    for cid,duration in expected.items():
        paths = list(folder.glob(f'pilot_{cid}_*/candidates.csv'))
        if len(paths)!=1:
            raise ValueError(f'{cid}: {len(paths)} candidates.csv bulundu, tek dosya bekleniyor.')
        items = []
        for r in read_csv(paths[0]):
            t = number(r['timestamp_ms'])
            if r['clip_id']!=cid or t>=duration or (items and items[-1][0]>=t):
                raise ValueError(f'Klip veya zaman hatası: {cid} {t}')
            status = r['status']
            distance = decision = None
            if status == 'candidate':
                distance = number(r['candidate_distance'])
                decision = decisions.pop((cid,t),'pending')
                if cid in excluded:
                    decision = 'reject'
                audit.append([cid,r['timestamp_ms'],decision,distance])
            items.append((t,status,distance,decision))
        if not items:
            raise ValueError(f'{cid}: boş aday dosyası')
        samples[cid] = items
    if decisions:
        raise ValueError('İnceleme dosyasında eşleşmeyen aday var.')
    outrows = [
        summarize(w, samples[w['clip_id']], w['clip_id'] not in excluded)
        for w in windows
    ]
    out = folder / datetime.now().strftime('quality_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    write_csv(out/'coverage.csv',HEADER,outrows)
    write_csv(out/'review.csv',['clip_id','timestamp_ms','decision','candidate_distance'],audit)
    print(f'{len(samples)} klip | {len(outrows)} pencere | {len(audit)} benzersiz aday')
    for k in (1,3,5):
        print(f'En az {k} aday içeren pencere: {sum(r[6]>=k for r in outrows)}')
    print('Kırpma ölçümü olan pencere:',sum(r[4]>0 for r in outrows))
    print('Kırpma kapsaması ortalaması: {:.2%}'.format(sum(r[4] for r in outrows)/len(outrows)))
    print('Elle onaylı yansıma içeren pencere:',sum(r[8]>0 for r in outrows))
    print('Reflection-excluded clips:', len(excluded))
    print('Excluded unique candidates:',
          sum(s[1] == 'candidate'
              for cid in excluded for s in samples[cid]))
    print('Yerel çıktı:',out)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--manifest',type=Path,default=Path('modules/eyes/local/manifest_local.csv'))
    parser.add_argument('--review',type=Path)
    parser.add_argument('--glasses-review',type=Path)
    args = parser.parse_args()
    process(args.folder,args.manifest,args.review,args.glasses_review)
