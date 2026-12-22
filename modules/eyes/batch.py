"""AV-Guard: validate the shared inventory, then optionally extract EAR features.
Run from the repository root. No training, labels, masks or fusion scores.
"""
import argparse
import csv
import json
import math
import statistics
import subprocess
from pathlib import Path
from datetime import datetime

RIGHT = (33, 160, 158, 133, 153, 144)
LEFT = (362, 385, 387, 263, 373, 380)
COLUMNS = ('clip_id', 'relative_path', 'duration_ms', 'expected_windows')


def starts(duration):
    return range(0, duration - 1999, 500)


def inventory(manifest, root):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f'Kök klasör bulunamadı: {root}')
    ids, paths, jobs, missing = set(), set(), [], []
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        sample = handle.readline()
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=max(',;\t', key=sample.count))
        if not set(COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f'Beklenen sütunlar: {COLUMNS}. Gelen: {reader.fieldnames}')
        for n, row in enumerate(reader, 2):
            cid = row['clip_id']
            if not cid or not cid.strip() or cid in ids:
                raise ValueError(f'Satır {n}: boş veya tekrarlı clip_id')
            ids.add(cid)
            rel = Path((row['relative_path'] or '').replace('\\', '/'))
            if rel.is_absolute() or '..' in rel.parts or not rel.parts:
                raise ValueError(f'Satır {n}: relative_path geçersiz')
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or path in paths:
                raise ValueError(f'Satır {n}: tekrarlı veya kök dışında yol')
            paths.add(path)
            duration = int(row['duration_ms'])
            if duration < 2000 or len(starts(duration)) != int(row['expected_windows']):
                raise ValueError(f'Satır {n}: süre ve pencere sayısı uyuşmuyor')
            if not path.is_file() or not path.stat().st_size:
                missing.append(path)
            jobs.append((cid, path, duration))
    count = sum(len(starts(d)) for _, _, d in jobs)
    print(f'Klip: {len(jobs)}/54 | Pencere: {count}/2035 | Eksik/boş video: {len(missing)}')
    if missing:
        for p in missing[:3]:
            print('Bulunamadı:', p)
        raise ValueError('Drive klasör yapısını ve --root yolunu kontrol et.')
    if (len(jobs), count) != (54, 2035):
        raise ValueError('Ortak liste beklenen sayılarla uyuşmuyor.')
    return jobs


def timestamps(path):
    output = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(path)])
    ts = [round(float(f['best_effort_timestamp_time']) * 1_000_000)
          for f in json.loads(output)['frames']]
    if not ts or any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError('Eksik veya sırasız kare zamanları')
    return [(x-ts[0])/1000 for x in ts]


def extract(path, duration):
    import cv2
    import mediapipe as mp
    from modules.eyes.run import calculate_ear
    times = timestamps(path)
    frames = []
    cap = cv2.VideoCapture(str(path))
    try:
        with mp.solutions.face_mesh.FaceMesh(max_num_faces=2, refine_landmarks=True) as mesh:
            for t in times:
                if t >= duration:
                    break
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Kare okunamadı: {t} ms')
                h, w = frame.shape[:2]
                result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(result.multi_face_landmarks or []) != 1:
                    frames.append((t, None, None))
                    continue
                face = result.multi_face_landmarks[0].landmark
                def measure(indices):
                    points = [(face[i].x*w, face[i].y*h) for i in indices]
                    if not all(0 <= x < w and 0 <= y < h for x, y in points):
                        return None
                    if math.dist(points[0], points[3]) < 12:
                        return None
                    return calculate_ear(points)
                frames.append((t, measure(LEFT), measure(RIGHT)))
    finally:
        cap.release()
    return frames


def events(frames):
    # Provisional bilateral closures only. Missing observations break the event.
    last = opened = onset = None
    for t, left, right in frames:
        if last is not None and t-last > 120:
            opened = onset = None
        last = t
        if left is None or right is None:
            opened = onset = None
        elif max(left, right) < .21:
            if opened and onset is None:
                onset = t
        elif min(left, right) >= .21:
            if onset is not None and 50 <= t-onset <= 500:
                yield onset, t-onset
            opened, onset = True, None


def windows(cid, duration, frames):
    blinks = list(events(frames))
    for start in starts(duration):
        end = start+2000
        sums, coverage = [0., 0.], 0.
        for i, (t, l, r) in enumerate(frames):
            if t >= end:
                break
            if l is None or r is None:
                continue
            next_t = frames[i+1][0] if i+1 < len(frames) else duration
            dt = max(0., min(end, next_t, t+120) - max(start, t))
            coverage += dt
            sums[0] += l*dt
            sums[1] += r*dt
        lengths = [d for t, d in blinks if start <= t < end]
        means = [round(s/coverage, 6) if coverage else None for s in sums]
        yield (cid, start, *means, len(lengths) if coverage else None,
               round(statistics.mean(lengths), 3) if lengths else None,
               round(coverage/2000, 6))


def run(jobs):
    out = Path('modules/eyes/local') / datetime.now().strftime('ear_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print('Yerel çıktı:', out, flush=True)
    tmp = out/'windows.partial.csv'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['clip_id','start_ms','left_ear','right_ear','blink_onsets',
                         'mean_blink_ms','visible_fraction'])
        for i, (cid, path, duration) in enumerate(jobs, 1):
            print(f'[{i}/{len(jobs)}] {cid}', flush=True)
            frames = extract(path, duration)
            with (out/f'frames_{i:02d}.csv').open('w', newline='', encoding='utf-8') as raw:
                rows = csv.writer(raw)
                rows.writerow(['clip_id','timestamp_ms','left_ear','right_ear'])
                rows.writerows((cid,*row) for row in frames)
            writer.writerows(windows(cid, duration, frames))
            f.flush()
    tmp.rename(out/'windows.csv')
    print('EAR özellikleri tamamlandı. Bunlar model skorları değildir.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True, help='Drive kökünün yerel karşılığı')
    parser.add_argument('--run', action='store_true', help='Kontrolden sonra EAR çıkar')
    args = parser.parse_args()
    try:
        jobs = inventory(args.manifest, args.root)
        if args.run:
            run(jobs)
        else:
            print('Liste ve dosya yolları uygun. Analiz başlatılmadı.')
    except (OSError, ValueError, TypeError, KeyError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Kontrol/analiz durdu: {error}\n')


if __name__ == '__main__':
    main()
