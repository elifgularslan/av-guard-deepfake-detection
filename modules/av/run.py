"""Run from repository root with python -m modules.av.run."""
import argparse
import csv
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from audit import probe
from contract import HEADER, read_branch, grid
from .baselines import compare, windows, b1


def mouth_ratio(points, width, height):
    def dist(i,j):
        return math.hypot((points[i].x-points[j].x)*width,
                          (points[i].y-points[j].y)*height)
    span = dist(61,291)
    return dist(13,14)/span if span>=20 else None


def decode(path, width, height, times):
    cmd = ['ffmpeg','-v','error','-xerror','-noautorotate','-i',str(path),'-map','0:v:0',
           '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-']
    size = width*height*3
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for t in times:
                raw = proc.stdout.read(size)
                if len(raw)!=size:
                    raise ValueError('Missing frame. Check video.')
                yield t,np.frombuffer(raw,dtype=np.uint8).reshape(height,width,3)
            if proc.stdout.read(1) or proc.wait():
                raise ValueError('Frame count or decoding error')
        finally:
            if proc.poll() is None:
                proc.kill()


def extract(path, model, width, height, times):
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model.resolve())),
        running_mode=vision.RunningMode.VIDEO,num_faces=2)
    frames = []
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for ms,rgb in decode(path,width,height,times):
            image = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb.copy())
            faces = detector.detect_for_video(image,ms).face_landmarks
            ratio = mouth_ratio(faces[0],width,height) if len(faces)==1 else None
            frames.append((ms,ratio))
    return frames


def save(path, header, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def annotations(path,duration):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames!=['time_ms','phoneme']:
            raise ValueError('Use time_ms,phoneme')
        events = [(int(r['time_ms']),r['phoneme'].strip().lower()) for r in rows]
    if len(set(t for t,_ in events))!=len(events) or any(not 0<=t<duration for t,_ in events):
        raise ValueError('Duplicate or out-of-range event')
    return sorted(events)


def report(root,clip,duration,frames,events,threshold):
    matches = compare(frames,events,threshold)
    save(root/'features'/f'{clip}_events.csv',
         ['time_ms','phoneme','min_mar','lag_ms','mismatch','coverage'],matches)
    score = b1(matches)
    save(root/'features'/f'{clip}_B1_pilot.csv',['clip_id','score','available'],
         [(clip,score,int(score is not None))])
    path = root/'av'/f'{clip}.csv'
    save(path,HEADER,windows(clip,duration,matches))
    rows = read_branch(path,clip,grid(duration))
    print('B1 pilot:',score,'| usable windows:',sum(q>0 for _,q in rows),'/',len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--clip',required=True)
    parser.add_argument('--duration-ms',type=int)
    parser.add_argument('--model',type=Path,default=Path('local/face_landmarker.task'))
    parser.add_argument('--events',type=Path)
    parser.add_argument('--threshold',type=float,default=.05)
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.clip):
        parser.error('Use an anonymous alphanumeric ID')
    path = args.input.resolve()
    width,height,pts,audio = probe(path)
    duration = int(pts[-1]*1000+1e-6)
    if args.duration_ms is not None and args.duration_ms!=duration:
        parser.error(f'Expected measured duration {duration} ms')
    if duration<2000 or not audio:
        parser.error('Need at least 2 seconds with an audio stream')
    if not args.model.is_file():
        parser.error('Missing local/face_landmarker.task. Read modules/av/README.md')
    events = annotations(args.events,duration) if args.events else None
    times = [round(t*1000) for t in pts[:-1]]
    if any(a>=b for a,b in zip(times,times[1:])):
        parser.error('Non-increasing timestamps')
    frames = extract(path,args.model,width,height,times)
    root = Path('outputs')
    save(root/'features'/f'{args.clip}_mar.csv',['time_ms','mar'],frames)
    print('duration_ms:',duration,'| valid face frames:',sum(g is not None for _,g in frames),'/',len(frames))
    if events is None:
        print('MAR only. Supply --events for B1 and pilot scores. No score files updated.')
    else:
        report(root,args.clip,duration,frames,events,args.threshold)


if __name__=='__main__':
    main()
