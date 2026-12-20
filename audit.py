"""Read-only media audit for DIP_Dataset. Run with Python 3.10+."""
import csv
import json
import re
import subprocess as sp
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np


@lru_cache(None)
def probe(path):
    raw = sp.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)])
    streams = json.loads(raw)['streams']
    v = next(s for s in streams if s['codec_type'] == 'video')
    pts = sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames',
                           '-show_entries','frame=best_effort_timestamp_time,pkt_duration_time,duration_time',
                           '-of','json',str(path)])
    frames = json.loads(pts)['frames']
    times = np.array([float(f['best_effort_timestamp_time']) for f in frames])
    times -= times[0]
    if len(times)<2 or np.any(np.diff(times)<=0):
        raise ValueError('invalid timestamps')
    last = frames[-1]
    end = float(last.get('duration_time') or last.get('pkt_duration_time') or np.median(np.diff(times)))
    return v['width'], v['height'], np.r_[times,times[-1]+end], any(s['codec_type']=='audio' for s in streams)


def mask_stats(path, width, height, timeline):
    cmd = ['ffmpeg','-v','error','-xerror','-noautorotate','-i',str(path),'-map','0:v:0',
           '-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','-']
    active, other, peak = [], 0, 0
    with sp.Popen(cmd,stdout=sp.PIPE) as p:
        while buf := p.stdout.read(width*height):
            if len(buf)!=width*height:
                raise ValueError('partial frame')
            frame = np.frombuffer(buf,np.uint8)
            white = int(np.count_nonzero(frame==255))
            other += frame.size - white - int(np.count_nonzero(frame==0))
            area = np.count_nonzero(frame>=128)/frame.size
            peak = max(peak,area)
            active.append(area>0)
        if p.wait() or len(active)!=len(timeline)-1:
            raise ValueError('mask decode error')
    return float(np.sum(np.diff(timeline)[active])),other,peak


def key(path):
    m = re.fullmatch(r'(?:fake_|mask_)?(?:video|v)(\d+)(?:_fake|_fixed)?(?:\s*\(\d+\))?',path.stem,re.I)
    return int(m[1]) if m else None


def audit(root,out):
    if not root.is_dir():
        raise ValueError('Dataset directory missing')
    out.mkdir(exist_ok=True,parents=True)
    groups, inventory, rows = {}, [], []
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() not in {'.mp4','.avi','.mov','.mkv','.webm'}:
            continue
        rel = path.relative_to(root).as_posix()
        role = 'other'
        if path.parent==root:
            role = 'original_candidate'
        elif rel.lower().startswith(('manipulated_videoretalking/','videolarwav2lip-ega/')):
            role = 'mask' if 'mask' in rel.lower() else 'fake'
        i = key(path)
        if i and role!='other':
            groups.setdefault(i,{}).setdefault(role,[]).append(path)
        try:
            w,h,t,a = probe(path)
            inventory.append([rel,role,i,w,h,t[-1],len(t)-1,a,''])
        except (ValueError,KeyError,IndexError,StopIteration,sp.CalledProcessError):
            inventory.append([rel,role,i,'','','','','','probe_error'])
    for i,g in sorted(groups.items()):
        issues = []
        orig = g.get('original_candidate',[])
        fake = g.get('fake',[])
        masks = g.get('mask',[])
        if len(orig)!=1: issues.append('original_count')
        if len(fake)!=1: issues.append('fake_count')
        if not masks: issues.append('missing_mask')
        for mask in masks or [None]:
            flags = issues.copy()
            duration = other = peak = ''
            if not issues:
                try:
                    w,h,t,a = probe(fake[0])
                    ow,oh,ot,oa = probe(orig[0])
                    mw,mh,mt,_ = probe(mask)
                    if min(w,h,ow,oh)<512: flags.append('resolution')
                    if min(t[-1],ot[-1])<15-1e-6: flags.append('short')
                    if not (a and oa): flags.append('missing_audio')
                    if (w,h)!=(ow,oh) or abs(ot[-1]-t[-1])>.05: flags.append('review_source_alignment')
                    if (mw,mh)!=(w,h) or len(mt)!=len(t) or max(abs(mt-t))>.002:
                        flags.append('mask_alignment')
                    else:
                        duration,other,peak = mask_stats(mask,w,h,mt)
                        if other: flags.append('non_binary')
                        if duration<5-1e-6: flags.append('under_5s')
                        if peak==1: flags.append('full_frame_review')
                except (ValueError,KeyError,IndexError,StopIteration,sp.CalledProcessError):
                    flags.append('decode_error')
            fmt = lambda paths: ' | '.join(p.relative_to(root).as_posix() for p in paths)
            rows.append([i,fmt(orig),fmt(fake),fmt([mask] if mask else []),duration,other,peak,','.join(flags) or 'candidate'])
    for name,header,data in [
        ('inventory','path role id width height seconds frames audio error',inventory),
        ('pairs','id original fake mask active_s nonbinary_pixels max_area_fraction status',rows)]:
        with (out/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(data)
    count = len({r[0] for r in rows if r[-1]=='candidate'})
    print(f'{len(inventory)} media files, {count}/25 unique candidate IDs. Manual inspection required.')
    return count


if __name__=='__main__':
    if len(sys.argv)!=2:
        sys.exit('Usage: python audit.py PATH_TO_DIP_DATASET')
    sys.exit(0 if audit(Path(sys.argv[1]).resolve(),Path('reports'))>=25 else 1)
