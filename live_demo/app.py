"""Offline video diagnostics. Run with python -m live_demo.app from the project root."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
EYES = Path.home() / 'projects/av-guard-eyes-env/Scripts/python.exe'
HERE = Path(__file__).parent


def probe(path):
    raw = subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)])
    streams = json.loads(raw)['streams']
    video = next(s for s in streams if s['codec_type']=='video')
    ms = round(1000 * float(video['duration']))
    if not 2000 <= ms <= 90000:
        raise ValueError('Demo için 2–90 saniyelik video seçin.')
    if video['width'] * video['height'] > 4096 * 2160:
        raise ValueError('En fazla 4K görüntü destekleniyor.')
    if any(int(x.get('rotation',0))%360 for x in video.get('side_data_list',[])):
        raise ValueError('Önce videoyu döndürme etiketi olmadan dışa aktarın.')
    return ms, video['width'], video['height']


def eyes(path, ms):
    from modules.eyes.batch import extract
    from modules.eyes.adaptive import analyze
    frames = extract(path,ms)
    summary, _, events = analyze('live',frames,ms)
    return dict(count=summary[4], coverage=summary[8], length=summary[6],
                events=[list(x[1:]) for x in events], frames=frames)


def wave(samples):
    import numpy as np
    if samples is None or not len(samples):
        return []
    a = samples.astype(float)/32768
    return [round(float(np.max(abs(a[i:i+320]))),5) for i in range(0,len(a),320)]


def visual(path,w,h,times):
    import mediapipe as mp
    from modules.av.run import decode, mouth_ratio
    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'local/face_landmarker.task')),
        running_mode=vision.RunningMode.VIDEO,num_faces=2)
    ids = [33,160,158,133,153,144,362,385,387,263,373,380,61,291,13,14,0,17,78,308]
    rows = []
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        for t,rgb in decode(path,w,h,times):
            faces = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb.copy()),round(t)).face_landmarks
            if len(faces)!=1:
                rows.append([None,[]])
                continue
            f = faces[0]
            rows.append([mouth_ratio(f,w,h),[[round(f[i].x,5),round(f[i].y,5)] for i in ids]])
    return rows


def render(data, path):
    payload = json.dumps(data,allow_nan=False).replace('<',r'\u003c')
    return (HERE/'view.html').read_text(encoding='utf8').replace('VIDEO_URI',path.as_uri()).replace('RESULT_JSON',payload)


def run(path, eye_python, sync, limit=None):
    from modules.av import syncnet_b2 as b2
    ms,w,h = probe(path)
    print('1/3  Göz takibi ve adaptif kırpma',flush=True)
    if not eye_python.is_file():
        raise FileNotFoundError(eye_python)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/'eye.json'
        subprocess.run([str(eye_python),'-m','live_demo.app',str(path),'--worker',str(target)],cwd=ROOT,check=True)
        data = json.loads(target.read_text(encoding='utf8'))
    times = [x[0] for x in data['frames']]
    if not times:
        raise ValueError('Kare okunamadı')
    print('2/3  Dudak açıklığı, yüz noktaları ve ses',flush=True)
    from modules.eyes.batch import timestamps
    all_times = timestamps(path)
    if all_times[:len(times)] != times:
        raise ValueError('Kare zamanları eşleşmedi')
    data.update(ms=ms,face=visual(path,w,h,all_times)[:len(times)],wave=[],sync=None)
    data['msg']='SyncNet devre dışı' if not sync else 'Yeterli ses veya yüz ölçümü yok'
    try:
        data['wave']=wave(b2.media(path))
        if sync and data['wave']:
            print('3/3  SyncNet CPU ölçümü',flush=True)
            import torch
            torch.set_num_threads(min(6,torch.get_num_threads()))
            result,_ = b2.pilot(b2.load_net(),path)
            data['sync']=result.get(0)
    except Exception as exc:
        print('Ses / SyncNet:',exc)
        data['msg']='Ses veya SyncNet hatası. Terminali kontrol edin.'
    if limit is not None:
        from live_demo.decision import show
        return show(render(data, path), limit)
    out = ROOT/'outputs/live_demo'
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',prefix='demo_',suffix='.html',dir=out,encoding='utf8',delete=False) as file:
        file.write(render(data,path))
    print(file.name)
    webbrowser.open(Path(file.name).as_uri())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('video',nargs='?',type=Path)
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--eyes',type=Path,default=EYES)
    parser.add_argument('--fast',action='store_true')
    args=parser.parse_args()
    if not args.video:
        from tkinter import Tk, filedialog
        root=Tk()
        root.withdraw()
        choice=filedialog.askopenfilename(title='AV-Guard | Video seç',initialdir=ROOT/'data/pilot29',
                                         filetypes=[('Video','*.mp4 *.webm *.mov')])
        root.destroy()
        if not choice:
            return
        args.video=Path(choice)
    path=args.video.resolve(strict=True)
    if args.worker:
        args.worker.write_text(json.dumps(eyes(path,probe(path)[0]),allow_nan=False),encoding='utf8')
    else:
        run(path,args.eyes,not args.fast)


if __name__=='__main__':
    main()
