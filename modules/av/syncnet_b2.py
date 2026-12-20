"""SyncNet B2, CPU pilot. See B2.md for sign convention and deviations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess as sp
import tempfile
import urllib.request
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'local'
REPO = LOCAL / 'syncnet_python'
WEIGHTS = LOCAL / 'syncnet_v2.model'
FACE = LOCAL / 'face_landmarker.task'
SHA = '961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442'
URLS = ['https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model',
        'https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/auxiliary/syncnet_v2.model']
SHIFTS = (0, -160, -80, 80, 160)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def setup():
    LOCAL.mkdir(exist_ok=True)
    if not FACE.is_file():
        raise FileNotFoundError(FACE)
    if not REPO.exists():
        sp.run(['git','clone','--depth','1','https://github.com/joonson/syncnet_python.git',str(REPO)],check=True)
    if not (REPO/'SyncNetModel.py').is_file():
        raise FileNotFoundError(REPO/'SyncNetModel.py')
    if not WEIGHTS.exists():
        for url in URLS:
            try:
                print('Downloading', url, flush=True)
                with urllib.request.urlopen(url,timeout=90) as response, tempfile.NamedTemporaryFile(
                        dir=LOCAL, delete=False) as dest:
                    tmp = Path(dest.name)
                    while block := response.read(1024*1024):
                        dest.write(block)
                        if dest.tell()>200_000_000:
                            raise ValueError('Unexpected model size')
                if digest(tmp)!=SHA:
                    tmp.unlink()
                    raise ValueError('Invalid SHA-256')
                tmp.rename(WEIGHTS)
                break
            except Exception as e:
                print('Download failed:',e)
    if not WEIGHTS.exists() or digest(WEIGHTS)!=SHA:
        raise ValueError('Missing or incorrect local/syncnet_v2.model. See B2.md.')


def load_net():
    import torch
    import importlib.util
    spec=importlib.util.spec_from_file_location('syncnet_backbone',REPO/'SyncNetModel.py')
    backbone=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backbone)
    net=backbone.S(num_layers_in_fc_layers=1024)
    from .b2_legacy import load_pinned
    params=load_pinned(WEIGHTS)
    net.load_state_dict(params,strict=True)
    net.eval()
    with torch.inference_mode():
        lip=net.forward_lip(torch.zeros(1,3,5,224,224))
        aud=net.forward_aud(torch.zeros(1,1,13,20))
        if lip.shape!=aud.shape or lip.shape!=(1,1024) or not torch.isfinite(lip).all() or not torch.isfinite(aud).all():
            raise RuntimeError('SyncNet CPU smoke test failed')
    print('CPU smoke test OK | visual + audio | 1024')
    return net


def mfcc(x):
    """16 kHz PCM, 25 ms rectangular frames, 10 ms hop, 13 coefficients."""
    if len(x)<400:
        raise ValueError('Audio too short')
    x=x.astype(float)
    x[1:]=x[1:]-.97*x[:-1]
    x=np.pad(x,(0,(400-len(x))%160))
    power=np.abs(np.fft.rfft(windows(x,400)[::160],512))**2/512
    bins=np.floor(513*700*((1+8000/700)**np.linspace(0,1,28)-1)/16000).astype(int)
    banks=np.zeros((26,257))
    for j,(a,b,c) in enumerate(windows(bins,3)):
        banks[j,a:b]=np.arange(b-a)/(b-a)
        banks[j,b:c]=np.arange(c-b,0,-1)/(c-b)
    k=np.arange(13)
    basis=np.cos(np.pi/26*(np.arange(26)[:,None]+.5)*k)*np.sqrt(2/26)
    def log(a):
        return np.log(np.where(a>0,a,np.finfo(float).eps))
    feat=log(power@banks.T)@basis*(1+11*np.sin(np.pi*k/22))
    feat[:,0]=log(power.sum(axis=1))
    return feat.astype('float32')


def shift_pcm(x,ms):
    """Positive shifts delay the audio. No circular wraparound."""
    d=16*ms
    if not d:
        return x.copy()
    out=np.zeros_like(x)
    if d>0:
        out[d:]=x[:-d]
    else:
        out[:d]=x[-d:]
    return out


def measure(v,a,good,radius=15):
    """D(k) compares v[t] with a[t+k] on a fixed set of valid anchors."""
    n=min(len(v),len(a),len(good))
    t=np.flatnonzero(good[:n])
    t=t[(t>=radius)&(t<n-radius)]
    if len(t)<25:
        return None
    curve=np.array([np.linalg.norm(v[t]-a[t+k],axis=1).mean()
                    for k in range(-radius,radius+1)],dtype=float)
    if not np.isfinite(curve).all() or np.ptp(curve)<1e-6:
        return None
    pos=int(curve.argmin())
    if np.sum(np.isclose(curve,curve[pos],atol=1e-7,rtol=0))>1:
        return None
    return dict(lag_ms=(pos-radius)*40,confidence=float(np.median(curve)-curve[pos]),
                min_dist=float(curve[pos]),boundary=int(pos in (0,2*radius)),anchors=len(t))


def media(path):
    data=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))
    streams={k:next((s for s in data['streams'] if s['codec_type']==k),None)
             for k in ['audio','video']}
    if not all(streams.values()):
        return None
    delta=float(streams['audio']['start_time'])-float(streams['video']['start_time'])
    raw=sp.check_output(['ffmpeg','-v','error','-xerror','-i',str(path),'-map','0:a:0',
                         '-ac','1','-ar','16000','-f','s16le','-'])
    x=np.frombuffer(raw,dtype='<i2')
    d=round(delta*16000)
    return np.pad(x,(d,0)) if d>=0 else x[-d:]


def crop_video(path):
    import cv2
    import mediapipe as mp
    vision=mp.tasks.vision
    options=vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE)),
        running_mode=vision.RunningMode.VIDEO,num_faces=2)
    w=h=640
    cmd=['ffmpeg','-v','error','-xerror','-i',str(path),'-map','0:v:0','-vf',
         'setpts=PTS-STARTPTS,fps=25,scale=640:640:force_original_aspect_ratio=decrease,pad=640:640:(ow-iw)/2:(oh-ih)/2',
         '-pix_fmt','rgb24','-f','rawvideo','-']
    crops,valid=[],[]
    prev=None
    with vision.FaceLandmarker.create_from_options(options) as detector, sp.Popen(cmd,stdout=sp.PIPE) as pipe:
        try:
            while buf:=pipe.stdout.read(w*h*3):
                rgb=np.frombuffer(buf,np.uint8).reshape(h,w,3)
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb.copy())
                faces=detector.detect_for_video(image,40*len(crops)).face_landmarks
                crop=None
                if len(faces)==1:
                    pts=np.array([(p.x*w,p.y*h) for p in faces[0][:468]])
                    lo,hi=pts.min(0),pts.max(0)
                    if np.isfinite(pts).all() and min(hi-lo)>=40:
                        box=np.r_[(lo+hi)/2,max(hi-lo)/2]
                        if prev is not None and np.linalg.norm(prev[:2]-box[:2])<box[2]*.5:
                            box=.5*prev+.5*box
                        prev=box
                        x,y,r=box
                        factor=224/(2.8*r)
                        transform=np.array([[factor,0,(1.4*r-x)*factor],[0,factor,(r-y)*factor]])
                        crop=cv2.warpAffine(rgb,transform,(224,224),borderValue=(110,110,110))[:,:,::-1]
                valid.append(crop is not None)
                if crop is None:
                    prev=None
                    crop=np.zeros((224,224,3),np.uint8)
                crops.append(crop)
            if pipe.wait():
                raise ValueError('FFmpeg failed')
        finally:
            if pipe.poll() is None:
                pipe.kill()
    return np.asarray(crops),np.asarray(valid)


def embed(net,items,visual):
    import torch
    fn=net.forward_lip if visual else net.forward_aud
    batches=[]
    with torch.inference_mode():
        for i in range(0,len(items),8):
            batch=torch.from_numpy(np.array(items[i:i+8],dtype='float32',order='C',copy=True))
            batches.append(fn(batch).cpu().numpy())
    return np.vstack(batches)


def pilot(net,path):
    audio=media(path)
    if audio is None or len(audio)<40000 or np.max(np.abs(audio.astype(float)))<2:
        return {},0.
    crops,valid=crop_video(path)
    n=min(len(audio)//640,len(crops))-5
    if n<55:
        return {},0.
    good=windows(valid,5)[:n].all(axis=1)
    coverage=float(good.mean())
    if good[15:-15].sum()<25:
        return {},coverage
    # T,H,W,C,5 -> T,C,5,H,W
    images=windows(crops,5,axis=0)[:n].transpose(0,3,4,1,2)
    v=embed(net,images,True)
    result={}
    for ms in SHIFTS:
        coeff=mfcc(shift_pcm(audio,ms))
        inputs=windows(coeff,20,axis=0)[::4][:n,None,:,:]
        a=embed(net,inputs,False)
        result[ms]=measure(v,a,good)
    return result,coverage


def report(results,out):
    out.mkdir(parents=True,exist_ok=True)
    header=['clip_id','shift_ms','lag_ms','confidence','min_dist','boundary','anchors',
            'coverage','delta_ms','error_ms','within_40ms']
    with (out/'timing.csv').open('w',newline='') as f, (out/'B2.csv').open('w',newline='') as g:
        details=csv.DictWriter(f,fieldnames=header)
        details.writeheader()
        scores=csv.writer(g)
        scores.writerow(['clip_id','fold','score','available'])
        for cid,(data,cov) in results.items():
            base=data.get(0)
            ok=bool(base and not base['boundary'])
            scores.writerow([cid,'pilot',-base['confidence'] if ok else '',int(ok)])
            for ms in SHIFTS:
                m=data.get(ms)
                row=dict(clip_id=cid,shift_ms=ms,coverage=round(cov,4),**(m or {}))
                if ok and m and not m['boundary']:
                    delta=m['lag_ms']-base['lag_ms']
                    row.update(delta_ms=delta,error_ms=delta-ms,within_40ms=int(abs(delta-ms)<=40))
                details.writerow(row)
                print(cid,ms,'ms:',m,'error_ms',row.get('error_ms','NA'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--setup-only',action='store_true')
    args=parser.parse_args()
    setup()
    import torch, cv2, mediapipe as mp
    torch.set_num_threads(min(6,torch.get_num_threads()))
    version=sp.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    net=load_net()
    print('SyncNet loaded | CPU |',version,flush=True)
    if args.setup_only:
        return
    results={}
    for cid,name in [('c026','original'),('c042','fake')]:
        print('Processing',cid,name,flush=True)
        results[cid]=pilot(net,ROOT/'data'/'pilot29'/(name+'.mp4'))
    out=ROOT/'outputs'/'pilot29'/'b2'
    report(results,out)
    meta=dict(commit=version,sha256=SHA,torch=torch.__version__,numpy=np.__version__,
              mediapipe=mp.__version__,opencv=cv2.__version__,fps=25,positive='audio late')
    (out/'versions.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    with zipfile.ZipFile(out/'B2_Pilot29.zip','w') as z:
        for name in ('B2.csv','timing.csv','versions.json'):
            z.write(out/name,name)
    print(out/'B2_Pilot29.zip')


if __name__=='__main__':
    main()
