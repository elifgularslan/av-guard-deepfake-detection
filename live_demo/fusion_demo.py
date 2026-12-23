"""Additional local diagnostics for a trusted Live v1 or v2 video report."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import webbrowser
from statistics import mean
import numpy as np
from contract import grid
from live_demo.app import ROOT


def eye_rows(windows, models):
    result = []
    for _, start, count, duration, q in windows:
        if count is None or not q:
            result.append((start,0.,0.))
            continue
        scores = []
        for m in models:
            x = [count, duration if count else m['median']]
            z = (np.array(x)-m['mean'])/m['scale']
            logit = np.dot(z,m['coef'])+m['bias']
            scores.append(float(1/(1+np.exp(-np.clip(logit,-60,60)))))
        result.append((start,mean(scores),q))
    return result


def av_rows(data, events):
    from modules.av.av_cost import analyze
    frames = [(round(r[0]),f[0]) for r,f in zip(data['frames'],data['face'],strict=True)]
    details, rows = analyze('live',data['ms'],frames,events)
    valid = [r for r in details if r[5]>0]
    avg = float(np.average([r[4] for r in valid],weights=[r[5] for r in valid])) if valid else None
    return [r[1:] for r in rows],avg,len(valid)


def average(rows):
    valid = [(s,q) for _,s,q in rows if q>0]
    return sum(s*q for s,q in valid)/sum(q for _,q in valid) if valid else None


def audio_rows(video, ms, directory):
    from modules.audio.run import analyze_clip,load_linear_model,predict_window_score
    models = []
    for fold in '12345':
        model = load_linear_model(directory/f'audio_fold_{fold}.json')
        if str(model['meta']['fold'])!=fold or not np.isfinite(model['intercept']):
            raise ValueError('Audio fold mismatch')
        for field in ['coef','scale','mean']:
            a = model[field]
            if a.shape!=(128,) or not np.isfinite(a).all():
                raise ValueError('Invalid audio parameters')
        if min(model['scale'])<=0:
            raise ValueError('Invalid scale')
        models.append(model)
    records,_,features = analyze_clip(video,'live',ms,model=models[0])
    return [(r['start_ms'],mean(predict_window_score(x,r,r['quality'],model=m) for m in models),
             r['quality']) for r,x in zip(records,features,strict=True)]


def combine(ms, branches):
    from fusion import fuse
    starts = list(grid(ms))
    if len(branches)!=3 or any([r[0] for r in b]!=starts for b in branches):
        raise ValueError('Window mismatch')
    if any(average(b) is None for b in branches):
        return None
    s,q = [np.array([[r[i] for r in b] for b in branches]).T for i in (1,2)]
    _,score,start = fuse(s,q)
    if score is None:
        return None
    j = round(start*2)
    if not (q[j:j+10].sum(axis=0)>0).all():
        return None
    return float(score),float(start)


def panel(eye,av,n,total,audio,result):
    def fmt(v):
        return '—' if v is None else f'{v:.3f}'
    desc = 'Üçlü karar yok · Eksik ölçüm veya model'
    if result:
        score,t = result
        label = 'Değiştirilmiş' if score>=.5 else 'Orijinal'
        desc = f'{label} tahmini · {score:.3f} · Eşik 0,50 · Seçilen bölüm {t:g} sn itibarıyla'
    return f"""<article style="margin-bottom:16px"><b>Deneysel füzyon · {desc}</b>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(155px,1fr))">
<div>Göz skoru<b>{fmt(eye)}</b></div><div>AV maliyeti<b>{fmt(av)}</b></div>
<div>Ölçülen /p,b,m/<b>{n} / {total}</b></div><div>Ses skoru<b>{fmt(audio)}</b></div></div>
<p>Göz ve ses skorları pencere kalitesiyle, AV maliyeti olay kalitesiyle özetlenir.
Üçlü karar için pencere skorları kullanılır. Ses ve göz için beş kat modelinin ortalaması kullanılır. Bu ayar gösterim içindir.
Bu sürümün bağımsız başarısı ölçülmedi. SyncNet ayrı değerlendirilir.</p></article>"""


def archived(data,video,directory):
    if video.parent != (ROOT/'data/pilot29').resolve() or video.name not in ('original.mp4','fake.mp4'):
        raise ValueError('Arşiv modu yalnızca data/pilot29/original.mp4 veya fake.mp4 içindir.')
    prior=json.loads((directory/'pilot.json').read_text())[video.stem]
    actual=np.array([f[0] for f in data['face']],dtype=float)
    reference=np.array(prior['mar'],dtype=float)
    if actual.shape!=reference.shape or np.isfinite(actual-reference).mean()<.95 or np.nanmean(abs(actual-reference))>.01:
        raise ValueError('Pilot MAR dizisi arşiv ile eşleşmedi. Bu raporda arşiv modu kullanılamaz.')
    return [tuple(x) for x in prior['events']]

def run(report, models, directory, pilot=False):
    from modules.eyes.adaptive import analyze
    from modules.av.syncnet_b2 import media
    from live_demo.app import render,probe
    from live_demo.decision import fit,annotate
    from urllib.request import url2pathname
    from urllib.parse import urlsplit
    import re
    if report.suffix.lower()!='.html' or not report.name.startswith(('demo_', 'b2_')):
        raise ValueError('Choose a trusted demo_ or b2_ HTML report')
    if report.resolve().parent != (ROOT/'outputs/live_demo').resolve():
        raise ValueError('Use a local outputs/live_demo report')
    html = report.read_text(encoding='utf8')
    data,_ = json.JSONDecoder().raw_decode(html.split('const d=',1)[1])
    uri = urlsplit(re.search(r'<video [^>]*src="([^"]+)"',html)[1])
    if uri.scheme!='file' or uri.netloc:
        raise ValueError('Expected local video')
    video = Path(url2pathname(uri.path)).resolve(strict=True)
    if video.suffix.lower() not in ('.mp4','.mov','.webm') or not video.is_file():
        raise ValueError('Expected a local video file')
    if video.stat().st_mtime > report.stat().st_mtime + 2: raise ValueError('Video rapordan yeni. B2 raporunu yenileyin.')
    ms = data['ms']
    if probe(video)[0]!=ms:
        raise ValueError('Video duration changed')
    _,windows,_ = analyze('live',data['frames'],ms)
    eyes = eye_rows(windows,models)
    events = []
    pcm = None if pilot else media(video)
    if pilot: events = archived(data,video,directory)
    if pcm is not None and len(pcm) and np.std(pcm)>1:
        os.environ['HF_HUB_OFFLINE']='1'
        from modules.av.phoneme_pilot import make_recognizer
        print('Wav2Vec2 | CPU',flush=True)
        events = [(t,p) for t,p,_ in make_recognizer()(pcm[:ms*16].astype('float32')/32768,ms)]
    av,cost,n = av_rows(data,events)
    audio = audio_rows(video,ms,directory) if directory else []
    result = combine(ms,[av,eyes,audio]) if audio else None
    origin='Pilot tekrarı • /p,b,m/ zamanları kayıtlı V6 analizinden alınmıştır. Ses özellikleri yeniden hesaplanır.' if pilot else 'Yerel Wav2Vec2 • fonemler videonun sesinden çıkarılır.'
    block = '<p>'+origin+'</p>'+panel(average(eyes),cost,n,len(events),average(audio),result)
    page = annotate(render(data,video),fit(ROOT)).replace('<section>',block+'<section>',1)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=report.parent,
                                     prefix='branches_',suffix='.html',delete=False) as f:
        f.write(page)
    print('Eyes',average(eyes),'AV',cost,'Audio',average(audio),'Fusion',result)
    print(f.name)
    webbrowser.open(Path(f.name).as_uri())
    return Path(f.name)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    parser.add_argument('--pilot', action='store_true',help='Reuse V6 phoneme events only for the two known Video29 files')
    parser.add_argument('--models',type=Path,default=ROOT/'local'/'pilot23_models')
    args = parser.parse_args()
    directory=args.models
    weights=json.loads((directory/'live_eyes_v6.json').read_text(encoding='utf8'))
    if [m['fold'] for m in weights]!=list('12345'):
        raise ValueError('Expected five eye folds')
    run(args.report,weights,directory,args.pilot)
