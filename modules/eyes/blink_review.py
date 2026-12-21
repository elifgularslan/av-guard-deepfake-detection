"""Local qualitative inspection only. Run from project root using facemesh."""
import base64
import csv
import json
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from modules.eyes.batch import events

CLIPS = ('c002','c030','c016','c028','c034','c050','c004','c027')


def pct90(values):
    xs = sorted(v for v in values if v is not None)
    if not xs:
        raise ValueError('Geçerli EAR yok')
    p = .9 * (len(xs)-1)
    k = int(p)
    return xs[k] + (p-k)*(xs[min(k+1,len(xs)-1)]-xs[k])


def choose(frames):
    a, b = [.65*pct90(row[i] for row in frames) for i in (1,2)]
    if min(a,b) <= 0:
        raise ValueError('Geçersiz eşik')
    scaled = [(t, None if l is None else l*.21/a, None if r is None else r*.21/b)
              for t,l,r in frames]
    old, new = list(events(frames)), list(events(scaled))
    # Greedy one-to-one pairing by closest onset within 100 ms, for display only.
    pairs = sorted((abs(x[0]-y[0]),i,j) for i,x in enumerate(old)
                   for j,y in enumerate(new) if abs(x[0]-y[0]) <= 100)
    used, taken = set(), set()
    for _,i,j in pairs:
        if i not in used and j not in taken:
            used.add(i)
            taken.add(j)
    picks = []
    for group, skip, label in [(old,used,'Sabit'),(new,taken,'Uyarlanabilir')]:
        diff = [e for i,e in enumerate(group) if i not in skip]
        if diff:
            picks.append((*diff[len(diff)//2],label))
    if len(picks)<2 and used:
        picks.append((*old[sorted(used)[len(used)//2]],'İkisi de'))
    if len(picks)==1 and len(old)+len(new)>1 and not used:
        group = old if old else new
        picks.append((*group[0],picks[0][2]))
    return picks


def indices(frames,t,d):
    end = t+d
    low = min((i for i,(x,l,r) in enumerate(frames)
               if t <= x < end-.0001 and l is not None and r is not None),
              key=lambda i: sum(frames[i][1:]))
    return [min(range(len(frames)),key=lambda i: abs(frames[i][0]-v))
            for v in (t-120,t,frames[low][0],end,end+120)]


def pictures(path, wanted, mesh):
    import cv2
    cap = cv2.VideoCapture(str(path))
    jpg = {}
    try:
        for i in range(max(wanted)+1):
            ok, img = cap.read()
            if not ok:
                raise ValueError(f'Kare okunamadı {path.name} {i}')
            if i not in wanted:
                continue
            h,w = img.shape[:2]
            result = mesh.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            crop = img
            if result.multi_face_landmarks:
                f = result.multi_face_landmarks[0].landmark
                x,y = [int(sum(getattr(f[k],axis) for k in (33,133,362,263))*size/4)
                       for axis,size in [('x',w),('y',h)]]
                dx = max(40,int(abs(f[33].x-f[263].x)*w*.88))
                dy = dx//2
                part = img[max(0,y-dy):min(h,y+dy),max(0,x-dx):min(w,x+dx)]
                if part.size:
                    crop = part
            crop = cv2.resize(crop,(420,max(1,round(420*crop.shape[0]/crop.shape[1]))))
            ok, buf = cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,94])
            if not ok:
                raise ValueError('JPEG oluşturulamadı')
            jpg[i] = base64.b64encode(buf).decode()
    finally:
        cap.release()
    return jpg


PAGE = """<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AV-Guard • Kırpma kontrolü</title>
<style>
body{font:16px system-ui;background:#eff4f6;color:#123243;max-width:1280px;margin:auto;padding:22px}
article{background:white;padding:18px;border-radius:14px;margin:14px 0}
section{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin:12px 0;text-align:center;font-size:13px}
img{width:100%;display:block;margin-bottom:6px;border-radius:6px}
button,select{font:inherit;border:1px solid #46717d;padding:8px;border-radius:6px;background:white}
button{background:#096657;color:white;cursor:pointer}textarea{width:100%;height:10em}
small{color:#375364}strong{margin-left:12px} @media(max-width:700px){section{grid-template-columns:repeat(2,1fr)}}
</style><h1>Göz kırpma kontrolü</h1>
<p>Her satırda ortadaki olaya bak. İki gözün kapanıp yeniden açıldığını görüyorsan “Evet” seç.
Gözler seçilmiyorsa veya hareket net değilse “Belirsiz” seç. Büyütmek için görsele tıkla.</p>
<small>Bu örnekler özellikle seçildi. Genel doğruluk ölçümü için kullanma. Yanıtlar yalnız bu sekmede tutulur.</small>
<div id="list"></div><button id="show">Yöntemleri göster ve metin özeti oluştur</button>
<p id="msg"></p><textarea readonly id="out" placeholder="Yalnız metin özetini kopyalayabilirsin."></textarea>
<script>
const data=DATA_HERE;
const opts=['Seç','Evet','Hayır','Belirsiz'];
const names=['Önce','Başlangıç','En düşük EAR','Yeniden açılma adayı','Sonra'];
const el=id=>document.getElementById(id);
data.forEach((r,i)=>{
const a=document.createElement('article');
a.innerHTML='<b>'+r.id+' · '+(r.time/1000).toFixed(3)+' sn</b><strong></strong><section>'+
r.img.map((pic,j)=>'<div><img src="data:image/jpeg;base64,'+pic+'">'+names[j]+' · '+r.ts[j]+' ms</div>').join('')+
'</section>Kırpma var mı? <select>'+opts.map(x=>'<option>'+x+'</option>').join('')+'</select>';
a.querySelectorAll('img').forEach(img=>img.onclick=()=>{const d=document.createElement('dialog');const big=img.cloneNode();big.style.width='min(80vw,850px)';d.append(big);document.body.append(d);d.onclick=()=>d.remove();d.showModal()});
el('list').append(a);
});
el('show').onclick=()=>{
const articles=Array.from(document.querySelectorAll('article'));
if(articles.some(a=>!a.querySelector('select').selectedIndex)){el('msg').textContent='Önce tüm satırları değerlendir.';return}
el('out').value=data.map((r,i)=>{
const a=articles[i];a.querySelector('strong').textContent=r.method;
return [r.id,r.time,r.method,a.querySelector('select').value].join(' | ')}).join('\\n');
el('msg').textContent='Metni kopyala. Seçimini değiştirirsen düğmeye tekrar bas.';
el('out').select();
};
</script></html>"""


def main():
    import mediapipe as mp
    local = ROOT/'modules/eyes/local'
    folder = max(local.glob('ear_*/blink_stats.csv'),key=lambda p:p.stat().st_mtime).parent
    with (local/'manifest_local.csv').open(encoding='utf-8-sig') as f:
        paths = {row['clip_id']:Path('/')/row['relative_path'] for row in csv.DictReader(f)}
    data = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,max_num_faces=1) as mesh:
        for file in sorted(folder.glob('frames_*.csv')):
            with file.open() as f:
                rows = list(csv.DictReader(f))
            if not rows or rows[0]['clip_id'] not in CLIPS:
                continue
            cid = rows[0]['clip_id']
            frames = [(float(r['timestamp_ms']),float(r['left_ear']) if r['left_ear'] else None,
                       float(r['right_ear']) if r['right_ear'] else None) for r in rows]
            samples = [(t,label,indices(frames,t,d)) for t,d,label in choose(frames)]
            if not samples:
                continue
            print(cid,flush=True)
            pics = pictures(paths[cid],{i for _,_,ids in samples for i in ids},mesh)
            for t,label,ids in samples:
                data.append(dict(id=cid,time=t,method=label,ts=[round(frames[i][0]) for i in ids],
                                 img=[pics[i] for i in ids]))
    if not data:
        raise SystemExit('Örnek bulunamadı')
    out = folder/('review_'+datetime.now().strftime('%H%M%S_%f')+'.html')
    out.write_text(PAGE.replace('DATA_HERE',json.dumps(data,ensure_ascii=False)),encoding='utf-8')
    print(len(data),'olay •',out)
    import subprocess
    try:
        win = subprocess.check_output(['wslpath','-w',str(out)],text=True).strip()
        subprocess.Popen(['explorer.exe',win])
        print('Windows yolu:',win)
    except (OSError, subprocess.CalledProcessError):
        print('HTML dosyasını tarayıcıda aç.')


if __name__ == '__main__':
    main()
