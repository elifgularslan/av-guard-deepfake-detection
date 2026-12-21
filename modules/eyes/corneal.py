"""Offline iris-highlight pilot, not a classifier. Preview candidates require human review.
Iris indices: github.com/google-ai-edge/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
import numpy as np

# Eye corners run from image left to right for both eyes.
EYES = [([33,160,158,133,153,144],468),([362,385,387,263,373,380],473)]

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def norm(v):
    return float(np.linalg.norm(v))

def highlight(gray, lid, center, radius):
    """Bright compact connected component within both eyelids and the iris."""
    h,w = gray.shape
    x,y = center
    if radius < 4 or norm(lid[3]-lid[0]) < 24:
        return None,'small'
    if x-radius<0 or y-radius<0 or x+radius>=w or y+radius>=h:
        return None,'border'
    yy,xx = np.mgrid[int(y-radius):int(y+radius)+1,int(x-radius):int(x+radius)+1]
    inside = np.zeros_like(xx,dtype=bool)
    for a,b in zip(lid,np.roll(lid,-1,axis=0)):
        if a[1]!=b[1]:
            inside ^= ((a[1]>yy)!=(b[1]>yy)) & (xx < a[0]+(yy-a[1])*(b[0]-a[0])/(b[1]-a[1]))
    mask=inside & ((xx-x)**2+(yy-y)**2 <= (.9*radius)**2)
    val=gray[yy,xx].astype(float)
    if mask.sum()<25:
        return None,'few_pixels'
    floor=np.median(val[mask])
    threshold=max(165.,floor+45.,np.percentile(val[mask],96))
    active=set(zip(*np.where(mask & (val>=threshold))))
    if not active:
        return None,'dim'
    groups=[]
    while active:
        group=[active.pop()]
        for i,j in group:
            for r in range(i-1,i+2):
                for c in range(j-1,j+2):
                    if (r,c) in active:
                        active.remove((r,c))
                        group.append((r,c))
        if len(group)>max(3,.15*mask.sum()):
            return None,'glare'
        if len(group)<2:
            continue
        ij=tuple(zip(*group))
        weights=val[ij]-floor
        pos=np.average(np.column_stack((xx[ij],yy[ij])),axis=0,weights=weights)
        groups.append((weights.sum(),pos))
    groups.sort(key=lambda g:g[0],reverse=True)
    if not groups:
        return None,'single_pixel'
    if len(groups)>1 and groups[1][0]>.6*groups[0][0]:
        return None,'ambiguous'
    return groups[0][1],'ok'

def measure(gray,p,limits):
    lids=[p[ids] for ids,_ in EYES]
    widths=[norm(q[3]-q[0]) for q in lids]
    centers=[p[i] for _,i in EYES]
    radii=[np.median([norm(p[j]-p[i]) for j in range(i+1,i+5)]) for _,i in EYES]
    marks=list(zip(centers,radii))
    if min(widths)<24:
        return 'small',marks,[],[]
    line=p[263]-p[33]
    if norm(line)<48:
        return 'geometry',marks,[],[]
    u=line/norm(line)
    v=np.array([-u[1],u[0]])
    offset=(p[1]-(p[33]+p[263])/2)/norm(line)
    # Heuristic pose checks, not a calibrated 3D pose estimate.
    if min(widths)/max(widths)<.70 or abs(offset@u)>.19 or not .10<offset@v<.75 or abs(u[1])>.35:
        return 'pose',marks,[],[]
    points=[]
    for lid,width,(center,radius),limit in zip(lids,widths,marks,limits):
        ear=(norm(lid[1]-lid[5])+norm(lid[2]-lid[4]))/(2*width)
        if ear<=limit:
            return 'closed',marks,[],[]
        pos,reason=highlight(gray,lid,center,radius)
        if pos is None:
            return reason,marks,[],[]
        points.append(pos)
    a,b=[np.array([u,v])@(pt-c)/width for pt,c,width in zip(points,centers,widths)]
    return 'candidate',marks,points,[*a,*b,norm(a-b)]

def tile(cv2,img,marks,points,t,reason):
    h,w=img.shape[:2]
    center=np.mean([c for c,r in marks],axis=0)
    span=max(40,norm(marks[1][0]-marks[0][0]))
    x,y=np.rint(center).astype(int)
    dx,dy=int(.95*span),int(.32*span)
    x0,y0=max(0,x-dx),max(0,y-dy)
    crop=img[y0:min(y+dy,h),x0:min(x+dx,w)]
    if not crop.size:
        return None
    clean=cv2.resize(crop,(450,150))
    marked=clean.copy()
    scale=np.array([450/crop.shape[1],150/crop.shape[0]])
    def xy(c):
        return tuple(np.rint((c-[x0,y0]+.5)*scale-.5).astype(int))
    for c,r in marks:
        cv2.ellipse(marked,xy(c),tuple(np.maximum(1,np.rint(scale*r).astype(int))),0,0,360,(255,220,45),1)
    for pt in points:
        cv2.drawMarker(marked,xy(pt),(0,255,100),cv2.MARKER_CROSS,10,1)
    strip=np.zeros((180,900,3),np.uint8)
    strip[30:]=np.hstack((clean,marked))
    cv2.putText(strip,f'{t/1000:.3f} s    {reason}',(12,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return strip

def main():
    import cv2
    import mediapipe as mp
    ap=argparse.ArgumentParser()
    ap.add_argument('--clip',default='c026')
    ap.add_argument('--folder',type=Path)
    args=ap.parse_args()
    local=Path('modules/eyes/local')
    folder=args.folder or max(local.glob('ear_*/adaptive_*/clips.csv'),key=lambda f:f.stat().st_mtime).parent
    cid=args.clip
    meta=next(r for r in rows(local/'manifest_local.csv') if r['clip_id']==cid)
    path=Path('/')/meta['relative_path']
    stats=next(r for r in rows(folder/'clips.csv') if r['clip_id']==cid)
    limits=[float(stats[k]) for k in ('right_threshold','left_threshold')]
    for f in (folder.parent).glob('frames_*.csv'):
        data=rows(f)
        if data and data[0]['clip_id']==cid:
            break
    else:
        raise SystemExit('Kare dosyası bulunamadı')
    if not path.is_file():
        raise SystemExit(f'Video bulunamadı: {path}')
    cap=cv2.VideoCapture(str(path))
    samples=[]
    counts=Counter()
    previews=[]
    due=0
    try:
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,max_num_faces=2) as mesh:
            for row in data:
                ok,img=cap.read()
                if not ok:
                    raise ValueError('Video ve kare tablosu uyuşmuyor')
                t=float(row['timestamp_ms'])
                if t<due:
                    continue
                due=(int(t//200)+1)*200
                result=mesh.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                faces=result.multi_face_landmarks or []
                reason='face_count'
                values=[]
                if len(faces)==1:
                    h,w=img.shape[:2]
                    p=np.array([(pt.x*w,pt.y*h) for pt in faces[0].landmark])
                    reason,marks,pts,values=measure(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),p,limits)
                    preview=tile(cv2,img,marks,pts,t,reason)
                    if preview is not None:
                        previews.append((reason=='candidate',t,preview))
                counts[reason]+=1
                samples.append([cid,t,reason,*(values or ['']*5)])
    finally:
        cap.release()
    out=folder/('pilot_'+cid+'_'+datetime.now().strftime('%H%M%S_%f'))
    out.mkdir()
    with (out/'candidates.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('clip_id timestamp_ms status right_x right_y left_x left_y candidate_distance'.split())
        writer.writerows(samples)
    print(cid,'| Örnek:',len(samples),'| Çift göz adayı:',counts['candidate'])
    print('Durumlar:',dict(counts))
    print('Yerel klasör:',out)
    chosen=[]
    for valid in (True,False):
        pool=[x for x in previews if x[0]==valid]
        n=min(len(pool),5 if valid else 7-len(chosen))
        if n:
            chosen.extend(pool[i] for i in np.linspace(0,len(pool)-1,n,dtype=int))
    if chosen:
        if not cv2.imwrite(str(out/'review.jpg'),np.vstack([x[2] for x in chosen])):
            raise OSError('Görsel yazılamadı')
        print('Önizleme: review.jpg')
    else:
        print('Göz önizlemesi oluşturulamadı.')
    print('Gözlük ve görünürlük elle kontrol edilene kadar adaylar doğrulanmamıştır.')

if __name__=='__main__':
    main()
