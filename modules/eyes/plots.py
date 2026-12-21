"""Local AV-Guard eye diagnostics. No training, labels or raw video required."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED, GRID = "#122D43", "#496177", "#DDE7EC"
TEAL, BLUE, GOLD = "#007F78", "#325CA8", "#BD5427"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":12, "text.color":INK,
                     "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":MUTED,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":GRID,"svg.fonttype":"none"})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(row, name):
    return float(row[name]) if row[name] else np.nan


def canvas(idx, title, subtitle, note, left=.105):
    fig = plt.figure(figsize=(12.8,7.2), facecolor="white")
    fig.text(.055,.928,"AV-GUARD   /   EYE ANALYSIS",color=TEAL,weight="bold",size=11)
    fig.text(.945,.928,f"{idx:02d}   /   07",ha="right",color=MUTED,size=11)
    fig.text(.055,.847,title,size=23,weight="bold")
    fig.text(.055,.791,subtitle,size=12,color=MUTED)
    fig.text(.055,.048,note,size=10.5,color=MUTED)
    ax = fig.add_axes([left,.188,.94-left,.535])
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8)
    ax.grid(axis="y",color=GRID,lw=.8)
    return fig,ax


def save(fig, out, slug):
    for ext in ("png","svg"):
        fig.savefig(out/f"{slug}.{ext}",dpi=220)
    plt.close(fig)
    print(slug,flush=True)


def timeline(out, frames, stats, events):
    cid=stats["clip_id"]
    t=np.array([float(r["timestamp_ms"])/1000 for r in frames])
    if len(t)<2 or np.any(np.diff(t)<=0):
        raise ValueError("Missing or unordered pilot timestamps")
    hits=[(float(r["onset_ms"])/1000,float(r["duration_ms"])/1000)
          for r in events if r["clip_id"]==cid]
    fig,ax=canvas(1,"Eye aspect ratio over time",f"{cid}   /   {len(hits)} adaptive blink candidates   /   Each shaded interval marks one detected closure.",
                  "Dashed lines show 65% of each eye’s 90th percentile EAR. Missing observations are left blank.")
    for start,d in hits:
        ax.axvspan(start,start+d,color="#FAD9A4",alpha=.6,lw=0)
    for side,color in [("left",TEAL),("right",BLUE)]:
        y=np.array([number(r,side+"_ear") for r in frames])
        gaps=np.where(np.diff(t)>.120001)[0]+1
        ax.plot(np.insert(t,gaps,np.nan),np.insert(y,gaps,np.nan),color=color,
                lw=1.45,label=side.capitalize()+" eye")
        limit=number(stats,side+"_threshold")
        if np.isfinite(limit):
            ax.axhline(limit,color=color,lw=1.35,ls="--",label=f"{side.capitalize()} threshold  {limit:.3f}")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),frameon=False,ncol=4,fontsize=10,borderaxespad=0)
    ax.set(xlim=(0,t[-1]),xlabel="Time (seconds)",ylabel="Eye aspect ratio")
    ax.set_ylim(bottom=0)
    save(fig,out,"01_ear_timeline")


def comparison(out, clips):
    pairs=[(number(r,"fixed_count"),number(r,"adaptive_count")) for r in clips]
    pairs=[p for p in pairs if np.isfinite(p).all()]
    counts=Counter(pairs)
    up=sum(b>a for a,b in pairs)
    down=sum(b<a for a,b in pairs)
    fig,ax=canvas(2,"How the threshold changes blink counts",
        f"{len(pairs)} paired clips   /   Adaptive count higher in {up}, lower in {down}, unchanged in {len(pairs)-up-down}.",
        "Each point represents a count pair. Numbers inside points indicate repeated pairs. Counts do not establish accuracy.")
    end=max([max(p) for p in counts]+[1])+2
    ax.grid(axis="x",color=GRID,lw=.8)
    ax.plot([0,end],[0,end],ls="--",color=MUTED,lw=1.25)
    for (a,b),n in counts.items():
        ax.scatter(a,b,s=84+62*(n-1),color=TEAL if b>a else GOLD if b<a else MUTED,
                   edgecolor="white",lw=.7,zorder=3)
        if n>1:
            ax.text(a,b,str(n),ha="center",va="center",color="white",size=8,zorder=4)
    ax.set(xlim=(-1,end),ylim=(-1,end),xlabel="Fixed threshold (0.21)  ·  candidates per clip",
           ylabel="Adaptive candidates per clip")
    ax.text(.02,.91,"More with adaptive",transform=ax.transAxes,color=TEAL,weight="bold")
    ax.text(.97,.06,"Fewer with adaptive",transform=ax.transAxes,ha="right",color=GOLD,weight="bold")
    save(fig,out,"02_thresholds")


def hist(out, idx, records, key, title, xlabel, unit, note, slug):
    vals=np.array([number(r,key) for r in records])
    vals=vals[np.isfinite(vals)]
    sub=f"{len(vals):,} of {len(records):,} {unit} with a measurement"
    if vals.size:
        sub+=f"   /   Median {np.median(vals):.2f}   /   Middle 50% from {np.percentile(vals,25):.2f} to {np.percentile(vals,75):.2f}"
    fig,ax=canvas(idx,title,sub,note)
    if vals.size:
        n=min(18,max(5,round(len(vals)**.5)))
        edges=np.linspace(max(0,vals.min()-.5),vals.max()+.5,n+1) if np.ptp(vals)==0 else n
        ax.hist(vals,bins=edges,color=BLUE if idx==4 else TEAL,edgecolor="white",lw=1.8)
        ax.axvline(np.median(vals),color="white",lw=4)
        ax.axvline(np.median(vals),color=GOLD,ls="--",lw=2.2,label="Median")
        ax.legend(frameon=False,loc="lower right",bbox_to_anchor=(1,1),borderaxespad=0)
    else:
        ax.text(.5,.5,"No eligible observations",transform=ax.transAxes,ha="center")
    ax.set(xlabel=xlabel,ylabel="Number of "+unit)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig,out,slug)


def bars(ax,labels,counts,total,colors):
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    y=np.arange(len(counts))
    ax.barh(y,[total]*len(y),height=.56,color="#EFF3F6")
    ax.barh(y,counts,height=.56,color=colors)
    ax.set_yticks(y,labels)
    ax.set(xlim=(0,total*1.34),ylim=(len(y)-.5,-.5))
    for i,n in enumerate(counts):
        ax.text(total*1.15,i,f"{n:,}",va="center",ha="right",weight="bold")
        ax.text(total*1.34,i,f"{n/total:.2%}",va="center",ha="right",color=MUTED)


def reflection(out,rows,status):
    n=len(rows)
    vals=[int(r["n_candidates"]) for r in rows]
    reviewed=sum(int(r["n_accepted"])>0 for r in rows)
    counts=[sum(x==0 for x in vals),sum(1<=x<=2 for x in vals),
            sum(3<=x<=4 for x in vals),sum(x>=5 for x in vals)]
    fig,ax=canvas(6,"Reflection candidates per window",
        f"{n:,} windows   /   {n-counts[0]:,} with a candidate   /   {reviewed:,} with a manually accepted reflection",
        "Each 2-second window is counted once. Adjacent windows overlap by 1.5 seconds. Candidate counts are unverified.",.23)
    bars(ax,["No candidates","1–2 candidates","3–4 candidates","5 or more"],counts,n,[MUTED,BLUE,BLUE,TEAL])
    save(fig,out,"06_reflection_coverage")
    labels={"dim":"Below brightness threshold","pose":"Head pose","closed":"Eye closure",
            "small":"Small eye or iris","single_pixel":"Isolated pixels","ambiguous":"Competing highlights",
            "face_count":"Face count other than one","few_pixels":"Insufficient iris area","glare":"Broad glare",
            "border":"Iris at frame edge","geometry":"Eye geometry"}
    total=sum(status.values())
    rejected=total-status["candidate"]
    fig,ax=canvas(7,"Why samples lacked a bilateral candidate",
        f"{total:,} sampled frames   /   {status['candidate']:,} candidate pairs   /   {rejected:,} excluded samples",
        "Percentages use all excluded samples. Each sample records the first failed check, so additional causes may be present.",.32)
    reasons=[(labels.get(k,k),v) for k,v in status.most_common() if k!="candidate"]
    if reasons:
        bars(ax,[k for k,v in reasons],[v for k,v in reasons],rejected,[GOLD]+[MUTED]*(len(reasons)-1))
    else:
        ax.text(.5,.5,"No exclusions",ha="center",transform=ax.transAxes)
    save(fig,out,"07_exclusions")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quality_dir",type=Path)
    parser.add_argument("--clip",default="c026")
    args=parser.parse_args()
    quality=args.quality_dir
    folder=quality.parent
    clips=read(folder/"clips.csv")
    events=read(folder/"events.csv")
    rows=read(quality/"coverage.csv")
    ids={r["clip_id"] for r in clips}
    keys=[(r["clip_id"],int(r["start_ms"])) for r in rows]
    expected=[(r["clip_id"],int(r["start_ms"])) for r in read(folder/"windows.csv")]
    if len(ids)!=len(clips) or len(keys)!=len(set(keys)) or sorted(keys)!=sorted(expected) or {k[0] for k in keys}!=ids:
        raise ValueError("Klip veya pencere anahtarları uyuşmuyor")
    stats=next(r for r in clips if r["clip_id"]==args.clip)
    if Counter(r["clip_id"] for r in events)!=Counter({r["clip_id"]:int(r["adaptive_count"] or 0) for r in clips}):
        raise ValueError("Olay sayıları klip özetiyle uyuşmuyor")
    status=Counter()
    for cid in sorted(ids):
        paths=list(folder.glob(f"pilot_{cid}_*/candidates.csv"))
        if len(paths)!=1:
            raise ValueError(f"{cid}: tek candidates.csv bekleniyor")
        status.update(r["status"] for r in read(paths[0]))
    if status["candidate"]!=len(read(quality/"review.csv")):
        raise ValueError("Aday sayıları uyuşmuyor")
    frames=[]
    for path in folder.parent.glob("frames_*.csv"):
        with path.open(encoding="utf-8-sig",newline="") as f:
            if next(csv.DictReader(f),{}).get("clip_id")==args.clip:
                frames=read(path)
                break
    out=quality/datetime.now().strftime("figures_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    timeline(out,frames,stats,events)
    comparison(out,clips)
    hist(out,3,clips,"blink_rate_per_min","Blink candidates per visible minute","Candidates per minute","clips",
         "Rates use visible time in each clip. Short clips may produce variable rate estimates.","03_blink_rate")
    hist(out,4,events,"duration_ms","Duration of detected closures","Closure duration (ms)","events",
         "Each event is counted once, even across overlapping windows. The detector accepts durations of 50–500 ms.","04_duration")
    hist(out,5,clips,"ibi_cv","Variability of time between blinks","Inter-blink interval coefficient of variation","clips",
         "Sample standard deviation divided by the mean interval. At least two valid intervals are required. Gaps are excluded.","05_irregularity")
    reflection(out,rows,status)
    print(f"{len(clips)} klip | {len(events)} olay | {len(rows)} pencere | 7 PNG + 7 SVG")
    print(out)


if __name__=="__main__":
    main()
