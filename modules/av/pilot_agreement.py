"""Pilot 29: event agreement, not deepfake detection accuracy."""
import argparse
import csv
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def events(path, duration):
    rows = sorted((int(r["time_ms"]), r["phoneme"].strip().lower()) for r in read(path))
    if not rows or len(set(t for t,_ in rows)) != len(rows):
        raise ValueError(f"Empty or duplicate timestamps: {path}")
    if any(not 0 <= t < duration or p not in ("p","b","m") for t,p in rows):
        raise ValueError(f"Invalid time or phone: {path}")
    return rows

def match(manual, auto, tolerance):
    """Maximize same-phone matches, then minimize absolute error, in time order."""
    dp = [[(0,0,()) for _ in range(len(auto)+1)] for _ in range(len(manual)+1)]
    for i,(t,p) in enumerate(manual,1):
        for j,(u,q) in enumerate(auto,1):
            best = max(dp[i-1][j], dp[i][j-1])
            if p == q and abs(u-t) <= tolerance:
                n,neg,path = dp[i-1][j-1]
                best = max(best,(n+1,neg-abs(u-t),path+((i-1,j-1),)))
            dp[i][j] = best
    return dp[-1][-1][2]

def check():
    assert match([(100,"p")],[(110,"b")],80)==()
    assert match([(100,"p")],[(180,"p")],80)==((0,0),)
    assert match([(100,"m"),(140,"m")],[(130,"m")],80)==((1,0),)
    assert match([(100,"b"),(180,"b")],[(30,"b"),(110,"b")],80)==((0,0),(1,1))
    assert match([(100,"b")],[(181,"b")],80)==()
    print("5 matching checks passed")

def run(root):
    summaries = [["clip","tolerance_ms","manual","automatic","matched","manual_only","auto_only",
                  "manual_match_fraction","auto_match_fraction","median_abs_ms","median_auto_minus_manual_ms"]]
    details = [["clip","phoneme","manual_ms","auto_ms","auto_minus_manual_ms","status_at_80ms"]]
    for r in read(root/"summary.csv"):
        clip = r["clip"]
        if clip not in ("original","fake"):
            raise ValueError("Expected original and fake")
        d = round(float(r["duration_s"])*1000)
        h = events(root/"manual"/(clip+".csv"),d)
        a = events(root/"phonemes"/"auto"/"events"/(clip+".csv"),d)
        for tol in (40,80,120):
            pairs = match(h,a,tol)
            errors = [a[j][0]-h[i][0] for i,j in pairs]
            n = len(errors)
            row = [clip,tol,len(h),len(a),n,len(h)-n,len(a)-n,round(n/len(h),4),round(n/len(a),4),
                   median(map(abs,errors)) if n else "", median(errors) if n else ""]
            summaries.append(row)
            print(clip,tol,"ms | matched",n,"manual",len(h),"auto",len(a),"median absolute ms",row[-2])
            if tol == 80:
                mapping = dict(pairs)
                for i,(t,p) in enumerate(h):
                    if i in mapping:
                        u = a[mapping[i]][0]
                        details.append([clip,p,t,u,u-t,"matched"])
                    else:
                        details.append([clip,p,t,"","","manual_only"])
                for j,(u,p) in enumerate(a):
                    if j not in mapping.values():
                        details.append([clip,p,"",u,"","auto_only"])
    if sorted(row[0] for row in summaries[1:]) != ["fake"]*3+["original"]*3:
        raise ValueError("Both clips required")
    out = root/"agreement"
    out.mkdir(exist_ok=True)
    with ZipFile(out/"Pilot29_Agreement.zip","w",ZIP_DEFLATED) as z:
        for name,rows in [("agreement.csv",summaries),("matches80.csv",details)]:
            with (out/name).open("w",encoding="utf8",newline="") as f:
                csv.writer(f).writerows(rows)
            z.write(out/name,name)
    print(out/"Pilot29_Agreement.zip")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--root",type=Path,default=Path("outputs/pilot29"))
    args=parser.parse_args()
    if args.self_test:
        check()
    else:
        run(args.root)
