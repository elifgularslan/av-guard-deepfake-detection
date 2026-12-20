"""Pilot adaptation of Agarwal & Farid. All timestamps in video-relative ms."""
from bisect import bisect_left, bisect_right
from statistics import mean
from math import isfinite
from contract import grid


def compare(frames, events, threshold, radius=120):
    """Match each annotated sound to the smallest inner lip gap near it."""
    if not 0 < threshold < 1 or radius <= 0:
        raise ValueError("Invalid closure parameters")
    times = [t for t, _ in frames]
    if not times or any(a >= b for a,b in zip(times,times[1:])):
        raise ValueError("Expected increasing frame timestamps")
    result = []
    for t, phone in events:
        if phone not in ('p','b','m'):
            raise ValueError('Expected p, b or m')
        region = frames[bisect_left(times,t-radius):bisect_right(times,t+radius)]
        good = [(ms,g) for ms,g in region if g is not None and isfinite(g)]
        if len(good)<3 or len(good)*2 < len(region) or not good[0][0]<=t<=good[-1][0]:
            result.append((t, phone, None, None, None, 0.0))
            continue
        ms, gap = min(good, key=lambda pair:(pair[1],abs(pair[0]-t)))
        result.append((t,phone,gap,ms-t,int(gap>threshold),len(good)/len(region)))
    return result


def windows(clip, duration, matches, radius=120):
    """Pilot heuristic. B1 counts mismatches separately from the AV score."""
    for start in grid(duration):
        part = [r for r in matches if start<=r[0]<start+2000]
        valid = [r for r in part if r[4] is not None]
        if not valid:
            yield clip,start,0,0
            continue
        # An absent closure is maximally suspicious. Otherwise use nearest minimum lag.
        score = mean(1.0 if r[4] else min(1,abs(r[3])/radius) for r in valid)
        quality = sum(r[5] for r in valid)/len(part)
        yield clip,start,round(score,6),round(quality,6)


def b1(matches):
    flags = [r[4] for r in matches if r[4] is not None]
    return mean(flags) if flags else None
