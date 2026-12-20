"""One shared time grid. Each module owns its own predictions."""
import csv
from pathlib import Path

from fusion import fuse

BRANCHES = ('av', 'eyes', 'audio')
HEADER = ['clip_id', 'start_ms', 'score', 'quality']


def grid(duration_ms):
    """Complete 2 s windows starting every half second."""
    if duration_ms < 2000:
        raise ValueError('Clip shorter than one window')
    return range(0, duration_ms - 1999, 500)


def read_branch(path, clip, starts):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.reader(f)
        if next(rows, []) != HEADER:
            raise ValueError(f'{path}: wrong header')
        values = []
        for start, row in zip(starts, rows, strict=True):
            name, ms, score, quality = row
            s, q = float(score), float(quality)
            if name != clip or int(ms) != start:
                raise ValueError(f'{path}: expected {clip} at {start} ms')
            if not (0 <= s <= 1 and 0 <= q <= 1) or (q == 0 and s != 0):
                raise ValueError(f'{path}: invalid score or quality')
            values.append((s, q))
        return values


def combine(root, clip, duration_ms):
    starts = grid(duration_ms)
    values = [read_branch(root / branch / f'{clip}.csv', clip, starts) for branch in BRANCHES]
    scores = [[pair[0] for pair in row] for row in zip(*values)]
    quality = [[pair[1] for pair in row] for row in zip(*values)]
    return fuse(scores, quality)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('clip')
    parser.add_argument('duration_ms', type=int)
    parser.add_argument('--root', type=Path, default=Path('outputs'))
    parser.add_argument('--branch', choices=BRANCHES)
    args = parser.parse_args()
    if args.branch:
        data = read_branch(args.root/args.branch/f'{args.clip}.csv', args.clip, grid(args.duration_ms))
        print(args.branch, len(data), 'windows, usable:', sum(q>0 for _,q in data))
    else:
        _, score, start = combine(args.root, args.clip, args.duration_ms)
        print('score:',score,'window start (s):',start)
