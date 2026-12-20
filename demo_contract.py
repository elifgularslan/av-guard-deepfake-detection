"""Check integration with synthetic values only. No video or model required."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from contract import HEADER, grid, combine


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, score, quality in [('av',.9,1), ('eyes',0,0), ('audio',.7,1)]:
            (root/name).mkdir()
            with (root/name/'pilot.csv').open('w',newline='') as f:
                w = csv.writer(f)
                w.writerow(HEADER)
                for t in grid(15000):
                    w.writerow(['pilot',t,score if 4000<=t<9000 else .1*quality,quality])
        curve, score, start = combine(root,'pilot',15000)
        assert len(curve)==27 and abs(score-.8)<1e-6 and start==4
        print('Synthetic test only | 27 windows | score 0.80 | start 4.0 s')


if __name__ == '__main__':
    main()
