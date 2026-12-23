"""Local SyncNet demonstration for new clips. No fusion or probability estimate."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import webbrowser

from integration.evaluate import cutoff, load, scores
from integration.prepare import index, split
from . import app


def fit(root):
    meta = index((root/'local/v6/manifest.csv').read_text(encoding='utf-8-sig'))
    split(meta)
    values = scores(load(root/'outputs/v6/baselines/B2.csv'), meta)
    if any(x is None or x > 0 for x in values.values()):
        raise ValueError('Expected 52 valid negative-confidence B2 scores')
    threshold = cutoff([int(meta[k]['visual_fake']) for k in values], list(values.values()))
    if threshold is None:
        raise ValueError('Both classes are required')
    return -threshold


def decide(sync, limit):
    if not sync or sync.get('boundary', 1):
        return None
    value = float(sync['confidence'])
    if not math.isfinite(value) or value < 0:
        return None
    return value <= limit


def annotate(html, limit):
    marker = 'const d='
    if marker not in html or '<section>' not in html or 'id="b2-result"' in html:
        raise ValueError('Expected an unmodified AVGuard Live v1 report')
    data, _ = json.JSONDecoder().raw_decode(html.partition(marker)[2])
    sync = data.get('sync')
    pred = decide(sync, limit)
    if pred is None:
        label = 'Karar yok'
        reason = ('Arama sınırına ulaşıldı.' if sync else
                  'Geçerli SyncNet ölçümü bulunamadı. Tam modu deneyin.')
        color = '#4d6374'
    else:
        label = 'Değiştirilmiş tahmini' if pred else 'Orijinal tahmini'
        relation = '≤' if pred else '>'
        reason = f"SyncNet güveni {sync['confidence']:.4f} {relation} {limit:.4f} (eşik)"
        color = '#9c421d' if pred else '#007067'
    banner = f"""<article id="b2-result" style="margin-bottom:16px;border-left:6px solid {color}">
    <b style="color:{color};font-size:21px">B2 · {label}</b>
    <div style="margin:6px 0">{reason}</div>
    <small>Tek model · Eşik 52 geliştirme klibinde F1 ile belirlendi. Video29 hariç.
    Bu karar ses–dudak eşleşmesine dayanır. Üçlü füzyon, sahtecilik olasılığı veya kimlik doğrulaması içermez.</small></article>"""
    return html.replace('<section>', banner+'<section>', 1)


def show(html, limit):
    page = annotate(html, limit)
    out = app.ROOT/'outputs/live_demo'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=out,
                                     suffix='.html', prefix='b2_', delete=False) as f:
        f.write(page)
    print(f.name)
    webbrowser.open(Path(f.name).as_uri())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path, nargs='?')
    parser.add_argument('--report', type=Path, help='Your own locally generated v1 report')
    args = parser.parse_args()
    limit = fit(app.ROOT)
    print(f'B2 confidence threshold = {limit:.6f}', flush=True)
    if args.report:
        if args.video:
            parser.error('Choose either --report or video')
        path = args.report.resolve(strict=True)
        if path.parent != (app.ROOT/'outputs/live_demo').resolve() or not path.match('demo_*.html'):
            parser.error('Use your own outputs/live_demo/demo_*.html')
        show(path.read_text(encoding='utf8'), limit)
        return
    video = args.video
    if video is None:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        pick = filedialog.askopenfilename(title='AV-Guard | B2', initialdir=app.ROOT/'data/pilot29',
                                          filetypes=[('Video','*.mp4 *.mov *.webm')])
        window.destroy()
        if not pick:
            return
        video = Path(pick)
    app.run(video.resolve(strict=True), app.EYES, True, limit=limit)


if __name__ == '__main__':
    main()
