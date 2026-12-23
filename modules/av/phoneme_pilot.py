"""Single-clip B1 pilot, independent of masks and reference clips.

PowerShell, repository root:
  python -m modules.av.phoneme_pilot --self-test
  python -m modules.av.phoneme_pilot
Optional dependencies: torch>=2.6, transformers>=4.55,<5
Data layout: outputs/pilot29/{audio/<clip>.wav,<clip>_mar.csv,summary.csv}.
One row per clip in summary.csv with clip and duration_s. Audio sample zero
must match video time zero. Use --root and --clips for other prepared clips.
Review: save corrected time_ms,phoneme files under a private folder, then
pass --review-dir PATH. Never adjust sound timestamps by looking at MAR.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import wave
import numpy as np
from .baselines import compare, b1, windows
from contract import HEADER, grid, read_branch

MODEL = 'facebook/wav2vec2-lv-60-espeak-cv-ft'
RATE = 16000


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_wav(path):
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1, 2, RATE) or f.getcomptype() != 'NONE':
            raise ValueError('Need 16 kHz mono PCM16 WAV')
        return np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype('float32') / 32768


def decode(ids, probabilities, labels, kernels, strides, duration_ms):
    # CTC greedy collapse: equal tokens separated by blank remain separate.
    step, width = 1, 1
    for k, s in zip(kernels, strides, strict=True):
        width += (k-1)*step
        step *= s
    events = []
    i = 0
    while i < len(ids):
        j = i+1
        while j < len(ids) and ids[j] == ids[i]:
            j += 1
        phone = labels.get(int(ids[i]))
        if phone in ('p','b','m'):
            peak = i + int(np.argmax(probabilities[i:j]))
            # Acoustic emission peak, not an exact phoneme boundary.
            ms = round(1000*(peak*step+(width-1)/2)/RATE)
            if 0 <= ms < duration_ms:
                events.append((ms, phone, float(probabilities[peak])))
        i = j
    return events


def make_recognizer():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, weights_only=True).eval()
    rev = getattr(model.config, '_commit_hash', None) or 'main'
    proc = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, revision=rev)
    vocab = json.loads(Path(hf_hub_download(MODEL, 'vocab.json',revision=rev)).read_text(encoding='utf-8'))
    labels = {vocab[p]:p for p in ('p','b','m')}
    print('Checkpoint:', MODEL, rev, '| CPU')

    def recognize(samples, duration):
        if len(samples)<RATE//2 or float(np.std(samples))<1e-6:
            return []
        values = proc(samples, sampling_rate=RATE, return_tensors='pt').input_values
        with torch.inference_mode():
            logits = model(input_values=values).logits[0]
            probs, ids = logits.softmax(-1).max(dim=-1)
        return decode(ids.tolist(),probs.tolist(),labels,model.config.conv_kernel,
                      model.config.conv_stride,duration)
    return recognize


def measure(out, name, duration, frames, events):
    source = [(t,p) for t,p,_ in events]
    if any(p not in ('p','b','m') or not 0<=t<duration for t,p in source):
        raise ValueError('Bad phone or timestamp in '+name)
    if len(set(t for t,_ in source))!=len(source):
        raise ValueError('Duplicate timestamps in '+name)
    # Existing AV heuristic. Independent single-video score, no reference shift.
    matches = compare(frames, source, .05, 120)
    write(out/'events'/f'{name}.csv',['time_ms','phoneme'],source)
    write(out/'details'/f'{name}.csv',
          ['time_ms','phoneme','ctc_peak','min_mar','min_offset_ms','mismatch','coverage'],
          [(r[0],r[1],event[2],*r[2:]) for r,event in zip(matches,events,strict=True)])
    file = out/'av'/f'{name}.csv'
    write(file,HEADER,windows(name,duration,matches))
    rows = read_branch(file,name,grid(duration))
    valid = [r for r in matches if r[4] is not None]
    score = b1(matches)
    usable = sum(q>0 for _,q in rows)
    print(name, '| events',len(events),'| measured',len(valid),'| mismatches',
          sum(r[4] for r in valid),'| B1',round(score,4) if valid else 'NA',
          '| windows',usable,'/',len(rows))
    return [name,'pilot',score,int(score is not None)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('outputs/pilot29'))
    parser.add_argument('--clips',nargs='+',default=['original','fake'])
    parser.add_argument('--review-dir',type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        import tempfile
        e=decode([0,18,18,0,18,13,26],[1,.6,.9,1,.8,.9,.8],
                 {18:'p',13:'m',26:'b'},[10,3,3,3,3,2,2],[5,2,2,2,2,2,2],100)
        assert [(t,p) for t,p,_ in e]==[(52,'p'),(92,'p')]
        with tempfile.TemporaryDirectory() as tmp:
            frames=[(t,.02 if t==1000 else .2) for t in range(0,4000,40)]
            assert measure(Path(tmp),'test',4000,frames,[(1000,'m',.8),(3000,'b',.9)])[2]==.5
            assert measure(Path(tmp),'empty',4000,frames,[])[2] is None
        print('Self-test OK (synthetic, no model inference)')
        return
    root=args.root
    durations={r['clip']:round(float(r['duration_s'])*1000) for r in read(root/'summary.csv')}
    mode='reviewed' if args.review_dir else 'auto'
    out=root/'phonemes'/mode
    results=[]
    recognize=None
    for name in args.clips:
        if not re.fullmatch('[A-Za-z0-9_-]+',name):
            raise ValueError('Invalid clip ID')
        duration=durations[name]
        frames=[(int(r['time_ms']),float(r['mar']) if r['mar'] else None)
                for r in read(root/f'{name}_mar.csv')]
        if duration<2000 or not frames or frames[-1][0]>=duration:
            raise ValueError('Check duration and MAR timestamps')
        if args.review_dir:
            events=sorted((int(r['time_ms']),r['phoneme'].strip().lower(),None)
                          for r in read(args.review_dir/f'{name}.csv'))
        else:
            samples=read_wav(root/'audio'/f'{name}.wav')[:duration*16]
            if recognize is None:
                recognize=make_recognizer()
            events=recognize(samples,duration)
        results.append(measure(out,name,duration,frames,events))
    write(out/'B1_pilot.csv',['clip_id','fold','score','available'],results)
    print('Results:',out.resolve())


if __name__=='__main__':
    main()
