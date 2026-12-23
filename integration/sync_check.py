"""Evaluate a fixed SyncNet blend on archived group-held-out scores."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .prepare import index, split

METHODS = ('B2', 'weighted', 'without_av')


def read_scores(path, meta):
    scores = {name: {} for name in METHODS}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            method = row['method']
            if method not in scores:
                continue
            clip = row['clip_id']
            if clip not in meta or clip in scores[method]:
                raise ValueError(f'Unknown or duplicate {method} row for {clip}')
            expected = meta[clip]
            if (row['fold'], row['visual_fake']) != (expected['fold'], expected['visual_fake']):
                raise ValueError(f'Fold or target mismatch for {clip}')
            value, threshold = float(row['score']), float(row['threshold'])
            if not all(map(math.isfinite, (value, threshold))):
                raise ValueError('Missing or nonfinite score')
            if method != 'B2' and (not 0 <= value <= 1 or threshold != 0.5):
                raise ValueError('Unexpected fusion score or threshold')
            if method == 'B2' and value > 0:
                raise ValueError('B2 expects negative confidence')
            if row['prediction'] != str(int(value >= threshold)):
                raise ValueError(f'Inconsistent decision for {clip}')
            scores[method][clip] = (value, int(row['prediction']))
    if any(set(rows) != set(meta) for rows in scores.values()):
        raise ValueError('Incomplete V6 scores')
    return scores


def held_out_sync(x, y, folds, groups):
    predictions = np.empty(len(y))
    for fold in np.unique(folds):
        test = folds == fold
        if set(groups[test]) & set(groups[~test]):
            raise ValueError('Source group crosses folds')
        if len(np.unique(y[~test])) != 2:
            raise ValueError('Both training classes required')
        # Default unit regularization avoids passing the deprecated C keyword.
        model = make_pipeline(StandardScaler(), LogisticRegression(solver='lbfgs', max_iter=1000))
        model.fit(x[~test, None], y[~test])
        predictions[test] = model.predict_proba(x[test, None])[:, 1]
    return predictions


def run(decisions, manifest, output):
    meta = index(manifest.read_text(encoding='utf-8-sig'))
    split(meta)
    data = read_scores(decisions, meta)
    keys = sorted(meta)
    y = np.array([int(meta[k]['visual_fake']) for k in keys])
    folds = np.array([meta[k]['fold'] for k in keys])
    groups = np.array([meta[k]['group_id'] for k in keys])
    scores = {m: np.array([data[m][k][0] for k in keys]) for m in METHODS}
    pred = {m: np.array([data[m][k][1] for k in keys]) for m in METHODS}
    sync = held_out_sync(scores['B2'], y, folds, groups)
    scores['blend'] = (scores['weighted'] + sync) / 2
    pred['blend'] = (scores['blend'] >= 0.5).astype(int)
    print('method        correct  FP  FN      F1       AUC')
    for name, p in pred.items():
        tn, fp, fn, tp = confusion_matrix(y, p).ravel()
        print(f'{name:12} {tn+tp:4} {fp:5} {fn:3} {f1_score(y,p):9.6f} {roc_auc_score(y,scores[name]):9.6f}')
    delta = (pred['blend'] == y).astype(int) - (pred['weighted'] == y).astype(int)
    print('Corrected:', sum(delta == 1), 'New errors:', sum(delta == -1))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('x', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['clip_id','fold','label','weighted','sync_lr','blend','delta'])
        writer.writerows(zip(keys,folds,y,scores['weighted'],sync,scores['blend'],delta))
    return scores['blend']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('decisions', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path('local/v6/manifest.csv'))
    args = parser.parse_args()
    run(args.decisions, args.manifest, args.output)
