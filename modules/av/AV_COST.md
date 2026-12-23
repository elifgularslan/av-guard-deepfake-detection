# Single-clip AV cost · experimental v1

Run from the repository root after pilot29 and phoneme_pilot. The first command uses saved MAR and automatic event CSVs. No model downloads are needed for that mode.

    python -m modules.av.av_cost
    python -m unittest modules.av.test_av_cost -v

For a separate batch, supply the four-column feature inventory. The root must contain DIP_Dataset. This mode requires the same FFmpeg, MediaPipe, Face Landmarker and Wav2Vec2 setup as the pilots. It reuses the PCM decoder from syncnet_b2, without running SyncNet. It is not a B2 batch run.

    python -m modules.av.av_cost --inventory data/AVGuard_Features_54.csv --root data

Pilot results are in outputs/pilot29/av_cost, batch results in outputs/av_cost_batch. Use --out to select a fresh directory. A run is complete only after summary.csv is written successfully. Keep outputs private. These are pre-fusion features without fold assignments.

## Design

Only the input clip is used. Compute the 10th and 90th percentiles of valid MAR values in the clip. For each /p,b,m/ CTC peak t, inspect frames u within ±200 ms. Normalize the opening as clip((MAR(u) − P10)/(P90 − P10), 0, 1). Select the frame minimizing

    cost = 0.65 × normalized opening + 0.35 × abs(u − t) / 200 ms

A closed mouth far from the sound incurs a time penalty. Positive offset means the chosen image follows the acoustic peak. A CTC peak is only an estimate of acoustic timing. Full-clip percentiles require offline processing. The constants are provisional design choices, not learned or calibrated.

No event is measured with fewer than 10 valid frames in the clip, MAR spread below 0.02, fewer than 3 valid local frames, local coverage below 60%, a local gap over 100 ms or no bracketing frames. Event quality is the valid local fraction times the covered time span divided by 400 ms, capped at 1. Each 2 s window advances by 500 ms. Its score is a quality-weighted event mean. Its quality is the mean event quality including missing events times min(1, measured events / 2). Empty windows use 0,0. Video scores use each measured event once, independent of window overlap. B1 retains the fixed 0.05 and ±120 ms pilot rule.

## Limits

No mask, paired reference, method, absolute clip position or class label is a feature. Weak phoneme recognition, mouth occlusion and per-clip normalization can hide errors. The selected p/b/m events still need independent annotation checks. Do not tune on Video 29 or treat cost as a probability. Compare with B1/B2/B3 on held-out groups and report missing decisions.
