# AV-Guard

**Project 12 · AI Audio-Visual Matching for “Grandparent Scam” Ransom and Extortion Videos**

Sakarya University · Image Processing · Serranur Türkoğlu, Ezgi Yağız and Elif Gül Arslan

AV-Guard looks for signs of manipulation in talking-head video. It compares speech sounds with lip movements, tracks blinks and measures acoustic changes. The motivating scenario is a distress video impersonating a relative. The system cannot verify a speaker's identity, establish voice cloning or determine fraudulent intent.

**V6 result.** Quality-weighted fusion classified **44 of 52 clips correctly** across five grouped folds. It flagged four originals and missed four manipulated clips. Removing the audio-visual branch improved F1 from 0.8462 to 0.8772, with two more false alarms and three fewer misses.

[Quick start](#quick-start) · [Method](#method) · [Results](#results) · [Local demo](#local-demo) · [Reproduce the evaluation](#reproduce-the-evaluation) · [Limitations](#limitations)

## Quick start

Use Windows PowerShell from the repository root. The synthetic check needs only Python and NumPy. It runs without videos, learned weights or a GPU.

```powershell
git clone https://github.com/EzgiYz/av-scam-detection.git
Set-Location av-scam-detection
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py demo_contract.py
```

Expected output from the synthetic check

```text
Synthetic test only | 27 windows | score 0.80 | start 4.0 s
```

For the evaluation tools, install the scientific dependencies and run the focused tests.

```powershell
& $py -m pip install -r modules/audio/requirements.txt
& $py -m unittest integration.test_sync_check live_demo.test_fusion_demo -v
```

For full video processing, follow the [environment guide](integration/ENVIRONMENTS.md). Keep the main environment and the legacy FaceMesh environment separate. Confirm that FFmpeg and FFprobe are on PATH. Run the full suite after setup.

```powershell
ffmpeg -version
ffprobe -version
& $py -m unittest discover -v
```

The team ran all 107 tests successfully on Windows at commit `47f63d8`. Other environments may skip FaceMesh tests. The small clip counts and missing-class warnings printed by some tests refer to test fixtures.

## Method

All branches use complete two-second windows starting every 500 ms. Each branch provides a score and a quality value per window. The positive class is a manipulated video.

| Branch | What it measures | Implementation |
|---|---|---|
| Audio-visual (AV) | How closely lip closure matches acoustic peaks for /p/, /b/ and /m/ | [AV cost](modules/av/av_cost.py) · [Phoneme timing](modules/av/phoneme_pilot.py) |
| Eyes | Blink counts and durations from adaptive eye aspect ratio (EAR) thresholds | [Blink extraction](modules/eyes/adaptive.py) · [Fold-specific scoring](integration/eye_oof.py) |
| Audio | Changes in cepstral dynamics and spectral energy using 128 features and logistic regression | [Features](modules/audio/features.py) · [Training](modules/audio/run.py) |

### Lip timing

Wav2Vec2 estimates acoustic event times. MediaPipe landmarks give the mouth aspect ratio (MAR). For each peak at time $t$, the algorithm searches valid frames $u$ within 200 ms on either side. It minimizes

$$
C(t,u) = 0.65 \\, \\mathrm{MAR}_{\\mathrm{norm}}(u) + 0.35 \\, \\frac{|u-t|}{200\\,\\mathrm{ms}}.
$$

The first term penalizes an open mouth. The second penalizes a closure far from the acoustic peak. The clip's 10th and 90th MAR percentiles define the normalization range. The search rejects unreliable tracking intervals. Of 781 detected peaks, 778 passed the measurement rules. This measures coverage. Independent phoneme recognition accuracy remains unknown.

### Quality-weighted fusion

For each window $t$, [fusion.py](fusion.py) combines the available branch scores $s_b$ using their quality values $q_b$.

$$
S_t = \\frac{\\sum_b q_{b,t}s_{b,t}}{\\sum_b q_{b,t}}.
$$

A branch with zero quality contributes nothing. If all qualities are zero, the window is missing. For the V6 clips, the algorithm averages the valid scores in each block of ten consecutive windows, requiring at least eight valid observations. Ten starts span 4.5 seconds and cover 6.5 seconds of media. The highest block average becomes the clip score. Scores at or above 0.50 indicate manipulation. The score is not a calibrated probability.

SyncNet is evaluated separately. The primary fusion uses the team's AV cost, blink and audio branches. Masks, reference videos and manipulation method labels are excluded from the fusion inputs.

## Results

The collection contains 27 original–manipulated pairs. The Video29 development pair was excluded from evaluation. The remaining **26 pairs** include 14 VideoReTalking and 12 Wav2Lip edits. Known source and person identifiers stay within one fold. Two cross-matched sources share a group, giving 25 groups across five folds. Metrics count clips. The 1,959 overlapping windows are not independent test examples.

### Literature-based comparisons

All numbers below were measured on the same 52 clips using project adaptations of the cited methods.

| Method | Correct | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| B1 · Phoneme–viseme mismatch | 30/52 | 57.69% | 0.5435 | 0.9615 | 0.6944 | 0.5370 |
| B2 · SyncNet | 34/52 | 65.38% | 0.6053 | 0.8846 | 0.7188 | 0.7101 |
| B3 · LFCC–GMM | 41/52 | 78.85% | 0.8261 | 0.7308 | 0.7755 | 0.8979 |
| **AV-Guard · Quality-weighted fusion** | **44/52** | **84.62%** | **0.8462** | **0.8462** | **0.8462** | **0.8905** |

B1 counts missed closures near bilabial sounds. B2 uses negative SyncNet confidence. Their thresholds are selected on the other four folds. B3 uses a zero threshold on the modified-versus-reference log-likelihood difference. Fusion achieved the highest F1 in this table. B3 achieved the highest ROC AUC.

### What each branch contributes

| Configuration | Correct | False alarms | Misses | F1 |
|---|---:|---:|---:|---:|
| Equal weights | 43/52 | 4 | 5 | 0.8235 |
| Quality weights | 44/52 | 4 | 4 | 0.8462 |
| Without AV | 45/52 | 6 | 1 | 0.8772 |
| Without eyes | 44/52 | 4 | 4 | 0.8462 |
| Without audio | 25/52 | 5 | 22 | 0.2286 |
| Exploratory fusion + SyncNet | 43/52 | 6 | 3 | 0.8364 |

Audio had the largest effect on this collection. On the 48 clips with sufficient coverage for every single-branch rolling comparison, audio alone reached F1 0.9057 and full fusion reached 0.8627. These results do not establish that adding more branches improves performance. The [pilot and SyncNet analysis](docs/PILOT_AND_SYNC.md) explains the extra comparison and its errors.

## Local demo

The commands below require private media and model files. Use your own trusted local reports. Each command writes a new HTML file under `outputs/live_demo/` and opens it in a browser.

| Mode | Inputs beyond the software environments |
|---|---|
| Fast measurements | Local video, FaceMesh worker and `local/face_landmarker.task` |
| B2 decision | Also requires `local/syncnet_python/SyncNetModel.py`, `local/syncnet_v2.model`, `local/v6/manifest.csv` and `outputs/v6/baselines/B2.csv` |
| Fusion replay | A B2 report and private model directory with five audio models, eye models and pilot timing data |

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m live_demo.app data/pilot29/original.mp4 --fast
& $py -m live_demo.decision data/pilot29/fake.mp4
```

Copy the HTML path printed by the second command when prompted below. Point the model directory to your private pilot package.

```powershell
$report = Read-Host "Local B2 HTML path"
$models = "$HOME\Downloads\AVGuard_Pilot23\models"
& $py -m live_demo.fusion_demo $report --models $models --pilot
```

The pilot reuses archived phoneme timestamps and facial measurements from the report. Audio features are recomputed. For a new clip, omit `--pilot` and provide the local Wav2Vec2 model cache. The demonstration averages five audio and five eye models and requires all three branches to contribute in the selected interval. Its performance has not been independently measured.

On Video29, B2 correctly classified both clips. Fusion scored the original 0.3881 and the edit 0.4751, missing the edit at 0.50. The team retained the threshold. See [video controls](live_demo/README.md) and [B2 calibration](live_demo/B2_DEMO.md).

## Reproduce the evaluation

The following workflow recomputes fusion and metrics from archived fold predictions. It requires the private V6 manifest, AV and eye predictions under `outputs/v6`, and the matching audio archive. It does not retrain the branches. Choose a fresh output directory on each run.

```powershell
$py = ".\.venv\Scripts\python.exe"
$manifest = ".\local\v6\manifest.csv"
$audio = "$HOME\Downloads\Audio_Results_52.zip"
$run = ".\outputs\eval_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $py -m integration.experiment $audio $manifest .\outputs\v6 $run
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
& $py -m integration.sync_check "$run\decisions.csv" "$run\sync_predictions.csv" --manifest $manifest
if ($LASTEXITCODE -ne 0) { throw "SyncNet comparison failed" }
& $py -m integration.audit52 $manifest $audio "$run\decisions.csv" "$run\audit"
```

Inspect the `main` rows in `metrics.csv` for the 52-clip comparison and the `common` rows for matched rolling coverage. The decision and error tables are clip-level. See the [experiment protocol](integration/EXPERIMENT.md), [eye scoring protocol](integration/EYES_OOF.md) and [evaluation audit](integration/AUDIT52.md).

## Limitations

- **Source format.** All 26 evaluated originals had 48 kHz audio and all edits had 24 kHz audio. Repeating audio training with common 16 kHz features left all decisions unchanged. An exploratory control using frame dimensions and FPS alone classified 51/52 clips correctly. Generalization to matched recording conditions remains unverified.
- **Voice provenance.** Audio labels represent waveform changes. Per-clip synthesis tools and donor identities were unavailable. Only known identifiers were checked for overlap.
- **Eyes and lighting.** Of 58 sampled candidates from 22 clips, 56 remained unresolved and two were provisionally rejected. No corneal reflection or scene-lighting inconsistency was confirmed. Only blink features entered the classifier.
- **Timing.** Acoustic peaks approximate phoneme timing. At 24–30 fps, adjacent frames are roughly 33–42 ms apart. Millisecond timestamps do not imply millisecond accuracy.

## Contributors

| Contributor | Work |
|---|---|
| Serranur Türkoğlu | Eye tracking, adaptive blink analysis, corneal review, mask and geometry checks |
| Ezgi Yağız | Lip geometry, phoneme timing, SyncNet, multimodal integration, evaluation and demo |
| Elif Gül Arslan | Acoustic features, audio classifier, LFCC–GMM baseline and fold models |

## Literature

1. Agarwal and Farid (2020). [Detecting Deep-Fake Videos From Phoneme-Viseme Mismatches](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w39/Agarwal_Detecting_Deep-Fake_Videos_From_Phoneme-Viseme_Mismatches_CVPRW_2020_paper.pdf).
2. Chung and Zisserman (2016). [Out of time: automated lip sync in the wild](https://robots.ox.ac.uk/~vgg/publications/2016/Chung16a/).
3. ASVspoof Challenge (2021). [Deepfake baseline countermeasures](https://github.com/asvspoof-challenge/2021/tree/main/DF).

**Privacy.** Keep videos, masks, per-clip labels, feature tables, model weights and generated reports outside Git. Local HTML reports contain facial measurements and file paths. Review staged changes before committing.
