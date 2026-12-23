# AV-Guard | Pilot error analysis and SyncNet comparison

## Video29 pilot

The pilot pair was excluded from the 52-clip evaluation. The original clip scored 0.388097 and the manipulated clip scored 0.475109. Both were classified as original at the unchanged threshold of 0.50. SyncNet B2 independently classified both clips correctly. The pilot uses averaged fold models, archived phoneme timing and locally extracted audio. Its outcomes are illustrative.

| Clip | Selected interval | AV contribution | Blink contribution | Audio contribution | Sum |
|---|---|---:|---:|---:|---:|
| Original | 6.0–12.5 s | .07405 | .31405 | .00000 | .38810 |
| Manipulated | 5.0–11.5 s | .06646 | .24749 | .16116 | .47511 |

The score averages quality-normalized window contributions. The three clip summaries displayed in the interface cannot be averaged to reproduce it. In the selected manipulated interval, mean weights were 24.86% AV, 48.47% blink and 26.67% audio. Removing AV and renormalizing the remaining weights raised the score from .47511 to .53636 in the same interval. The maximizing start time stayed fixed. Removing the blink or audio branch gave .42518 and .42871 respectively in that interval. These are counterfactual changes to the aggregation rule. They do not establish the cause of the low AV cost. Signal quality measures availability and reliability of a measurement, not its ability to discriminate the classes.

## Exploratory comparison

We tested one additional rule after observing the pilot error. Each of the five original folds was held out in turn. On the remaining folds, we standardized negative SyncNet confidence and fit a one-feature logistic regression (C = 1). We averaged its held-out score and the existing held-out quality-weighted fusion score with equal weights. The decision threshold stayed at .50. The original B2 baseline retains its original fold-specific thresholds. The audio and eye models were not retrained. This comparison reuses previously inspected data and is exploratory.

| Method | Correct / 52 | False alarms | Misses | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| B2 | 34 | 15 | 3 | .7188 | .7101 |
| Quality-weighted fusion | 44 | 4 | 4 | .8462 | .8905 |
| Audio and eyes only | 45 | 6 | 1 | .8772 | .9142 |
| Fusion plus SyncNet | 43 | 6 | 3 | .8364 | .8757 |

Five errors were corrected and six new errors appeared. The added score reduced the number of misses by one at the expense of two more false alarms. A retrospective calculation using rounded pilot confidences and a SyncNet mapping fitted on all 52 development clips gives approximately .3411 and .6150 for the two pilot clips. Those estimates are not a new live run or independent performance evidence.

We retain quality-weighted fusion as the original research system, report the stronger audio-and-eyes ablation, and display B2 separately. The observed differences are small on this sample. New recordings under matched capture conditions would be needed to compare generalization.

## Reproduction

From the project root, run the following with the project Python environment. Supply the archived decisions from integration.experiment and the matching V6 manifest. Choose a new output file each time. The comparison uses NumPy and scikit-learn.

    python -m integration.sync_check outputs/fusion_v1/decisions.csv outputs/sync_check/results.csv --manifest local/v6/manifest.csv

The comparison checks the V6 group split, labels, thresholds and score coverage. A delta of +1 denotes a correction, −1 a new error. The pilot approximation is separate from the 52-clip command. Its input values came from the local Video29 diagnostic run.

## Optional local demonstration

Use only your own HTML output from live_demo.decision. Keep all private inputs outside version control. The private model directory must contain audio_fold_1.json through audio_fold_5.json, live_eyes_v6.json and, for pilot replay, pilot.json. The pilot mode checks the file name, parent, duration and saved lip trajectory. Only use the original Video29 media. These checks cannot authenticate the source.

    python -m live_demo.fusion_demo outputs/live_demo/b2_EXAMPLE.html --models PATH_TO_PRIVATE_MODELS --pilot

Replace the example filename with the generated local filename. For a new video omit --pilot and provide a local cached Wav2Vec2 checkpoint with the dependencies documented in modules/av/phoneme_pilot.py. The command uses the local CPU and offline model cache. Recreate the B2 report if the source changes. The output is a new private HTML report under outputs/live_demo. No training takes place.

## Data and scope

The V6 evaluation includes 26 reference clips and 26 manipulated clips from 25 groups. The audio branch uses acoustic change as a proxy. Voice cloning and donor independence are unverified. The eye model uses blink features. No corneal reflection was confirmed in the preliminary sample of 58 frames. The classifier cannot establish identity or fraudulent intent. Archive weights and pilot frames are excluded from this repository.
