# AV-Guard — Eye Analysis Module

**Contributor:** Serranur Türkoğlu

## Overview

This module investigates eye-related features for audio-visual
deepfake detection, including:

- Eye Aspect Ratio (EAR)
- Adaptive blink detection
- Blink frequency and duration
- Corneal reflection candidates
- Measurement quality and visibility
- Manipulation mask validation
- Eye-region and mask overlap

## Environment

- Python 3.10
- MediaPipe 0.10.21
- OpenCV 4.11
- NumPy 1.26.4
- Matplotlib 3.10.9
- FFmpeg and FFprobe

Install Python dependencies from the repository root:

    pip install -r modules/eyes/requirements.txt

FFmpeg and FFprobe must also be available on the system.

## 1. Facial Landmarks and EAR

MediaPipe FaceMesh extracts facial landmarks with refined
eye and iris localization.

The six landmarks used for each eye are:

| Point | Right eye | Left eye | Description |
|---|---|---|---|
| P1 | 33 | 362 | Eye corner |
| P2 | 160 | 385 | Upper eyelid |
| P3 | 158 | 387 | Upper eyelid |
| P4 | 133 | 263 | Eye corner |
| P5 | 153 | 373 | Lower eyelid |
| P6 | 144 | 380 | Lower eyelid |

Left and right refer to the subject's anatomical sides.

EAR is calculated as:

    EAR = (distance(P2,P6) + distance(P3,P5))
          / (2 * distance(P1,P4))

Invalid eye geometry and insufficient eye width are excluded.

An annotated example was generated locally at:

    modules/eyes/local/landmarks/eye_landmarks.jpg

The image is not committed because it contains dataset imagery.

## 2. Adaptive Blink Detection

The fixed EAR threshold of 0.21 is retained as a baseline.

The experimental adaptive threshold is calculated separately
for each eye:

    threshold = 0.65 * percentile(EAR, 90)

Blink candidates require bilateral closure followed by reopening.

- Minimum duration: 50 ms
- Maximum duration: 500 ms
- Maximum tracking gap: 120 ms

Missing facial observations interrupt blink events.
Frame timestamps are extracted using FFprobe rather than
assuming a constant frame rate.

The module records blink count, frequency, mean duration,
inter-blink interval variability and measurement coverage.

A clip without detected blinks is not automatically fake.

## 3. Corneal Reflection Analysis

Bright regions are detected inside the iris using intensity
thresholding and connected-component analysis.

Candidate centroids are normalized relative to eye geometry.

Measurements are excluded or rejected for conditions including:

- Excessive head pose
- Closed or insufficiently visible eyes
- Small iris regions
- Insufficient bright pixels
- Ambiguous highlights
- Glasses identified through manual review

Candidate reflections are not treated as verified measurements
without individual visual approval.

## 4. Mask Validation

Manipulation masks are examined for:

- Resolution compatibility
- Frame count and frame rate consistency
- Binary pixel values
- Empty masks
- Temporal alignment
- Spatial alignment
- Differences inside and outside the mask
- Eye-region overlap

Local mask corrections use nearest-neighbor resizing,
binary thresholding and lossless FFV1 encoding.

Original dataset files are not modified.

Mask overlap alone does not prove that eye appearance
has been manipulated.

## 5. Shared Output Contract

Run the pilot analysis:

    python -m modules.eyes.run --input data/pilot.mp4 --clip pilot --duration-ms 15000

Validate the output:

    python contract.py pilot 15000 --branch eyes

The shared output is written to:

    outputs/eyes/pilot.csv

CSV schema:

    clip_id,start_ms,score,quality

Window duration: 2000 ms.
Window stride: 500 ms.

A 15-second clip produces 27 complete windows.

The current score and quality values are zero placeholders
until the training and calibration procedure is finalized.
They are not real/fake predictions.

Actual EAR and blink diagnostics are stored separately
under modules/eyes/local/.

## 6. Preliminary Results

| Measurement | Result |
|---|---:|
| Processed clips | 54 |
| Analysis windows | 2035 |
| Adaptive blink candidates | 570 |
| Mean blink measurement coverage | 100% |
| Fake-mask triples examined | 27 |
| Mask technical checks after local correction | 27/27 |
| Corneal reflection candidates | 974 |
| Clips excluded from reflection measurement due to glasses | 8 |
| Reflection candidates excluded by glasses review | 3 |
| Remaining reflection candidates | 971 |
| Unit tests passed | 31/31 |
| Pilot contract windows | 27/27 |
| Paired comparisons | 25 |
| Reflection-eligible clips | 46 |
| Individually approved reflection windows | 0 |
| Resolution experiment combinations | 9 |
| Generated diagnostic figures | 15 |

These are preliminary extraction and validation results,
not classification accuracy measurements.

## 7. Module Structure

| File | Purpose |
|---|---|
| run.py | Single-clip entry point and contract output |
| batch.py | Dataset inventory and EAR extraction |
| adaptive.py | Adaptive blink feature extraction |
| blink_stats.py | Blink statistics |
| blink_review.py | Visual blink candidate review |
| corneal.py | Corneal reflection candidate extraction |
| quality.py | Measurement coverage and review filtering |
| mask_validation.py | Technical mask validation |
| mask_alignment.py | Sampled mask and video alignment |
| eye_overlap.py | Eye-region and mask overlap |
| plots.py | Diagnostic visualizations |
| compare.py | Group and paired comparisons |
| resolution_experiment.py | Controlled resolution sensitivity experiment |
| resolution_plots.py | Resolution experiment visualizations |
| test_eyes.py | EAR, blink and reflection unit tests |
| test_quality.py | Reflection quality and glasses filter tests |

## 8. Testing

Run all eye-module unit tests:

    python -m unittest discover -s modules/eyes -p "test_*.py" -v

## 9. Limitations and Pending Work

- Adaptive thresholds require further validation.
- Blink candidates are not individually verified in full.
- Corneal reflection review is incomplete.
- Glasses filtering currently relies on manual clip review.
- Mask content alignment is evaluated on sampled frames.
- Suspected source-pairing inconsistencies require team confirmation.
- Final scoring must be calibrated using the agreed training groups.
- Classification performance has not yet been evaluated.

Unchanged eyes are a valid observation and must not be
interpreted as evidence of manipulation.

Raw videos, masks, generated CSV files and private review
images must remain outside version control.


## 10. Comparative Analysis

The dataset contains 27 original clips, 14 VideoReTalking
clips and 13 Wav2Lip clips.

### Group-level results

The following values are descriptive group means.

| Feature | Original | VideoReTalking | Wav2Lip |
|---|---:|---:|---:|
| Blink candidates per minute | 32.159 | 26.323 | 33.036 |
| Mean blink duration (ms) | 185.451 | 214.835 | 182.274 |
| Inter-blink interval CV | 0.661 | 0.782 | 0.612 |
| Reflection candidate rate (%) | 23.593 | 0.000 | 29.462 |
| Sampled eye-mask overlap (%) | N/A | 23.876 | 1.202 |

Inter-blink interval variability was available for 27, 13
and 13 clips, respectively.

Reflection candidate rates were calculated over 23 original,
11 VideoReTalking and 12 Wav2Lip reflection-eligible clips.
Eight clips were excluded from reflection analysis following
manual glasses review.

The reflection rates describe candidate availability, not
verified physical reflections or classification performance.

### Paired original-fake comparisons

Twenty-five original-fake pairs were included. Two pairs
with suspected source correspondence inconsistencies were
excluded from the paired analysis.

| Metric | VideoReTalking | Wav2Lip |
|---|---:|---:|
| Included pairs | 14 | 11 |
| Mean signed blink-rate change (fake minus original) | -3.814 | -0.088 |
| Mean absolute blink-rate difference | 5.214 | 1.414 |

VideoReTalking showed larger descriptive blink-rate
differences in the examined pairs.

These differences do not establish statistical significance
or generalizable deepfake detection performance.

The shared dataset and clip identifiers were not modified.

## 11. Resolution Sensitivity Experiment

Three original clips with different initial reflection
candidate rates were selected for a controlled experiment.

Each clip was examined at:

- 1920 x 1080
- 1280 x 720
- 960 x 540

Lower-resolution versions were generated using FFmpeg area
resampling and lossless FFV1 encoding.

Frame counts, frame rates, sampled timestamps, EAR thresholds
and reflection detection settings were preserved.

Facial landmarks were independently extracted at each
resolution.

### Reflection candidate rates

| Clip | 1080p | 720p | 540p |
|---|---:|---:|---:|
| c047 | 85.00% | 1.00% | 0.00% |
| c031 | 41.30% | 23.91% | 23.91% |
| c026 | 7.69% | 0.00% | 0.00% |
| Pooled rate | 44.26% | 7.77% | 7.43% |

### Measurement outcomes

| Status | 1080p | 720p | 540p |
|---|---:|---:|---:|
| Candidate | 131 | 23 | 22 |
| Insufficient brightness | 90 | 151 | 181 |
| Single pixel | 21 | 69 | 39 |
| Closed eyes | 40 | 39 | 41 |
| Ambiguous | 12 | 12 | 11 |
| Head pose | 2 | 2 | 0 |
| Small eye region | 0 | 0 | 2 |
| Total samples | 296 | 296 | 296 |

The candidate count decreased by 83.21% between 1080p
and 540p.

Insufficient brightness and single-pixel rejection were
more prominent than minimum eye-size rejection.

The original 1080p candidate counts were reproduced exactly
for all three clips.

This experiment demonstrates that reflection candidates
can disappear in authentic videos after downsampling.
Missing reflection candidates must therefore not be
interpreted as evidence of manipulation.

The three clips were purposefully selected. The experiment
does not establish resolution as the sole cause of the
observed VideoReTalking reflection results.

## 12. Diagnostic Visualizations

Fifteen diagnostic figures were generated locally.

| Figure | Description |
|---|---|
| 01 | EAR timeline |
| 02 | Fixed and adaptive thresholds |
| 03 | Blink candidate frequency |
| 04 | Blink candidate duration |
| 05 | Inter-blink interval variability |
| 06 | Reflection candidate coverage |
| 07 | Measurement exclusions |
| 08 | Group blink-rate comparison |
| 09 | Group blink-duration comparison |
| 10 | Group blink-irregularity comparison |
| 11 | Group reflection coverage |
| 12 | Paired blink-rate comparison |
| 13 | Group eye-mask overlap |
| 14 | Resolution sensitivity |
| 15 | Resolution measurement outcomes |

### Reproducing the comparisons

Set A, Q and M to the local adaptive analysis, quality
analysis and mask validation directories, respectively.

    python -m modules.eyes.compare --adaptive "$A" --quality "$Q" --mask "$M"

For the resolution experiment, set D to the original video
directory and R to the local experiment directory.

Generate the lower-resolution inputs:

    mkdir -p "$R/videos"
    for v in Video14 Video26 Video29; do
        for h in 720 540; do
            ffmpeg -i "$D/$v.mp4" -vf "scale=-2:$h:flags=area" -an -c:v ffv1 "$R/videos/${v}_${h}p.mkv"
        done
    done

Run the experiment and generate its figures:

    python -m modules.eyes.resolution_experiment --adaptive "$A" --source "$D" --output "$R"
    python -m modules.eyes.resolution_plots --input "$R"

The comparison and resolution scripts are designed for
the current dataset and require the corresponding local
analysis files.

Generated videos, figures, CSV files and private review
material remain outside version control.

## 13. Validation Status

All 31 existing unit tests passed after the comparative
analysis and resolution experiment scripts were added.

The new experimental scripts were additionally checked
through successful execution on the local dataset.

Separate automated tests for the new experiment scripts
have not yet been implemented.

The module provides descriptive features and measurement
diagnostics. Final calibrated scores, verified reflection
measurements and classification performance remain pending.

## Reference

Li, Chang and Lyu (2018).
In Ictu Oculi: Exposing AI Created Fake Videos by Detecting Eye Blinking.
arXiv:1806.02877.

## Comparative Analysis

The eye-analysis pipeline was evaluated on 54 clips:
27 original, 14 VideoReTalking and 13 Wav2Lip clips,
producing 2,035 analysis windows.

| Metric (mean) | Original | VideoReTalking | Wav2Lip |
|---|---:|---:|---:|
| Blink rate (per minute) | 32.159 | 26.323 | 33.036 |
| Blink duration (ms) | 185.451 | 214.835 | 182.274 |
| Inter-blink interval CV | 0.661 | 0.782 | 0.612 |
| Reflection candidate coverage (%) | 23.593 | 0.000 | 29.462 |
| Eye-mask overlap (%) | N/A | 23.876 | 1.202 |

Reflection statistics exclude eight clips with glasses.
Reflection candidates are not independently verified
corneal reflections.

The initial paired analysis includes 25 pairs, excluding
c037 and c050 pending the finalized manifest.

Mean absolute paired blink-rate differences:

- VideoReTalking: 5.214 blinks/minute.
- Wav2Lip: 1.414 blinks/minute.

These are descriptive results, not classification accuracy
or evidence of statistical significance.

## Resolution Sensitivity Experiment

Three original clips were evaluated at 1080p, 720p and
540p using identical sampling timestamps and adaptive
EAR thresholds. Downsampled videos were stored using
lossless FFV1 encoding.

| Clip | 1080p | 720p | 540p |
|---|---:|---:|---:|
| c047 | 85/100 | 1/100 | 0/100 |
| c031 | 38/92 | 22/92 | 22/92 |
| c026 | 8/104 | 0/104 | 0/104 |
| Total | 131/296 | 23/296 | 22/296 |
| Candidate rate | 44.26% | 7.77% | 7.43% |

The candidate count decreased by 83.21% between
1080p and 540p.

This experiment demonstrates resolution sensitivity,
not deepfake classification performance. The three
clips were purposefully selected to represent different
initial candidate coverage levels.

## Cross-Pairing Audit

The visual audit identified two reversed source associations:

- c037 (fake_v33) corresponds to c017 (v36).
- c050 (fake_v36) corresponds to c034 (v33).

Independent team audio analysis supported these associations.

Original filenames, shared clip IDs and the shared
manifest were not modified by the eye-analysis module.

## c037 Geometry and Temporal Alignment

The original video has a resolution of 1920x1080,
whereas the fake video has a resolution of 2520x1080.

The original contains black borders on all four sides,
while the fake contains horizontal side borders.

Cropping the fake alone does not establish spatial
correspondence. The original active content must also
be geometrically transformed.

Seven timestamps were evaluated: 2, 5, 8, 11, 14, 17
and 19 seconds.

| Processing stage | Mean color MAE |
|---|---:|
| Full-frame resize | 37.5566 |
| Fake central crop only | 63.2898 |
| Geometry correction | 6.4935 |
| Geometry and temporal alignment | 3.9584 |
| Excluding top 15% | 3.4338 |
| Outside mask and excluding top 15% | 3.4248 |

Geometry correction reduced the central-crop MAE by
89.74%. Subsequent temporal alignment reduced the
remaining MAE by approximately 39.04%.

The first comparison uses a different canvas size
from the central-crop comparisons.

The sampled timestamps at 11, 14, 17 and 19 seconds
required a positive original-frame offset of 133.33 ms.

No temporal search reached its search boundary.

### Mask Validation

Two of the seven sampled frames contained active masks.

| Time | Inside-mask MAE | Outside-mask MAE |
|---|---:|---:|
| 5 s | 42.2195 | 4.6886 |
| 8 s | 44.9876 | 4.7810 |
| Mean | 43.6035 | 4.7348 |

The ratio of mean inside-mask to outside-mask MAE
was 9.2092.

No active mask pixels were lost during the central crop
in the seven sampled frames.

All five sampled eye-overlap measurements for c037
were zero. This supports the limitation that a visually
manipulated video may preserve the eye region.

### AI-Generated Text Inspection

A contact sheet containing 22 frames sampled at
approximately one-second intervals was visually inspected.

No visible AI-generated text was observed in these
samples.

Residual differences were visible around background
edges and high-contrast structures. Resampling,
compression and minor spatial discrepancies are
possible explanations, but their individual effects
were not isolated.

The inspection does not exclude brief or very small
text appearing between sampled frames.

## Experimental Outputs and Limitations

Seventeen diagnostic and comparative figures were
generated locally, including resolution sensitivity,
geometry alignment and regional pixel differences.

Raw videos, masks, model weights and generated
dataset imagery are excluded from version control.

No final classifier was trained using the provisional
manifest. Final score calibration requires the
confirmed group assignments and evaluation protocol.

The current contract-compatible zero score and zero
quality values are placeholders, not final predictions.


## Review export

Use the four-column feature inventory (54 clips), not the CV subset. With A and Q set to the matching adaptive and quality directories, run

    python -m modules.eyes.export_review --adaptive "$A" --quality "$Q"

Only share outputs/Serra_Eyes_Features.zip privately. No training or prediction occurs here. Preserve the original run separately. Future EAR extractions reject multi-face detections. Future quality runs exclude unreviewed clips from reflection eligibility. Recompute counts before reporting updated results.

## Cross-Pair Blink Matching

The proposed corrected Wav2Lip pairings were evaluated
using one-to-one temporal matching of adaptive blink
candidates.

Matching maximizes the number of matched events and
minimizes the total absolute onset difference among
equally sized match sets.

| Pair | Mapping | F1 (100 ms) | F1 (200 ms) | F1 (300 ms) |
|---|---|---:|---:|---:|
| c034-c037 | Previous | 0.214 | 0.286 | 0.429 |
| c017-c050 | Previous | 0.083 | 0.167 | 0.333 |
| c017-c037 | Corrected | 0.387 | 0.968 | 0.968 |
| c034-c050 | Corrected | 0.381 | 0.667 | 0.667 |

At 200 ms tolerance:

- c017-c037: 15 matched events, 16 original candidates,
  15 fake candidates, and 78.89 ms mean absolute onset
  difference.
- c034-c050: 7 matched events, 13 original candidates,
  8 fake candidates, and 108.33 ms mean absolute onset
  difference.

The corrected pairings show higher temporal agreement
at all three tolerance levels. These findings support
the independent audio and geometric investigations.

The F1 values describe temporal event agreement, not
deepfake classification performance. Blink candidates
are not manually annotated ground truth.

This experiment uses the preserved pre-review extraction.
No clip IDs, filenames, shared manifests, or training
assignments were modified.

## Post-Review Regression Analysis

All 54 clips were reprocessed after the tracking and
quality safeguards introduced during PR #6 review.

| Metric | Before review | After review |
|---|---:|---:|
| Clips | 54 | 54 |
| Windows | 2035 | 2035 |
| Adaptive blink candidates | 570 | 566 |
| Measurable blink windows | 2035 | 2035 |
| Mean window blink coverage | 100% | 99.8452% |
| Corneal samples | 5583 | 5583 |
| Raw reflection candidates | 974 | 974 |
| Verified reflection windows | 0 | 0 |

Six clips showed changes in visibility. Two clips
showed changes in blink candidate counts:

- c007: 8 to 6 candidates.
- c039: 7 to 5 candidates.

The total blink candidate count decreased by 0.70%.
The removed candidates have not been independently
verified as false detections.

Corneal status distributions and per-clip candidate
counts remained unchanged.

The event records of c017, c034, c037 and c050 remained
identical, preserving the cross-pair matching results.

Under the stricter reflection eligibility policy,
eight clips were excluded because of glasses and
46 clips lacked explicit eligibility approval.
All 974 raw candidates were retained for auditing,
but none were accepted as verified reflection evidence.

The original and updated feature exports are preserved
separately. Previously generated experimental figures
describe the original extraction unless stated otherwise.

No classifier training, score calibration, or final
fusion predictions were performed.
