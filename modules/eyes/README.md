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

## Reference

Li, Chang and Lyu (2018).
In Ictu Oculi: Exposing AI Created Fake Videos by Detecting Eye Blinking.
arXiv:1806.02877.
