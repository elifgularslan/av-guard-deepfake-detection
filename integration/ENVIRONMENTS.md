# AV-Guard Runtime Environments

## Environment 1 - Audio, AV and Integration

- Python 3.13
- MediaPipe 1.4.0
- PyTorch CPU
- Transformers
- FFmpeg and FFprobe

Installation from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r modules/audio/requirements.txt
.\.venv\Scripts\python.exe -m pip install -r modules/av/requirements.txt
```

## Environment 2 - Eye Feature Extraction

The eye extraction module uses the legacy MediaPipe Solutions FaceMesh API.
A separate Python environment preserves compatibility.

- Python 3.10
- MediaPipe 0.10.21
- NumPy 1.26.4
- OpenCV 4.11.0.86

```powershell
py -3.13 -m pip install --user uv
py -3.13 -m uv python install 3.10
py -3.13 -m uv venv --python 3.10 "$HOME\projects\av-guard-eyes-env"
$eyesPython = "$HOME\projects\av-guard-eyes-env\Scripts\python.exe"
py -3.13 -m uv pip install --python "$eyesPython" -r modules/eyes/requirements.txt
```

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
& $eyesPython -m unittest discover -s modules/eyes -t . -v
```

## Real Video Smoke Test

```powershell
& $eyesPython -m modules.eyes.run --input "data/pilot29/original.mp4" --clip pilot29_check --duration-ms 20666
```

Observed results on the local Video29 original:

- 620 processed frames
- 38 analysis windows
- 18 adaptive blink candidates
- 100% visible fraction
- Successful exit code

## Integration

The environments exchange extracted features through CSV files.
Eye classification is performed by integration/eye_oof.py.
The placeholder scores from modules/eyes/run.py are excluded from
the trained multimodal evaluation.

See integration/EXPERIMENT.md for the fusion evaluation procedure.

Raw videos, model weights and private dataset manifests must remain local.
