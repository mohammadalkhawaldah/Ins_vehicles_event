# Inspection Vehicles YOLO Setup

This project uses a local virtual environment in `.venv` and pinned dependencies from `requirements.txt`.

## Create the environment

```powershell
py -3.10 -m venv .venv
```

## Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

## Install dependencies

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Quick smoke test

```powershell
python -c "import cv2, torch, torchvision, ultralytics; print(cv2.__version__, torch.__version__, torchvision.__version__, ultralytics.__version__)"
```

## Run video inference

```powershell
python .\run_video_inference.py --source "C:\path\to\input_video.mp4"
```

By default the script uses:

- `weights\best_ins_vehicles_Ead_video_added.pt`
- `runs\predict\inspection_vehicles` for saved annotated output

Useful options:

```powershell
python .\run_video_inference.py --source "C:\path\to\input_video.mp4" --device 0 --save-txt --save-conf
```
