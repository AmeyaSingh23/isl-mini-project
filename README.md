# Real-Time Indian Sign Language Recognition and Translation

Webcam-only ISL to English, using MediaPipe landmarks + GRU-CTC. No gloves, no GPU, no cloud.

BMSCE CSE, 5th semester mini project. Guide: Dr. Jyothi S. Nayak.

Team: Ameya Pratap Singh (1BF24CS040), Amit Paudel (1BF24CS042), Amogh Kamath Udyavara (1BF24CS044), Ananth Chavan (1BF24CS046).

## What it does

Webcam -> MediaPipe Holistic landmarks -> normalisation -> 153-float vector per frame -> GRU + CTC -> glosses -> English text -> offline speech.

Reverse direction (speech to sign, ISLRTC clips) is an extension, not core for Review-2.

## Status (Review-2 checkpoint)

Done and tested on HP laptop:

- Live landmark demo runs, skeleton + FPS/ms overlay
- `features.py`, `main.py`, `model.py`, `extract_landmarks.py`, `train.py` all run
- Dummy training runs and saves a `.pt`

Not done yet:

- No training on real data yet. Training happens on MacBook, not the HP.
- No trained `.pt` yet, no confusion matrix / LOSO / WER yet.
- No end-to-end sentence clip yet (needs a trained model first).

## Measured speed (HP laptop)

HP laptop, Intel Core i3 11th gen, 8 GB RAM, CPU only, no GPU.

- 614 frames, median 29.3 ms/frame, p95 34.9 ms/frame
- Target was under 50 ms/frame. Speed differs machine to machine.

Model: 2-layer GRU, 128 hidden, 215,613 params. Checkpoint outputs: 61 (60 glosses + CTC blank).

## Files

- `features.py` - normalisation, 153-float vector: 63 left hand + 63 right hand + 27 pose. Face is out of scope in v1.
- `main.py` - live webcam demo. `--record` saves vectors for a clip.
- `extract_landmarks.py` - video file(s) -> `[T, 153]` `.npy` + `_hands_present.npy` sidecar.
- `model.py` - `ISLGRUCTC`, GRU + CTC.
- `train.py` - trains on `.npy` folders, saves best `.pt` + `.vocab.json`.
- `test_features.py` - 4 tests for `features.py`.
- `holistic_landmarker.task` - MediaPipe Holistic Landmarker model (14 MB).

## Setup

```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Download `holistic_landmarker.task` into the project root if it is not there already:

`https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task`

Torch is in `requirements.txt` for the MacBook training setup. On the HP it was installed temporarily to test `model.py` / `train.py`, then uninstalled to save space.

## Run

Live demo:

```powershell
python main.py
```

Press `q` or `Esc` in the video window to quit. Click the video window first, or `q` will not register.

Record a clip (vectors only, 5 seconds by default):

```powershell
python main.py --record sign.npy --seconds 5
```

Extract landmarks from a video file:

```powershell
python extract_landmarks.py --video test.mp4 --out test.npy
```

Extract a whole folder, keeping folder structure (label = parent folder name):

```powershell
python extract_landmarks.py --input-dir videos --output-dir landmarks
```

Train (isolated signs, one gloss per clip):

```powershell
python train.py --data-dir landmarks --out best.pt --epochs 30 --batch-size 16
```

Data layout for training:

```text
landmarks/
  HELLO/
    clip1.npy
  THANKYOU/
    clip1.npy
```

## Data

- INCLUDE: 263 signs, 4,287 videos, 7 signers. Checkpoint: INCLUDE50, 50 signs.
- ISL-CSLTR: 100 sentences, 700 videos, 7 signers. Labels are English sentences, not glosses.
- ISLRTC dictionary (10,000 terms) is video-only, no bulk download or API, so it cannot be used for training. It is a reference standard, and a playback library for speech-to-sign only.

Scope: checkpoint is 50 signs + 10 sentences (60 glosses). Final target is full INCLUDE + all 100 sentences. This is a proof of concept for landmark-only GRU-CTC running locally with measured latency, not a claim that continuous ISL is solved.