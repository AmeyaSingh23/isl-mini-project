"""Sentence videos -> [T, 153] landmark .npy + [T, 2] hands_present sidecar.

Uses MediaPipe Tasks API HolisticLandmarker in VIDEO mode with a monotonic
timestamp counter shared across videos (VIDEO mode rejects timestamps that
go backwards). Mirrors the word-stage extraction behaviour.

Usage:
    python extract_sent_landmarks.py --input-dir data/videos \
        --output-dir landmarks --model holistic_landmarker.task
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from isl_features import build_vector, VECTOR_LEN

_TIMESTAMP_MS = 0


def _to_array(landmarks):
    """Landmark list -> (N, 3) float array, or None if missing."""
    if not landmarks:
        return None
    if isinstance(landmarks, list) and len(landmarks) == 1 and isinstance(landmarks[0], list):
        landmarks = landmarks[0]
    if len(landmarks) == 0:
        return None
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)


def extract_video(video_path, landmarker):
    """One video -> (vectors [T,153] float32, hands_present [T,2] bool)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    vectors, hands_present = [], []
    state = {}
    global _TIMESTAMP_MS
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = _TIMESTAMP_MS
        _TIMESTAMP_MS += int(1000 / fps)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        left = _to_array(result.left_hand_landmarks)
        right = _to_array(result.right_hand_landmarks)
        pose = _to_array(result.pose_landmarks)
        vectors.append(build_vector(left, right, pose, state))
        hands_present.append([left is not None, right is not None])
    cap.release()
    if not vectors:
        raise ValueError(f"no frames read from: {video_path}")
    return np.stack(vectors), np.array(hands_present, dtype=bool)


def make_landmarker(model_path):
    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )
    return mp.tasks.vision.HolisticLandmarker.create_from_options(options)


def main():
    ap = argparse.ArgumentParser(description="Sentence videos -> [T,153] .npy")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="holistic_landmarker.task")
    args = ap.parse_args()

    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    import os
    videos = []
    for dirpath, _dirnames, filenames in os.walk(in_dir, followlinks=True):
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in {".mp4", ".mov", ".avi"}:
                videos.append(p)
    videos.sort()
    print(f"found {len(videos)} videos under {in_dir}", flush=True)

    done = skipped = failed = 0
    t0 = time.time()
    with make_landmarker(args.model) as landmarker:
        for i, video in enumerate(videos, 1):
            rel = video.relative_to(in_dir).with_suffix(".npy")
            out_path = out_dir / rel
            if out_path.exists():
                skipped += 1
                continue
            try:
                vectors, hands = extract_video(video, landmarker)
            except Exception as e:
                failed += 1
                print(f"FAIL {video}: {e}", flush=True)
                continue
            assert vectors.shape[1] == VECTOR_LEN
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, vectors)
            np.save(out_path.with_name(out_path.stem + "_hands_present.npy"), hands)
            done += 1
            if i % 50 == 0 or i == len(videos):
                print(f"{i}/{len(videos)} done={done} skipped={skipped} "
                      f"failed={failed} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"finished: done={done} skipped={skipped} failed={failed} "
          f"total_elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
