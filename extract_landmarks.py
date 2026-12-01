import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from features import build_vector, VECTOR_LEN

MODEL_PATH = "holistic_landmarker.task"

# Monotonic timestamp counter, shared across videos.
# VIDEO mode needs timestamps to always increase, never go back to 0.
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
    """One video file -> (vectors [T, 153], hands_present [T, 2] bool [left, right])."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    vectors = []
    hands_present = []
    state = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        global _TIMESTAMP_MS
        timestamp_ms = _TIMESTAMP_MS
        _TIMESTAMP_MS += int(1000 / fps)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        left = _to_array(result.left_hand_landmarks)
        right = _to_array(result.right_hand_landmarks)
        pose = _to_array(result.pose_landmarks)
        vectors.append(build_vector(left, right, pose, state))
        hands_present.append([left is not None, right is not None])
        idx += 1
    cap.release()
    if not vectors:
        raise ValueError(f"no frames read from: {video_path}")
    return np.stack(vectors), np.array(hands_present, dtype=bool)

def _save(out_path, vectors, hands_present):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, vectors)
    hands_path = out_path.with_name(out_path.stem + "_hands_present.npy")
    np.save(hands_path, hands_present)
    print(f"saved: {out_path} {tuple(vectors.shape)} + {hands_path.name}")


def _make_landmarker():
    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )
    return mp.tasks.vision.HolisticLandmarker.create_from_options(options)


def main():
    parser = argparse.ArgumentParser(description="Video file -> [T, 153] landmark .npy")
    parser.add_argument("--video", type=str, help="single video file to convert")
    parser.add_argument("--out", type=str, help="output .npy path for --video")
    parser.add_argument("--input-dir", type=str, help="folder of videos to convert")
    parser.add_argument("--output-dir", type=str, help="folder to write .npy files into")
    args = parser.parse_args()

    with _make_landmarker() as landmarker:
        if args.video:
            if not args.out:
                raise ValueError("--out is needed with --video")
            vectors, hands = extract_video(args.video, landmarker)
            _save(args.out, vectors, hands)
        elif args.input_dir:
            if not args.output_dir:
                raise ValueError("--output-dir is needed with --input-dir")
            videos = sorted(
                [p for p in Path(args.input_dir).rglob("*")
                 if p.is_file() and p.suffix.lower() in {".mp4", ".mov"}]
            )
            print(f"found {len(videos)} videos")
            for video in videos:
                rel = video.relative_to(args.input_dir).with_suffix(".npy")
                _save(Path(args.output_dir) / rel, *extract_video(video, landmarker))
        else:
            parser.error("give --video + --out, or --input-dir + --output-dir")


if __name__ == "__main__":
    main()