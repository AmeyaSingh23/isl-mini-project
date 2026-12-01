import argparse
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F

from features import build_vector
from model_cls import ISLGRUClassifier

BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "holistic_landmarker.task"

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20),
                    (0, 17)]
POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15),
                    (12, 14), (14, 16), (0, 11), (0, 12)]


def _to_array(landmarks):
    if not landmarks:
        return None
    if isinstance(landmarks[0], (list, tuple)):
        landmarks = landmarks[0]
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks],
                    dtype=np.float32)


def _draw(frame, landmarks, connections, color):
    if not landmarks:
        return
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], color, 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 3, color, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best_cls.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    print(f"loaded {args.model}, {len(vocab)} glosses")
    model = ISLGRUClassifier(num_classes=len(vocab)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    buffer = deque(maxlen=90)
    state = {}
    times = []
    pred_text = "sign a word..."
    pred_conf = 0.0
    frame_count = 0

    with HolisticLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.monotonic() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            left = _to_array(result.left_hand_landmarks)
            right = _to_array(result.right_hand_landmarks)
            pose = _to_array(result.pose_landmarks)
            vec = build_vector(left, right, pose, state)
            buffer.append(vec)

            frame_count += 1
            if frame_count % 15 == 0 and len(buffer) >= 30:
                seq = np.stack(list(buffer)[-60:]).astype(np.float32)
                x = torch.from_numpy(seq).unsqueeze(0).to(device)
                lengths = torch.tensor([seq.shape[0]], dtype=torch.long).to(device)
                with torch.no_grad():
                    logits = model(x, lengths)
                    probs = F.softmax(logits, dim=1)[0]
                top_idx = int(probs.argmax().item())
                pred_text = vocab[top_idx]
                pred_conf = float(probs[top_idx].item())

            _draw(frame, result.left_hand_landmarks, HAND_CONNECTIONS, (0, 255, 0))
            _draw(frame, result.right_hand_landmarks, HAND_CONNECTIONS, (0, 255, 0))
            _draw(frame, result.pose_landmarks, POSE_CONNECTIONS, (255, 200, 0))

            ms = (time.perf_counter() - t0) * 1000
            times.append(ms)
            fps = 1000.0 / ms if ms > 0 else 0.0
            display = cv2.flip(frame, 1)
            cv2.putText(display, f"{fps:.1f} FPS  {ms:.1f} ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, f"{pred_text}  {pred_conf:.0%}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(display, f"buffer: {len(buffer)} frames, c: clear, q: quit", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("ISL demo - q to quit", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                buffer.clear()
                pred_text = "cleared, sign again..."
                pred_conf = 0.0
            if key == ord("q") or key == 27:
                break
            if cv2.getWindowProperty("ISL demo - q to quit", cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()
    if times:
        arr = np.array(times)
        print(f"frames: {len(times)}")
        print(f"median: {np.median(arr):.1f} ms/frame")
        print(f"p95: {np.percentile(arr, 95):.1f} ms/frame")


if __name__ == "__main__":
    main()