import argparse
import time

import cv2
import mediapipe as mp
import numpy as np

from features import build_vector, VECTOR_LEN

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
    """Tasks result landmarks -> (N, 3) numpy array, or None if missing."""
    if not landmarks:
        return None
    if isinstance(landmarks[0], (list, tuple)):
        landmarks = landmarks[0]
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks],
                    dtype=np.float32)


def _draw(frame, landmarks, connections, color):
    """Draw dots + lines for one hand or pose, on the video frame."""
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
    ap.add_argument("--record", default=None,
                    help="save vectors to this .npy file, e.g. sign.npy")
    ap.add_argument("--seconds", type=float, default=5.0,
                    help="how long to record, only with --record")
    args = ap.parse_args()

    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    times = []
    recorded = []
    hands_present = []
    state = {}
    record_start = time.time()

    with HolisticLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Detect on the original frame, so left/right match training videos.
            # Flip only for display, after drawing, for mirror view.
            t0 = time.perf_counter()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.monotonic() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            left = _to_array(result.left_hand_landmarks)
            right = _to_array(result.right_hand_landmarks)
            pose = _to_array(result.pose_landmarks)
            vec = build_vector(left, right, pose, state)

            _draw(frame, result.left_hand_landmarks, HAND_CONNECTIONS, (0, 255, 0))
            _draw(frame, result.right_hand_landmarks, HAND_CONNECTIONS, (0, 255, 0))
            _draw(frame, result.pose_landmarks, POSE_CONNECTIONS, (255, 200, 0))

            ms = (time.perf_counter() - t0) * 1000
            times.append(ms)
            fps = 1000.0 / ms if ms > 0 else 0.0
            display = cv2.flip(frame, 1)
            cv2.putText(display, f"{fps:.1f} FPS  {ms:.1f} ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "press q to quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("ISL demo - q to quit", display)

            if args.record:
                recorded.append(vec)
                hands_present.append([left is not None, right is not None])
                if time.time() - record_start >= args.seconds:
                    break

            key = cv2.waitKey(1) & 0xFF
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

    if args.record and recorded:
        np.save(args.record, np.array(recorded, dtype=np.float32))
        np.save(args.record.replace(".npy", "") + "_hands_present.npy",
                np.array(hands_present))
        print(f"saved {len(recorded)} frames to {args.record}")


if __name__ == "__main__":
    main()