import argparse
import time
from pathlib import Path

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

# Segmentation settings: a sign starts when hands appear,
# and ends when hands leave the frame or stay still after moving.
MIN_SEG_FRAMES = 18
MAX_SEG_FRAMES = 150
START_FRAMES = 5
END_ABSENT_FRAMES = 10
END_STILL_FRAMES = 25
STILL_MOTION = 0.006
MOTION_SEEN_THRESH = 0.02
MOTION_SEEN_FRAMES = 8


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


def _wrist_motion(left, right, prev_wrists):
    motion = 0.0
    wrists = {}
    for name, hand in (("left", left), ("right", right)):
        if hand is not None:
            wrists[name] = hand[0][:2]
            if name in prev_wrists:
                dist = float(np.linalg.norm(wrists[name] - prev_wrists[name]))
                motion = max(motion, dist)
    return motion, wrists


def _classify(model, vocab, device, frames):
    seq = np.stack(frames).astype(np.float32)
    x = torch.from_numpy(seq).unsqueeze(0).to(device)
    lengths = torch.tensor([seq.shape[0]], dtype=torch.long).to(device)
    with torch.no_grad():
        logits = model(x, lengths)
        probs = F.softmax(logits, dim=1)[0]
    top_probs, top_idx = torch.topk(probs, k=3)
    top = [(vocab[int(i)], float(p)) for p, i in zip(top_probs, top_idx)]
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best_cls.pt")
    ap.add_argument("--record-dir", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--words", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    print(f"loaded {args.model}, {len(vocab)} glosses")
    model = ISLGRUClassifier(num_classes=len(vocab)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    record_dir = Path(args.record_dir) if args.record_dir else None
    prompts = []
    if record_dir is not None:
        wanted = [w.strip().lower() for w in args.words.split(",") if w.strip()]
        record_vocab = [g for g in vocab if not wanted or any(w in g.lower() for w in wanted)]
        for gloss in record_vocab:
            for rep in range(1, args.reps + 1):
                prompts.append((gloss, rep))
        print(f"record mode: {len(prompts)} clips to {record_dir}")
        print("n: skip word, r: redo last clip, q: quit")
    prompt_idx = 0
    last_saved = None

    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    state = {}
    times = []
    pred_text = "sign a word..."
    pred_conf = 0.0

    signing = False
    seg = []
    seg_present = []
    start_count = 0
    absent_count = 0
    still_count = 0
    moving_frames = 0
    prev_wrists = {}
    last_hand = {0: None, 63: None}
    hand_gap = {0: 0, 63: 0}

    def reset_segment():
        nonlocal signing, seg, seg_present, start_count
        nonlocal absent_count, still_count, moving_frames
        signing = False
        seg = []
        seg_present = []
        start_count = 0
        absent_count = 0
        still_count = 0
        moving_frames = 0

    def finish_segment(reason):
        nonlocal pred_text, pred_conf, prompt_idx, last_saved
        if not signing:
            return
        last_present = -1
        for i, present in enumerate(seg_present):
            if present:
                last_present = i
        frames = seg[:last_present + 1]
        present_trimmed = seg_present[:last_present + 1]
        if reason == "still":
            keep = len(frames) - still_count + 5
            if keep >= MIN_SEG_FRAMES:
                frames = frames[:keep]
                present_trimmed = present_trimmed[:keep]
        elif reason == "hands out" and len(frames) > MIN_SEG_FRAMES + 5:
            frames = frames[:-5]
            present_trimmed = present_trimmed[:-5]
        if len(frames) >= MIN_SEG_FRAMES:
            top = _classify(model, vocab, device, frames)
            pred_text, pred_conf = top[0]
            top_text = ", ".join(f"{name} {conf:.0%}" for name, conf in top)
            print(f"SEG {len(frames)} frames ({reason}) -> {top_text}")
            if record_dir is not None and prompt_idx < len(prompts):
                gloss, rep = prompts[prompt_idx]
                out_dir = record_dir / gloss
                out_dir.mkdir(parents=True, exist_ok=True)
                existing = sorted(out_dir.glob("team_*.npy"))
                existing = [p for p in existing
                            if not p.name.endswith("_hands_present.npy")]
                out_path = out_dir / f"team_{len(existing) + 1:03d}.npy"
                np.save(out_path, np.stack(frames).astype(np.float32))
                np.save(out_dir / f"team_{len(existing) + 1:03d}_hands_present.npy",
                        np.array(present_trimmed, dtype=bool))
                last_saved = out_path
                print(f"REC saved {out_path} ({gloss} rep {rep}/{args.reps})")
                prompt_idx += 1
                if prompt_idx >= len(prompts):
                    print("REC done: all prompts recorded")
        else:
            print(f"SEG discarded: only {len(frames)} frames ({reason})")
        reset_segment()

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
            for start, hand in ((0, left), (63, right)):
                if hand is not None:
                    last_hand[start] = vec[start:start + 63].copy()
                    hand_gap[start] = 0
                elif last_hand[start] is not None and hand_gap[start] < 5:
                    vec[start:start + 63] = last_hand[start]
                    hand_gap[start] += 1
            hands_present = left is not None or right is not None
            motion, prev_wrists = _wrist_motion(left, right, prev_wrists)

            if not signing:
                if hands_present:
                    start_count += 1
                    seg.append(vec)
                    seg_present.append(True)
                    if motion >= MOTION_SEEN_THRESH:
                        moving_frames += 1
                    if start_count >= START_FRAMES:
                        signing = True
                        absent_count = 0
                        still_count = 0
                else:
                    reset_segment()
            else:
                seg.append(vec)
                seg_present.append(hands_present)
                if hands_present:
                    absent_count = 0
                    if motion >= MOTION_SEEN_THRESH:
                        moving_frames += 1
                    if motion < STILL_MOTION:
                        still_count += 1
                    else:
                        still_count = 0
                else:
                    absent_count += 1
                    still_count = 0

                if absent_count >= END_ABSENT_FRAMES:
                    finish_segment("hands out")
                elif (still_count >= END_STILL_FRAMES
                        and moving_frames >= MOTION_SEEN_FRAMES
                        and len(seg) >= 30):
                    finish_segment("still")
                elif len(seg) >= MAX_SEG_FRAMES:
                    finish_segment("max length")

            _draw(frame, result.left_hand_landmarks, HAND_CONNECTIONS, (0, 255, 0))
            _draw(frame, result.right_hand_landmarks, HAND_CONNECTIONS, (0, 255, 0))
            _draw(frame, result.pose_landmarks, POSE_CONNECTIONS, (255, 200, 0))

            ms = (time.perf_counter() - t0) * 1000
            times.append(ms)
            fps = 1000.0 / ms if ms > 0 else 0.0
            display = cv2.flip(frame, 1)
            status = f"signing... {len(seg)} frames" if signing else "ready"
            cv2.putText(display, f"{fps:.1f} FPS  {ms:.1f} ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, f"{pred_text}  {pred_conf:.0%}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(display, f"{status}, space: predict now, c: clear, q: quit",
                        (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if record_dir is not None and prompt_idx < len(prompts):
                gloss, rep = prompts[prompt_idx]
                cv2.putText(display, f"Record: {gloss} ({rep}/{args.reps})  n: skip  r: redo",
                            (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("ISL demo - q to quit", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key == ord(" "):
                finish_segment("space")
            if key == ord("c"):
                reset_segment()
                print("cleared current segment")
            if record_dir is not None and key == ord("n"):
                if prompt_idx < len(prompts):
                    gloss, _ = prompts[prompt_idx]
                    while prompt_idx < len(prompts) and prompts[prompt_idx][0] == gloss:
                        prompt_idx += 1
                    reset_segment()
                    print(f"REC skipped {gloss}")
            if record_dir is not None and key == ord("r"):
                if last_saved is not None and last_saved.exists():
                    sidecar = last_saved.with_name(
                        last_saved.stem + "_hands_present.npy")
                    last_saved.unlink()
                    if sidecar.exists():
                        sidecar.unlink()
                    prompt_idx = max(0, prompt_idx - 1)
                    print(f"REC redo: deleted {last_saved}")
                    last_saved = None
                    reset_segment()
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