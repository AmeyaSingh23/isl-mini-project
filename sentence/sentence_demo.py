"""Live sentence demo for the ISL GRU-CTC sentence models.

Modes:
  webcam (default): sign a full sentence; the demo segments on hand
    presence (hands out for ~0.4 s ends the sentence, Space forces an
    end), extracts the same 153-float landmarks as training, decodes
    with CTC, and shows the English rendering.
  --npy PATH: decode one saved [T,153] landmark clip (rehearsal/smoke
    test without a webcam).
  --self-test: pure-numpy checks of segmentation + greedy collapse.

Decoding shown on screen is closed-set length-normalised CTC over the
demo sentence list (--demo-ids). That constraint is disclosed on
screen as "demo list mode": it is sentence identification over a known
list, not open-vocabulary transcription. The terminal also prints the
open greedy decode for comparison.

Default model: models/best_ctc_sent100_bigru.pt (Video-mode accuracy
checkpoint). For a causal comparison use models/best_ctc_sent100.pt.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

START_FRAMES = 5
END_ABSENT_FRAMES = 12
MIN_SEG_FRAMES = 25
MAX_SEG_FRAMES = 300
HOLD_LAST_VALID = 5

DEFAULT_DEMO_IDS = "S005,S002,S012,S006,S003,S004,S017,S068,S070,S061,S051,S079,S067"
NEG = float("-inf")


# ---------- pure-numpy helpers (self-testable without torch) ----------

def greedy_collapse(logp):
    """logp [T,C] -> gloss indices (argmax, collapse repeats/blanks)."""
    seq, prev = [], None
    for t in range(logp.shape[0]):
        cur = int(np.argmax(logp[t]))
        if cur != prev and cur != 0:
            seq.append(cur)
        prev = cur
    return seq


def _logsumexp2(a, b):
    if a == NEG:
        return b
    if b == NEG:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def ctc_forward_logprob(logp, target):
    """Exact log P(target | logp) via the CTC forward algorithm."""
    T = logp.shape[0]
    ext = [0]
    for s in target:
        ext += [s, 0]
    S = len(ext)
    alpha = np.full((T, S), NEG)
    alpha[0, 0] = logp[0, 0]
    if S > 1:
        alpha[0, 1] = logp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            terms = [alpha[t - 1, s]]
            if s - 1 >= 0:
                terms.append(alpha[t - 1, s - 1])
            if s - 2 >= 0 and ext[s] != 0 and ext[s] != ext[s - 2]:
                terms.append(alpha[t - 1, s - 2])
            m = max(terms)
            alpha[t, s] = (m + math.log(sum(math.exp(x - m) for x in terms))
                           + logp[t, ext[s]]) if m != NEG else NEG
    return _logsumexp2(alpha[T - 1, S - 1], alpha[T - 1, S - 2]) if S > 1 else alpha[T - 1, 0]


class Segmenter:
    """Hands-present segmentation for one continuous sentence."""

    def __init__(self):
        self.frames = []
        self.present = []
        self.active = False
        self.start_run = 0
        self.absent_run = 0

    def push(self, vec, present, force_end=False):
        """Returns (frames [T,153], present [T,2], reason) or None."""
        if not self.active:
            if present.any():
                self.start_run += 1
                self.frames.append(vec)
                self.present.append(present)
                if self.start_run >= START_FRAMES:
                    self.active = True
                    self.absent_run = 0
            else:
                self.start_run = 0
                self.frames, self.present = [], []
            return None
        self.frames.append(vec)
        self.present.append(present)
        if present.any():
            self.absent_run = 0
        else:
            self.absent_run += 1
        reason = None
        if force_end:
            reason = "space"
        elif self.absent_run >= END_ABSENT_FRAMES:
            reason = "hands out"
        elif len(self.frames) >= MAX_SEG_FRAMES:
            reason = "max length"
        if reason is None:
            return None
        frames = np.stack(self.frames)
        pres = np.stack(self.present)
        self.frames, self.present = [], []
        self.active = False
        self.start_run = 0
        self.absent_run = 0
        # trim trailing no-hand frames (keep 3-frame margin)
        idx = np.where(pres.any(axis=1))[0]
        if len(idx):
            b = min(len(frames), int(idx[-1]) + 4)
            frames, pres = frames[:b], pres[:b]
        if len(frames) < MIN_SEG_FRAMES:
            return ("discard", len(frames), reason)
        return (frames, pres, reason)


def apply_hold_last_valid(frames, pres):
    """Fill missing-hand blocks from the last valid block for gaps
    <= HOLD_LAST_VALID frames (word-stage flicker fix)."""
    out = frames.copy()
    last = {0: None, 63: None}
    gap = {0: 0, 63: 0}
    for t in range(len(out)):
        for block, side in ((0, 0), (63, 1)):
            if pres[t, side]:
                last[block] = out[t, block:block + 63].copy()
                gap[block] = 0
            elif last[block] is not None and gap[block] < HOLD_LAST_VALID:
                out[t, block:block + 63] = last[block]
                gap[block] += 1
    return out


def self_test():
    seg = Segmenter()
    out = None
    stream = ([True] * 40) + ([False] * 20)
    for i, p in enumerate(stream):
        r = seg.push(np.full(153, i, dtype=np.float32),
                     np.array([p, p], dtype=bool))
        if r is not None:
            out = r
    assert out is not None and out[0].shape[1] == 153 and out[2] == "hands out", out
    logp = np.full((6, 4), -9.0)
    logp[:, 0] = -1.0
    logp[1, 2] = 0.0
    logp[2, 2] = 0.0
    logp[4, 3] = 0.0
    assert greedy_collapse(logp) == [2, 3]
    lp = ctc_forward_logprob(logp, [2, 3])
    assert np.isfinite(lp)
    print("self-test PASS: segmentation, greedy collapse, CTC forward")


# ---------- model side (torch imported lazily) ----------

def load_gloss_map(path):
    rows = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        rows[r["sentence_id"].strip()] = {
            "english": r["english"].strip(),
            "gloss": r["gloss_sequence"].split(),
        }
    return rows


def load_model(model_path):
    import torch
    from train_ctc_sent import ISLGRUCTC
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = ISLGRUCTC(num_classes=ckpt["num_classes"],
                      enrich=cfg.get("enrich", False),
                      conv_front=cfg.get("conv_front", False),
                      bidirectional=cfg.get("bidirectional", False))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def clip_logp(model, arr):
    import torch
    x = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)
    lengths = torch.tensor([arr.shape[0]])
    with torch.no_grad():
        log_probs = model(x, lengths)  # (T, 1, C)
    eff = (arr.shape[0] + 1) // 2 if getattr(model, "conv_front", False) else arr.shape[0]
    return log_probs[:eff, 0].numpy()


def decode_clip(model, ckpt, gloss_rows, demo_ids, arr, pres=None):
    vocab = ckpt["vocab"]
    idx2gloss = {i: g for g, i in vocab.items()}
    if pres is not None:
        arr = apply_hold_last_valid(arr, pres)
    t0 = time.perf_counter()
    logp = clip_logp(model, arr)
    greedy_seq = greedy_collapse(logp)
    greedy_gloss = " ".join(idx2gloss.get(i, "?") for i in greedy_seq)
    best_sid, best_lp = None, NEG
    for sid in demo_ids:
        if sid not in gloss_rows:
            continue
        seq = [vocab[g] for g in gloss_rows[sid]["gloss"] if g in vocab]
        if len(seq) != len(gloss_rows[sid]["gloss"]):
            continue
        lp = ctc_forward_logprob(logp, seq) / max(len(seq), 1)
        if lp > best_lp:
            best_sid, best_lp = sid, lp
    decode_ms = (time.perf_counter() - t0) * 1000.0
    scored = []
    for sid in demo_ids:
        if sid not in gloss_rows:
            continue
        seq = [vocab[g] for g in gloss_rows[sid]["gloss"] if g in vocab]
        if len(seq) != len(gloss_rows[sid]["gloss"]):
            continue
        scored.append((sid, ctc_forward_logprob(logp, seq) / max(len(seq), 1)))
    scored.sort(key=lambda kv: -kv[1])
    return {
        "greedy_gloss": greedy_gloss,
        "sid": best_sid,
        "gloss": " ".join(gloss_rows[best_sid]["gloss"]) if best_sid else "",
        "english": gloss_rows[best_sid]["english"] if best_sid else "",
        "decode_ms": decode_ms,
        "frames": int(arr.shape[0]),
        "top3": scored[:3],
    }


def print_result(res, reason=""):
    print(f"SEG {res['frames']} frames ({reason}) decode {res['decode_ms']:.1f} ms")
    print(f"  greedy (open):   {res['greedy_gloss'] or '(empty)'}")
    print(f"  demo-list match: {res['sid']}  {res['gloss']}")
    print(f"  English:         {res['english']}")
    if res.get("top3"):
        print("  top3: " + " | ".join(f"{sid} {score:.2f}" for sid, score in res["top3"]))


def run_npy(args, model, ckpt, gloss_rows, demo_ids):
    arr = np.load(args.npy).astype(np.float32)
    pres = None
    hands_path = Path(args.npy).with_name(Path(args.npy).stem + "_hands_present.npy")
    if hands_path.exists():
        h = np.load(hands_path)
        pres = h if h.ndim == 2 else np.stack([h, h], axis=1)
    res = decode_clip(model, ckpt, gloss_rows, demo_ids, arr, pres)
    print_result(res, reason="file")
    return res


HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),
                    (9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
                    (13,17),(17,18),(18,19),(19,20),(0,17)]
POSE_CONNECTIONS = [(11,12),(11,13),(13,15),(12,14),(14,16),(0,11),(0,12)]


def _lm_points(landmarks, w, h):
    """Normalised landmarks -> pixel points on the mirrored view."""
    if not landmarks:
        return None
    if isinstance(landmarks, list) and len(landmarks) == 1 and isinstance(landmarks[0], list):
        landmarks = landmarks[0]
    if len(landmarks) == 0:
        return None
    return [(int((1.0 - lm.x) * w), int(lm.y * h)) for lm in landmarks]


def draw_skeleton(cv2, view, result):
    """Draw pose (blue) and hand (green) landmarks + connections."""
    h, w = view.shape[:2]
    pose = _lm_points(result.pose_landmarks, w, h)
    if pose:
        for a, b in POSE_CONNECTIONS:
            if a < len(pose) and b < len(pose):
                cv2.line(view, pose[a], pose[b], (255, 180, 60), 2)
        for pt in pose:
            cv2.circle(view, pt, 3, (255, 180, 60), -1)
    for landmarks in (result.left_hand_landmarks, result.right_hand_landmarks):
        hand = _lm_points(landmarks, w, h)
        if not hand:
            continue
        for a, b in HAND_CONNECTIONS:
            if a < len(hand) and b < len(hand):
                cv2.line(view, hand[a], hand[b], (60, 230, 60), 2)
        for pt in hand:
            cv2.circle(view, pt, 3, (60, 230, 60), -1)


def run_webcam(args, model, ckpt, gloss_rows, demo_ids):
    import cv2
    import mediapipe as mp
    from isl_features import build_vector

    def to_array(landmarks):
        if not landmarks:
            return None
        if isinstance(landmarks, list) and len(landmarks) == 1 and isinstance(landmarks[0], list):
            landmarks = landmarks[0]
        if len(landmarks) == 0:
            return None
        return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=args.landmarker),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    seg = Segmenter()
    state = {}
    last = {"english": "sign a sentence, then hands out", "gloss": ""}
    saved = 0
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("webcam did not open")
    print("webcam open: sign continuously; hands out ends the sentence; "
          "Space forces end; q/Esc quits")
    with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.monotonic() * 1000)
            result = landmarker.detect_for_video(mp_image, ts)
            left = to_array(result.left_hand_landmarks)
            right = to_array(result.right_hand_landmarks)
            pose = to_array(result.pose_landmarks)
            vec = build_vector(left, right, pose, state)
            present = np.array([left is not None, right is not None], dtype=bool)
            key = cv2.waitKey(1) & 0xFF
            out = seg.push(vec, present, force_end=(key == 32))
            if out is not None:
                if isinstance(out[0], str):  # ("discard", n, reason) vs (frames, pres, reason)
                    print(f"segment discarded: {out[1]} frames ({out[2]})")
                else:
                    frames, pres, reason = out
                    res = decode_clip(model, ckpt, gloss_rows, demo_ids, frames, pres)
                    print_result(res, reason=reason)
                    last = res
                    if save_dir:
                        saved += 1
                        np.save(save_dir / f"sent_{saved:03d}.npy", frames)
                        np.save(save_dir / f"sent_{saved:03d}_hands_present.npy", pres)
            view = cv2.flip(frame, 1)
            draw_skeleton(cv2, view, result)
            cv2.putText(view, last["english"], (16, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(view, last["gloss"], (16, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(view, "demo list mode", (16, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.imshow("ISL sentence demo", view)
            if key in (ord("q"), 27):
                break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_ctc_sent100_bigru.pt")
    ap.add_argument("--gloss-map", default="gloss_map.csv")
    ap.add_argument("--landmarker", default="holistic_landmarker.task")
    ap.add_argument("--demo-ids", default=DEFAULT_DEMO_IDS)
    ap.add_argument("--npy", default="")
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    base = Path(__file__).parent
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = base / model_path
    gloss_path = Path(args.gloss_map)
    if not gloss_path.is_absolute():
        gloss_path = base / gloss_path
    gloss_rows = load_gloss_map(gloss_path)
    demo_ids = [s.strip() for s in args.demo_ids.split(",") if s.strip()]
    model, ckpt = load_model(model_path)
    print(f"loaded {model_path.name}, {len(ckpt['vocab'])} glosses, "
          f"demo list: {','.join(demo_ids)}")
    if args.npy:
        run_npy(args, model, ckpt, gloss_rows, demo_ids)
    else:
        run_webcam(args, model, ckpt, gloss_rows, demo_ids)


if __name__ == "__main__":
    main()
