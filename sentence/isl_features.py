"""153-float landmark feature vector, reimplemented from the project spec.

Layout:
  [0:63]    left hand shape  (21 landmarks x 3, wrist-relative, / hand size)
  [63:126]  right hand shape (same)
  [126:153] pose             (9 kept landmarks x 3, shoulder-midpoint-relative,
                              / shoulder width)
Missing hand or pose -> zeros in that block. This matches the word-stage
feature definition so sentence landmarks are directly comparable.
"""

import numpy as np

POSE_KEEP = [0, 7, 8, 11, 12, 13, 14, 15, 16]
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
HAND_SIZE_LANDMARK = 9
VECTOR_LEN = 153


def _normalise_hand(hand):
    """hand: (21, 3) array or None -> (63,) float32, wrist-relative."""
    if hand is None:
        return np.zeros(63, dtype=np.float32)
    hand = np.asarray(hand, dtype=np.float32)
    rel = hand - hand[0]
    hand_size = float(np.linalg.norm(hand[HAND_SIZE_LANDMARK] - hand[0]))
    if hand_size < 1e-6:
        hand_size = 1.0
    return (rel / hand_size).reshape(-1).astype(np.float32)


def _normalise_pose(pose, state):
    """pose: (33, 3) array or None -> (27,) float32, shoulder-relative."""
    if pose is None:
        return np.zeros(27, dtype=np.float32)
    pose = np.asarray(pose, dtype=np.float32)
    shoulder_mid = (pose[LEFT_SHOULDER] + pose[RIGHT_SHOULDER]) / 2.0
    width = float(np.linalg.norm(pose[LEFT_SHOULDER] - pose[RIGHT_SHOULDER]))
    if width < 1e-6:
        width = state.get("shoulder_width", 1.0)
    else:
        state["shoulder_width"] = width
    kept = pose[POSE_KEEP]
    return ((kept - shoulder_mid) / width).reshape(-1).astype(np.float32)


def build_vector(left_hand, right_hand, pose, state=None):
    """left_hand/right_hand: (21, 3) or None. pose: (33, 3) or None.
    Returns (153,) float32. state is a dict, created if not given."""
    if state is None:
        state = {}
    vec = np.concatenate([
        _normalise_hand(left_hand),
        _normalise_hand(right_hand),
        _normalise_pose(pose, state),
    ])
    assert vec.shape == (VECTOR_LEN,), vec.shape
    return vec.astype(np.float32)
