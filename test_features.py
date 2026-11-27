"""Tests for features.py -- no webcam / MediaPipe needed.
Run: python test_features.py
"""

import numpy as np

from features import VECTOR_LEN, build_vector


def fake_hand(origin=(0.5, 0.5, 0.0), scale=0.1):
    rng = np.random.default_rng(0)
    hand = rng.normal(0, 1, (21, 3)).astype(np.float32) * scale
    hand += np.array(origin, dtype=np.float32)
    return hand


def fake_pose(shoulder_width=0.4, x_offset=0.0):
    mid = np.array([0.5 + x_offset, 0.4, 0], dtype=np.float32)
    offsets = {0: (0, -0.5, 0), 7: (-0.4, -0.4, 0), 8: (0.4, -0.4, 0),
               11: (-0.5, 0, 0), 12: (0.5, 0, 0), 13: (-0.7, 0.5, 0),
               14: (0.7, 0.5, 0), 15: (-0.8, 1.0, 0), 16: (0.8, 1.0, 0)}
    pose = np.zeros((33, 3), dtype=np.float32)
    for idx, off in offsets.items():
        pose[idx] = mid + np.array(off, dtype=np.float32) * shoulder_width
    return pose


def test_vector_length():
    v = build_vector(fake_hand(), fake_hand(), fake_pose(), {})
    assert v.shape == (VECTOR_LEN,), v.shape
    assert v.dtype == np.float32


def test_scale_and_translation_invariance():
    h1 = fake_hand(origin=(0.5, 0.5, 0), scale=0.1)
    h2 = h1 * 2 + np.array([0.3, -0.2, 0.1], dtype=np.float32)
    v1 = build_vector(h1, None, fake_pose(), {})
    v2 = build_vector(h2, None, fake_pose(), {})
    assert np.allclose(v1[:63], v2[:63], atol=1e-5), "hand shape not scale/translation invariant"
    p1 = build_vector(None, None, fake_pose(0.4, 0.0), {})
    p2 = build_vector(None, None, fake_pose(0.8, 0.3), {})
    assert np.allclose(p1[126:], p2[126:], atol=1e-5), "pose not scale/translation invariant"


def test_missing_hand_is_zeros():
    v = build_vector(None, fake_hand(), fake_pose(), {})
    assert np.all(v[:63] == 0), "missing left hand should be zeros"
    assert np.any(v[63:126] != 0), "present right hand should be non-zero"


def test_missing_shoulders_reuse_width():
    state = {}
    build_vector(None, None, fake_pose(0.4), state)
    assert abs(state["shoulder_width"] - 0.4) < 1e-6
    bad = fake_pose(0.0)
    v = build_vector(None, None, bad, state)
    assert np.all(np.isfinite(v))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
    print("all features tests passed")