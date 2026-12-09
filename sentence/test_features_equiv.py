"""Self-test for isl_features.build_vector (equivalent checks to the
word-stage feature tests): shape, missing-hand zeros, wrist-relative
invariance to translation, pose shoulder normalisation."""

import numpy as np

from isl_features import build_vector, VECTOR_LEN

rng = np.random.default_rng(0)


def fake_hand(offset=(0.0, 0.0, 0.0)):
    hand = rng.normal(size=(21, 3)).astype(np.float32) * 0.05
    hand[0] = [0.5, 0.5, 0.0]
    hand[9] = [0.5, 0.42, 0.0]  # hand size 0.08
    return hand + np.array(offset, dtype=np.float32)


def fake_pose():
    pose = rng.normal(size=(33, 3)).astype(np.float32) * 0.02
    pose[11] = [0.4, 0.3, 0.0]   # left shoulder
    pose[12] = [0.6, 0.3, 0.0]   # right shoulder -> width 0.2
    pose[0] = [0.5, 0.2, 0.0]    # nose
    return pose


# 1. shape and dtype
v = build_vector(fake_hand(), fake_hand(), fake_pose(), {})
assert v.shape == (VECTOR_LEN,) and v.dtype == np.float32, (v.shape, v.dtype)
print("PASS shape/dtype")

# 2. missing hands -> zero blocks; missing pose -> zero pose block
v = build_vector(None, None, None, {})
assert np.all(v == 0)
v = build_vector(fake_hand(), None, fake_pose(), {})
assert np.all(v[63:126] == 0) and np.any(v[:63] != 0)
print("PASS missing -> zeros")

# 3. hand block is translation invariant (wrist-relative)
h = fake_hand()
v1 = build_vector(h, None, None, {})
v2 = build_vector(h + np.array([0.3, -0.2, 0.1], dtype=np.float32), None, None, {})
assert np.allclose(v1[:63], v2[:63], atol=1e-5)
print("PASS hand translation invariance")

# 4. pose: nose y relative to shoulder midpoint / width = (0.2-0.3)/0.2 = -0.5
v = build_vector(None, None, fake_pose(), {})
nose = v[126:129]
assert abs(nose[1] - (-0.5)) < 1e-5, nose
print("PASS pose shoulder normalisation")

print("all feature tests passed")
