"""rax.fpv: segment once, lock on, range from stereo then size, pose, grab and stack."""

import math

import cv2
import numpy as np
import pytest

from rax.fpv import (ColourSegmenter, Fpv, MaskLock, Range, fit_pose, image_axis,
                     mask_depth, roll_for_yaw)
from rax.fpv.grab import jaw_angle


def _scene(cx, cy, s=1.0, textured=True, size=(640, 480)):
    """An object (textured or plain red) centred at (cx, cy), scaled by s."""
    rng = np.random.default_rng(1)
    w, h = size
    img = np.full((h, w, 3), 200, np.uint8)
    tex = rng.integers(0, 255, (60, 90, 3), dtype=np.uint8) if textured else \
        np.tile(np.array([30, 30, 210], np.uint8), (60, 90, 1))
    tex = cv2.GaussianBlur(tex, (3, 3), 0) if textured else tex
    tw, th = int(90 * s), int(60 * s)
    patch = cv2.resize(tex, (tw, th))
    x0, y0 = int(cx - tw / 2), int(cy - th / 2)
    img[y0:y0 + th, x0:x0 + tw] = patch
    mask = np.zeros((h, w), bool)
    mask[y0:y0 + th, x0:x0 + tw] = True
    return img, mask


@pytest.mark.parametrize("textured", [True, False])
def test_the_lock_follows_a_moving_growing_object(textured):
    img, mask = _scene(300, 240, textured=textured)
    lock = MaskLock(img, mask)
    cx, cy, s = 300, 240, 1.0
    for _ in range(8):                                   # walking closer and to the side
        cx, cy, s = cx + 4, cy - 2, s * 1.03
        st = lock.update(_scene(cx, cy, s, textured=textured)[0])
        assert st.ok
    assert abs(st.centroid[0] - cx) < 3 and abs(st.centroid[1] - cy) < 3
    assert abs(st.scale - s) < 0.06


def test_range_hands_over_from_stereo_to_size_up_close():
    depth = np.full((100, 100), 0.30, np.float32)
    mask = np.zeros((100, 100), bool)
    mask[40:60, 40:60] = True
    rng = Range()
    r = rng.update(mask_depth(depth, mask), int(mask.sum()))
    assert r.source == "stereo" and abs(r.z_m - 0.30) < 1e-6
    blind = np.zeros_like(depth)                          # too close: stereo goes blank
    assert mask_depth(blind, mask) is None
    r = rng.update(None, int(mask.sum()) * 4)             # 4x the area: half the distance
    assert r.source == "size" and abs(r.z_m - 0.15) < 1e-6


def test_pose_of_a_box_from_its_top_and_a_side():
    rng = np.random.default_rng(0)
    L, W, H, yaw = 0.05, 0.025, 0.03, 30.0
    a = math.radians(yaw)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    top = rng.uniform([-L / 2, -W / 2], [L / 2, W / 2], (800, 2))
    side = np.column_stack([rng.uniform(-L / 2, L / 2, 300), np.full(300, -W / 2)])
    xy = np.vstack([top, side]) @ R.T + [0.25, 0.05]
    z = np.concatenate([np.full(800, H), rng.uniform(0, H, 300)])
    p = fit_pose(np.column_stack([xy, z + rng.normal(0, 0.001, 1100)]), table_z=0.0)
    assert abs(p.top_z - H) < 0.003 and abs(p.height - H) < 0.003
    assert np.hypot(*(p.center[:2] - [0.25, 0.05])) < 0.004
    assert abs(((p.yaw_deg - yaw + 90) % 180) - 90) < 4
    assert abs(p.length - L) < 0.006 and abs(p.width - W) < 0.006


def test_image_axis_of_a_long_mask():
    m = np.zeros((200, 200), np.uint8)
    cv2.ellipse(m, (100, 100), (60, 15), 30, 0, 360, 1, -1)
    ang, elong = image_axis(m > 0)
    assert abs(ang - 30) < 2 and elong > 3


def test_the_jaws_close_across_the_object():
    from rax.pick.sim import SimArm
    arm = SimArm()
    for yaw in (0, 30, 75, 120):
        q = arm.joints().copy()
        q[arm.roll] = roll_for_yaw(arm, q, yaw)
        assert abs(((jaw_angle(arm, q) - (yaw + 90) + 90) % 180) - 90) < 2


mujoco = pytest.importorskip("mujoco")


@pytest.mark.parametrize("red,blue", [
    ((0.25, 0.06, 30), (0.24, -0.06, 0)),
    ((0.23, -0.05, 100), (0.26, 0.07, 20)),
    ((0.27, 0.02, 0), (0.21, -0.08, 45)),
])
def test_grab_and_stack_in_the_simulator(red, blue):
    from rax.fpv import pick_and_stack
    from rax.fpv.sim import Block, FpvSimArm
    arm = FpvSimArm([Block("red block", red[0], red[1], (0.05, 0.025, 0.025), yaw_deg=red[2]),
                     Block("blue box", blue[0], blue[1], (0.06, 0.06, 0.04), yaw_deg=blue[2])])
    fpv = Fpv(arm, ColourSegmenter(["red block", "blue box"]))
    pick_and_stack(arm, fpv, "red block", "blue box")
    arm._step(1.0)
    r, _ = arm.block_pose(0)
    b, _ = arm.block_pose(1)
    assert abs(r[2] - (0.04 + 0.0125)) < 0.004, f"red block at z={r[2]:.3f}: not on top"
    assert np.hypot(*(r[:2] - b[:2])) < 0.015
