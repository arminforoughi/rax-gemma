"""First-person-view pick and stack (rax.fpv): segment once, lock on, stereo depth, grab, stack.

Three ways to run it, safest first:

    # 1. camera only, NO arm motion: is stereo depth working, does the lock hold?
    .venv-arm/bin/python examples/fpv_demo.py camera "red cup"

    # 2. the MuJoCo simulator (base Python with mujoco): the whole grab-and-stack
    python examples/fpv_demo.py sim

    # 3. the real SO-101 with its wrist OAK-D: MOVES THE ARM, needs --go
    RAX_DEPTH=1 .venv-arm/bin/python examples/fpv_demo.py arm "red block" "blue box" \\
        --port /dev/tty.usbmodemXXXX --go

``camera`` opens only the OAK-D, with stereo depth on, segments the prompt once
(YOLOE), then follows it with the OpenCV lock and prints, every frame, how far it is
(stereo, or size once too close), how it is turned, and how much of it has depth;
move the object or the camera by hand. Overlays are saved to ``--out``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def draw(bgr, seen, text):
    out = bgr.copy()
    if seen is not None:
        m = seen.mask.astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (0, 255, 0), 2)
        cv2.circle(out, (int(seen.uv[0]), int(seen.uv[1])), 4, (0, 255, 255), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


def camera_only(prompt, frames, out, seconds):
    """OAK-D alone, depth on: segment once, then lock + range every frame. No arm."""
    from rax.fpv import MaskLock, Range, YoloeSegmenter, best, image_axis, mask_depth
    try:
        from lerobot.cameras.oakd.camera_oakd import OAKDCamera
        from lerobot.cameras.oakd.configuration_oakd import OAKDCameraConfig
    except ImportError:
        from rax.robots.oakd import OAKDCamera, OAKDCameraConfig
    cam = OAKDCamera(OAKDCameraConfig(fps=30, width=640, height=480, use_depth=True,
                                      stereo_extended_disparity=True))
    print("opening the OAK-D with stereo depth ...")
    cam.connect()
    os.makedirs(out, exist_ok=True)
    seg = YoloeSegmenter([prompt])
    try:
        lock, rng, t0 = None, Range(), time.time()
        for k in range(frames):
            if time.time() - t0 > seconds:
                break
            bgr = cv2.cvtColor(cam.read_latest(), cv2.COLOR_RGB2BGR)
            depth = cam.read_depth().astype(np.float32).reshape(bgr.shape[:2]) / 1000.0
            if lock is None:
                s = best(seg.segment(bgr), label=prompt)
                if s is None:
                    print(f"{k:4d}  no {prompt} in view")
                    continue
                lock = MaskLock(bgr, s.mask)
                st = lock._state(True, "segmented")
            else:
                st = lock.update(bgr)
                if not st.ok:
                    print(f"{k:4d}  lost it — segmenting again")
                    lock = None
                    continue
            md = mask_depth(depth, st.mask)
            r = rng.update(md, st.area)
            ax = image_axis(st.mask)
            line = (f"{k:4d}  {st.how:9s} pts {st.points:3d}  scale {st.scale:4.2f}  "
                    + (f"{r.z_m*100:5.1f}cm ({r.source})" if r else "  no range")
                    + (f"  depth on {md.valid*100:3.0f}% of it, spread {md.spread_m*1000:.0f}mm"
                       if md else "  no stereo on it")
                    + ("" if ax is None else f"  axis {ax[0]:3.0f}deg x{ax[1]:.1f}"))
            print(line)
            if k % 5 == 0:
                from types import SimpleNamespace
                cv2.imwrite(os.path.join(out, f"fpv_{k:04d}.jpg"),
                            draw(bgr, SimpleNamespace(mask=st.mask, uv=st.centroid), line[6:60]))
    finally:
        cam.disconnect()
        print(f"overlays in {out}")


def sim():
    from rax.fpv import ColourSegmenter, Fpv, pick_and_stack
    from rax.fpv.sim import Block, FpvSimArm
    arm = FpvSimArm([Block("red block", 0.25, 0.06, (0.05, 0.025, 0.025), yaw_deg=30),
                     Block("blue box", 0.24, -0.06, (0.06, 0.06, 0.04))])
    arm.log = print
    arm.phase = lambda n, s="": print(f"[{n}] {s}")
    pick_and_stack(arm, Fpv(arm, ColourSegmenter(["red block", "blue box"])),
                   "red block", "blue box")
    arm._step(1.0)
    r, _ = arm.block_pose(0)
    b, _ = arm.block_pose(1)
    print(f"red block at {np.round(r*100, 1)} cm, blue box at {np.round(b*100, 1)} cm")


def real(what, onto, port, handeye):
    from rax.fpv import Fpv, YoloeSegmenter, pick_and_stack
    from rax.robots import make_arm
    if os.environ.get("RAX_DEPTH", "").lower() not in ("1", "true", "yes"):
        sys.exit("set RAX_DEPTH=1: the real arm needs the OAK-D's stereo depth for this")
    arm = make_arm("so101", port, handeye_file=handeye)
    arm.connect()
    try:
        fpv = Fpv(arm, YoloeSegmenter([what, onto]))
        pick_and_stack(arm, fpv, what, onto)
    finally:
        arm.move(arm.home, speed=1.0)
        arm.disconnect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["camera", "sim", "arm"])
    ap.add_argument("what", nargs="?", default="cup")
    ap.add_argument("onto", nargs="?", default="box")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", default=os.path.join(HERE, "fpv_frames"))
    ap.add_argument("--port", default=os.environ.get("RAX_ARM_PORT", ""))
    ap.add_argument("--handeye", default=None)
    ap.add_argument("--go", action="store_true", help="really move the arm")
    a = ap.parse_args()
    if a.mode == "camera":
        camera_only(a.what, a.frames, a.out, a.seconds)
    elif a.mode == "sim":
        sim()
    else:
        if not a.go:
            sys.exit("this moves the real arm: add --go")
        handeye = a.handeye or next((p for p in (os.path.join(HERE, "handeye_so101.json"),
                                                 os.path.join(HERE, "handeye_so101.example.json"))
                                     if os.path.exists(p)), None)
        real(a.what, a.onto, a.port, handeye)
