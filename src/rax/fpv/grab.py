"""Grab an object seen through the wrist camera, and put it on top of another.

    fpv = Fpv(arm, YoloeSegmenter(["red block", "blue box"]))
    held = grab(arm, fpv, "red block")
    stack_on(arm, fpv, "blue box", held)

``grab``: from home, segment the object once and lock on it; measure its 3D pose with
stereo; hover above it and re-centre on the locked mask (range from its size once
stereo is too close to read); turn the wrist so the jaws close across its short side
(from the arm's own kinematics and the measured yaw); go straight down to a height
set by the object's measured top and height; close; lift.

``stack_on``: lock on the second object, measure its top, carry the held one over it
and release it just above that top. Right above it the held object hides it from the
camera, so the final position is the 3D fix taken from further away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rax.pick.arm import bearing_of, fold, solve, steepest, straight_down, with_pan, pan_for_bearing

from .engine import Fpv, Seen


@dataclass
class FpvConfig:
    # where to look from: high and back, so the table is 20-30cm from the camera (the
    # stereo's good range; from the SO-101's home pose it is ~15cm, half of it blank)
    look_tip: tuple[float, float, float] = (0.18, 0.0, 0.18)
    look_pitch: float = 45.0
    hover_m: float = 0.08            # fingertips this far above the object's top to line up
    centre_iters: int = 4
    centre_tol_m: float = 0.005
    max_nudge_m: float = 0.04         # largest single correction while lining up
    pitch_hi: float = 90.0            # straight down if the arm can ...
    pitch_lo: float = 50.0            # ... else the steepest it can
    grasp_below_top: float = 0.015    # close this far under the top (at least) ...
    grasp_share: float = 0.45         # ... or this share of the height, if more
    grasp_max_below: float = 0.04     # but never deeper than this under the top
    min_tip_z: float = 0.006          # never put the fingertips lower than this
    open_pct: float = 80.0
    lift_m: float = 0.10
    release_above_m: float = 0.006    # let go this far above touching
    twist_min_elong: float = 1.25     # square the jaws only to an object longer than wide
    settle_frames: int = 3            # frames to read after each move


@dataclass
class Held:
    label: str
    hang_m: float                    # fingertip height above the held object's bottom
    pose: object
    grip_pct: float
    roll: float
    pitch: float


def _say(arm, msg):
    (getattr(arm, "log", None) or print)(msg)


def _phase(arm, name, note=""):
    f = getattr(arm, "phase", None)
    if f:
        f(name, note)


def _read(fpv: Fpv, n: int, relock: bool = True) -> Seen | None:
    """A few frames on the locked object; ``relock`` first (after a move)."""
    s = fpv.relock() if relock else None
    for _ in range(max(1, n - (s is not None))):
        s = fpv.update() or s
    return s


def _where(s: Seen | None) -> np.ndarray | None:
    """Base-frame centre to aim at: the stereo pose, else the point under the centroid."""
    if s is None:
        return None
    if s.range_source == "stereo" and s.pose is not None:
        return s.pose.center
    if s.surface is not None:
        return s.surface
    return None if s.pose is None else s.pose.center


def jaw_angle(arm, q) -> float:
    """The base-frame direction (degrees) the jaws close along, from the arm's model."""
    T = np.asarray(arm.kin.forward_kinematics(np.asarray(q, float)))
    x = T[:3, 0]
    return math.degrees(math.atan2(x[1], x[0])) % 180.0


def roll_for_yaw(arm, q, yaw_deg: float) -> float:
    """The wrist roll, nearest the current one, that has the jaws close ACROSS an object
    whose long axis is ``yaw_deg`` (so they close along its short side)."""
    want = (yaw_deg + 90.0) % 180.0
    q = np.asarray(q, float).copy()
    now = float(q[arm.roll])
    best = None
    for r in np.arange(arm.lo[arm.roll], arm.hi[arm.roll] + 0.1, 1.0):
        q[arm.roll] = r
        err = abs(fold(jaw_angle(arm, q) - want))
        key = (round(err), abs(r - now))
        if best is None or key < best[0]:
            best = (key, float(r))
    return best[1]


def _hover(arm, xyz, top_z, cfg, roll):
    p = (float(xyz[0]), float(xyz[1]), float(top_z) + cfg.hover_m)
    q = arm.joints()
    arm.move(with_pan(arm, q, pan_for_bearing(arm, q, bearing_of(p))), speed=1.0, settle=0.15)
    q, pitch = steepest(arm, p, cfg.pitch_hi, cfg.pitch_lo, roll, tol=0.006)
    if q is None:
        raise RuntimeError(f"cannot hover over ({p[0]*100:+.1f},{p[1]*100:+.1f})cm "
                           f"at {p[2]*100:.0f}cm")
    arm.move(q, speed=1.0, settle=0.25)
    return np.array(p), pitch


def _centre(arm, fpv, p, pitch, roll, cfg) -> np.ndarray:
    """Nudge the hover until the fingertip is over the locked object (closed loop)."""
    for k in range(cfg.centre_iters):
        s = _read(fpv, cfg.settle_frames)
        c = _where(s)
        if c is None:
            _say(arm, f"        centre {k+1}: lost it — holding here")
            break
        tip = arm.tip(arm.joints())
        err = np.array([c[0] - tip[0], c[1] - tip[1]])
        _say(arm, f"        centre {k+1}: {np.hypot(*err)*100:.1f}cm off "
                  f"({s.range_source}, {s.z_cam*100 if s.z_cam else float('nan'):.0f}cm away)")
        if np.hypot(*err) < cfg.centre_tol_m:
            break
        n = np.hypot(*err)
        if n > cfg.max_nudge_m:
            err *= cfg.max_nudge_m / n
        p = np.array([p[0] + err[0], p[1] + err[1], p[2]])
        q = solve(arm, p, pitch, roll, tol=0.006)
        if q is None:
            _say(arm, "        centre: that nudge is out of reach — holding here")
            break
        arm.move(q, speed=0.8, settle=0.2)
    return p


def look(arm, cfg: FpvConfig, roll: float | None = None) -> None:
    """Go to the look pose (keeping ``roll``: a held object stays turned as it is)."""
    roll = float(arm.joints()[arm.roll]) if roll is None else roll
    q = solve(arm, cfg.look_tip, cfg.look_pitch, roll, tol=0.01)
    arm.move(arm.home if q is None else q, speed=1.2, settle=0.3)


def grab(arm, fpv: Fpv, label: str, cfg: FpvConfig | None = None) -> Held:
    cfg = cfg or FpvConfig()
    _phase(arm, "LOOK", f"finding the {label}")
    look(arm, cfg, float(arm.home[arm.roll]))
    s = fpv.acquire(label)
    if s is None:
        raise RuntimeError(f"no {label} in view")
    s = _read(fpv, cfg.settle_frames) or s
    xyz = _where(s)
    if xyz is None:                  # no depth at all: the table plane under the centroid
        xy = arm.cast(s.uv, s.q)
        if xy is None:
            raise RuntimeError(f"cannot tell where the {label} is (no depth, no hand-eye)")
        xyz = np.array([xy[0], xy[1], fpv.table_z])
    pose = s.pose
    top = pose.top_z if pose is not None else fpv.table_z + 0.03
    _say(arm, f"        {label}: ({xyz[0]*100:+.1f},{xyz[1]*100:+.1f})cm, top {top*100:.1f}cm"
              + ("" if pose is None else
                 f", {pose.length*100:.1f}x{pose.width*100:.1f}cm, yaw {pose.yaw_deg:.0f}deg")
              + f" [{s.range_source}]")

    _phase(arm, "HOVER", f"over the {label}")
    roll = float(arm.joints()[arm.roll])
    if pose is not None and pose.elongation >= cfg.twist_min_elong:
        roll = roll_for_yaw(arm, arm.joints(), pose.yaw_deg)
    arm.grip(cfg.open_pct)
    p, pitch = _hover(arm, xyz, top, cfg, roll)
    p = _centre(arm, fpv, p, pitch, roll, cfg)
    pose = fpv.pose or pose
    if pose is not None and pose.elongation >= cfg.twist_min_elong:
        r2 = roll_for_yaw(arm, arm.joints(), pose.yaw_deg)
        if abs(r2 - roll) > 2:
            _say(arm, f"        twist: jaws across its {pose.yaw_deg:.0f}deg axis "
                      f"(roll {roll:.0f} -> {r2:.0f})")
            roll = r2
            q = solve(arm, p, pitch, roll, tol=0.006)
            if q is not None:
                arm.move(q, speed=1.0, settle=0.2)
    top = pose.top_z if pose is not None else top
    height = pose.height if pose is not None else 0.03
    bottom = top - height
    below = min(max(cfg.grasp_below_top, cfg.grasp_share * height), cfg.grasp_max_below)
    z = max(top - below, bottom + cfg.min_tip_z, fpv.table_z + cfg.min_tip_z)

    _phase(arm, "DESCEND", f"to {z*100:.1f}cm")
    reached = straight_down(arm, z, pitch, roll)
    _phase(arm, "GRASP", "closing")
    held = arm.close(cfg.open_pct)
    grip = float(arm.grip_pos())
    if not held:
        arm.release()
        raise RuntimeError(f"closed on nothing (jaws at {grip:.1f})")
    _phase(arm, "LIFT", "lifting")
    tip = arm.tip(arm.joints())
    q = solve(arm, (tip[0], tip[1], reached + cfg.lift_m), pitch, roll, tol=0.01)
    if q is not None:
        arm.move(q, speed=1.0, settle=0.15)
    fpv.release()
    return Held(label, float(reached - bottom), pose, grip, roll, pitch)


def stack_on(arm, fpv: Fpv, label: str, held: Held, cfg: FpvConfig | None = None):
    """Put the held object on top of ``label``. Returns where it was released."""
    cfg = cfg or FpvConfig()
    _phase(arm, "LOOK", f"finding the {label} to stack on")
    # the held object hangs in front of the camera: look from wherever it does not
    # hide the one below (a partly hidden top gives a wrong centre)
    x, y, z = cfg.look_tip
    s = None
    for tip in ((x, y, z), (x, y + 0.07, z), (x, y - 0.07, z), (x - 0.03, y, z + 0.03)):
        q = solve(arm, tip, cfg.look_pitch, float(arm.home[arm.roll]), tol=0.01)
        if q is None:
            continue
        arm.move(q, speed=1.2, settle=0.3)       # home roll: the camera turns with the wrist
        s = fpv.acquire(label, occluder=held.label)
        if s is not None:
            s = _read(fpv, cfg.settle_frames, relock=False) or s
            if fpv.pose_whole:
                break
            _say(arm, f"        the {held.label} hides part of the {label} — looking again")
    if s is None:
        raise RuntimeError(f"no {label} in view to stack on")
    xyz = _where(s)
    if xyz is None or s.pose is None:
        raise RuntimeError(f"no depth on the {label}: cannot tell how tall it is")
    top = s.pose.top_z
    _say(arm, f"        {label}: ({xyz[0]*100:+.1f},{xyz[1]*100:+.1f})cm, top {top*100:.1f}cm")
    _phase(arm, "CARRY", f"over the {label}")
    roll = float(arm.joints()[arm.roll])
    p, pitch = _hover(arm, xyz, top + held.hang_m, cfg, roll)
    # line up while it can still see it; directly over it the held object hides it
    p = _centre(arm, fpv, p, pitch, roll, cfg)
    z = top + held.hang_m + cfg.release_above_m
    _phase(arm, "LOWER", f"to {z*100:.1f}cm")
    straight_down(arm, z, pitch, roll)
    arm.release()
    _phase(arm, "RELEASE", "on top")
    tip = arm.tip(arm.joints())
    q = solve(arm, (tip[0], tip[1], tip[2] + cfg.lift_m), pitch, roll, tol=0.01)
    if q is not None:
        arm.move(q, speed=1.0, settle=0.15)
    fpv.release()
    arm.move(arm.home, speed=1.2, settle=0.2)
    return (float(tip[0]), float(tip[1]), float(z))


def pick_and_stack(arm, fpv: Fpv, what: str, onto: str, cfg: FpvConfig | None = None):
    held = grab(arm, fpv, what, cfg)
    return stack_on(arm, fpv, onto, held, cfg)
