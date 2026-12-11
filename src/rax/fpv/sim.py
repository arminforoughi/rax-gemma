"""A MuJoCo SO-101 with blocks on a table and a wrist camera that sees colour AND depth.

    arm = FpvSimArm([Block("red block", 0.25, 0.05, (0.05, 0.025, 0.025), yaw_deg=30),
                     Block("blue box", 0.24, -0.06, (0.06, 0.06, 0.04))])
    bgr, depth = arm.frame(), arm.depth()      # depth in metres, aligned to bgr

The depth behaves like the OAK-D's stereo: nothing closer than ``min_depth_m`` (blank,
0), and noise that grows with distance. The arm is the real URDF moved like
:class:`rax.pick.sim.SimArm` (instantly, by IK); the blocks are physics bodies that rest,
fall and stack. A grasp holds a block when the fingertips are inside its footprint,
below its top, and its width across the jaws fits between them. Needs ``mujoco``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from rax.pick.sim import SO101_HANDEYE, SimArm
from rax.robots.profiles import load_profile

GRIP_RAD = (-0.17, 1.6)        # the URDF's gripper joint: closed .. open
JAW_MAX_M = 0.075              # widest the jaws open, fingertip to fingertip


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _rotz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


#: colour words -> RGBA for the render (saturated, so ColourSegmenter's HSV finds them)
RGBA = {"red": (0.85, 0.12, 0.10, 1), "blue": (0.12, 0.30, 0.85, 1),
        "green": (0.15, 0.70, 0.25, 1), "yellow": (0.90, 0.80, 0.10, 1),
        "orange": (0.95, 0.50, 0.10, 1), "purple": (0.55, 0.20, 0.70, 1)}


@dataclass
class Block:
    label: str
    x: float
    y: float
    size: tuple[float, float, float]     # full length, width, height, metres
    yaw_deg: float = 0.0

    @property
    def rgba(self):
        return next((RGBA[w] for w in self.label.lower().split() if w in RGBA), (0.8, 0.8, 0.8, 1))


class FpvSimArm(SimArm):
    def __init__(self, blocks, min_depth_m: float = 0.15, depth_noise: float = 0.002,
                 handeye: str = SO101_HANDEYE, seed: int = 0):
        super().__init__((), handeye=handeye)
        self.p = load_profile("so101")
        self.table_z = 0.0
        self.blocks = list(blocks)
        self.min_depth_m, self.depth_noise = min_depth_m, depth_noise
        self.rng = np.random.default_rng(seed)
        self.held: int | None = None
        self._held_rel = None
        self.rgb = self._depth = None
        self._build()
        self.reset()

    # ---- the world ----------------------------------------------------------------------
    def _build(self):
        spec = mujoco.MjSpec.from_file(str(self.p.urdf_path))
        spec.option.timestep = 0.002
        spec.compiler.discardvisual = False
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
        spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
        spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
        wb = spec.worldbody
        for g in _all_geoms(wb):
            g.contype, g.conaffinity = 0, 0
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.8, 0.8, 0.01],
                    rgba=[0.55, 0.52, 0.48, 1], friction=[1.0, 0.01, 0.001])
        light = wb.add_light(name="sun", pos=[0.25, 0.1, 1.2], dir=[-0.1, -0.05, -1])
        light.diffuse = [0.6, 0.6, 0.6]
        for i, b in enumerate(self.blocks):
            body = wb.add_body(name=f"block{i}", pos=[b.x, b.y, b.size[2] / 2])
            body.add_freejoint(name=f"block{i}_free")
            body.add_geom(name=f"block{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[s / 2 for s in b.size], rgba=list(b.rgba), mass=0.03,
                          friction=[1.0, 0.01, 0.001])
        wb.add_camera(name="wrist")
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.jnt = [self.m.joint(f"block{i}_free").qposadr[0] for i in range(len(self.blocks))]
        self.dof = [self.m.joint(f"block{i}_free").dofadr[0] for i in range(len(self.blocks))]
        self.cam = self.m.camera("wrist").id
        self.grip_body = self.m.body("gripper_link").id
        fx, fy, cx, cy = (self.geom.fx, self.geom.fy, self.geom.cx, self.geom.cy)
        w, h = self.size
        self.m.cam_fovy[self.cam] = math.degrees(2 * math.atan(h / (2 * fy)))
        self._shift = np.float32([[1, 0, cx - w / 2], [0, 1, cy - h / 2]])
        self.r_rgb = mujoco.Renderer(self.m, h, w)
        self.r_depth = mujoco.Renderer(self.m, h, w)
        self.r_depth.enable_depth_rendering()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        for i, b in enumerate(self.blocks):
            j = self.jnt[i]
            self.d.qpos[j:j + 3] = [b.x, b.y, b.size[2] / 2]
            self.d.qpos[j + 3:j + 7] = _quat(_rotz(b.yaw_deg))
        self.held, self._held_rel = None, None
        self.q = self.home.copy()
        self.opening = 50.0
        self._step(0.3)

    # ---- physics ------------------------------------------------------------------------
    def _set_arm(self):
        self.d.qpos[:5] = np.radians(self.q[:5])
        self.d.qpos[5] = GRIP_RAD[0] + (GRIP_RAD[1] - GRIP_RAD[0]) * np.clip(self.opening / 100, 0, 1)
        self.d.qvel[:6] = 0

    def _carry(self):
        if self.held is None:
            return
        mujoco.mj_kinematics(self.m, self.d)
        R, p = self.d.xmat[self.grip_body].reshape(3, 3), self.d.xpos[self.grip_body]
        rp, rR = self._held_rel
        j, v = self.jnt[self.held], self.dof[self.held]
        self.d.qpos[j:j + 3] = p + R @ rp
        self.d.qpos[j + 3:j + 7] = _quat(R @ rR)
        self.d.qvel[v:v + 6] = 0

    def _step(self, seconds):
        for _ in range(max(1, int(seconds / self.m.opt.timestep))):
            self._set_arm()
            self._carry()
            mujoco.mj_step(self.m, self.d)

    def block_pose(self, i):
        """(centre xyz, yaw degrees) of block i, from the physics."""
        j = self.jnt[i]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.qpos[j + 3:j + 7])
        ax = R.reshape(3, 3)[:, 0]
        return self.d.qpos[j:j + 3].copy(), math.degrees(math.atan2(ax[1], ax[0])) % 180.0

    # ---- the arm --------------------------------------------------------------------------
    def move(self, q, speed=1.0, settle=0.2):
        self.q = np.clip(np.asarray(q, float), self.lo, self.hi)
        self._step(0.02)

    def frame(self):
        T = self._T(self.q)
        self.m.cam_pos[self.cam] = T[:3, 3]
        self.m.cam_quat[self.cam] = _quat(T[:3, :3] @ np.diag([1, -1, -1]))
        self._set_arm()
        self._carry()
        mujoco.mj_forward(self.m, self.d)
        w, h = self.size
        self.r_rgb.update_scene(self.d, camera=self.cam)
        rgb = cv2.warpAffine(self.r_rgb.render(), self._shift, (w, h),
                             borderMode=cv2.BORDER_REPLICATE)
        self.r_depth.update_scene(self.d, camera=self.cam)
        z = cv2.warpAffine(self.r_depth.render().astype(np.float32), self._shift, (w, h),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if self.depth_noise:
            z = z + self.rng.normal(0, 1, z.shape).astype(np.float32) * self.depth_noise * z * z / 0.09
        z[z < self.min_depth_m] = 0.0                    # stereo's blind range
        self.rgb, self._depth = rgb, z
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def depth(self):
        """Metres along the optical axis, aligned to the last frame; 0 = no reading."""
        return self._depth

    # ---- the gripper ----------------------------------------------------------------------
    def grip(self, pct):
        self.opening = float(pct)
        self._step(0.02)

    def release(self):
        self.opening = 100.0
        self.held, self._held_rel = None, None
        self._step(0.6)                                   # let it fall and settle

    def close(self, from_pct):
        T = np.asarray(self.kin.forward_kinematics(self.q))
        tip, jaw_x = T[:3, 3], T[:3, 0]
        open_m = JAW_MAX_M * np.clip(from_pct / 100.0, 0, 1)
        for i, b in enumerate(self.blocks):
            c, _ = self.block_pose(i)
            j = self.jnt[i]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, self.d.qpos[j + 3:j + 7])
            R = R.reshape(3, 3)
            local = R.T @ (tip - c)
            half = np.array(b.size) / 2
            inside = abs(local[0]) < half[0] + 0.004 and abs(local[1]) < half[1] + 0.004
            depth_ok = -half[2] + 0.002 < local[2] < half[2] - 0.002
            across = abs(jaw_x @ R[:, 0]) * b.size[0] + abs(jaw_x @ R[:, 1]) * b.size[1]
            if inside and depth_ok and across < open_m:
                self.held = i
                mujoco.mj_kinematics(self.m, self.d)
                Rg, pg = self.d.xmat[self.grip_body].reshape(3, 3), self.d.xpos[self.grip_body]
                self._held_rel = (Rg.T @ (c - pg), Rg.T @ R)
                self.opening = 100.0 * across / JAW_MAX_M
                return True
        self.opening = 1.0
        return False


def _all_geoms(body):
    out = list(body.geoms)
    for b in body.bodies:
        out += _all_geoms(b)
    return out
