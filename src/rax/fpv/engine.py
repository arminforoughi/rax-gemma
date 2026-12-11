"""The first-person-view engine: segment once, lock on, and keep a 3D fix on the object.

    fpv = Fpv(arm, YoloeSegmenter(["red cup", "blue box"]))
    cup = fpv.acquire("red cup")         # segments, locks, measures
    while ...:
        cup = fpv.update()               # flow-tracked mask, distance, pose, every frame
        cup.xyz, cup.pose.yaw_deg, cup.pose.top_z, cup.z_cam, cup.range_source

Everything comes from the wrist camera alone. The arm supplies ``frame()`` (BGR),
``depth()`` (metres, aligned to the frame, or None without stereo), its joints and its
camera geometry (``arm.geom``, the hand-eye transform). The segmenter runs once per
object, and again only if the lock is lost.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .depth import Range, mask_depth
from .lock import LockState, MaskLock
from .pose import ObjectPose, fit_pose, image_axis, points3d
from .segment import Seg, best


@dataclass
class Seen:
    """One object as seen in one frame."""

    label: str
    lock: LockState
    q: np.ndarray                   # the joints the frame was taken at
    z_cam: float | None             # distance along the optical axis, metres
    range_source: str | None        # "stereo" | "size" | None
    surface: np.ndarray | None      # base-frame point on the object under its centroid
    pose: ObjectPose | None         # last full fit (from stereo), kept when stereo drops out
    axis_deg: float | None          # long axis in the image
    elongation: float | None

    @property
    def uv(self):
        return self.lock.centroid

    @property
    def mask(self):
        return self.lock.mask

    @property
    def xyz(self) -> np.ndarray | None:
        """Best estimate of the object's centre: the fitted pose, else the surface point."""
        if self.pose is not None:
            return self.pose.center
        return self.surface


class Fpv:
    def __init__(self, arm, segmenter, table_z: float | None = None, log=None):
        self.arm, self.seg = arm, segmenter
        self.table_z = float(getattr(arm, "table_z", 0.0) if table_z is None else table_z)
        self.log = log or getattr(arm, "log", print)
        self.label: str | None = None
        self.lock: MaskLock | None = None
        self.range = Range()
        self.pose: ObjectPose | None = None
        self.cloud: np.ndarray | None = None      # base-frame points behind self.pose
        self.pose_whole = False                   # was the object all in view, all with depth
        self.occluder: str | None = None          # e.g. the object in the hand
        self.occluded = False                     # does it hide part of this one
        self.last: Seen | None = None

    # ---- the sensor -------------------------------------------------------------------
    def sense(self):
        """(bgr, depth_m or None, joints), taken together."""
        bgr = self.arm.frame()
        q = np.array(getattr(self.arm, "q", None) if getattr(self.arm, "q", None) is not None
                     else self.arm.joints(), float)
        depth = self.arm.depth() if hasattr(self.arm, "depth") else None
        return bgr, depth, q

    def segment(self, bgr=None) -> list[Seg]:
        if bgr is None:
            bgr = self.arm.frame()
        return self.seg.segment(bgr)

    # ---- locking on ---------------------------------------------------------------------
    def acquire(self, label: str, near_uv=None, avoid=None, tries: int = 3,
                occluder: str | None = None) -> Seen | None:
        """Find ``label`` (once, with the segmenter) and lock on it. None if not seen.

        ``occluder``: an object that may hide part of it (the one in the hand); where
        the two touch in the picture, the view is not trusted as a whole one."""
        for name in (label, occluder):
            if name and hasattr(self.seg, "set_prompts") and \
                    name not in getattr(self.seg, "prompts", [name]):
                self.seg.set_prompts(list(getattr(self.seg, "prompts", [])) + [name])
        self.occluder = occluder
        for _ in range(tries):
            bgr, depth, q = self.sense()
            segs = self.seg.segment(bgr)
            s = best(segs, label=label, near_uv=near_uv, avoid=avoid)
            if s is None:
                continue
            self.occluded = self._touches(s.mask, segs)
            self.label = label
            self.lock = MaskLock(bgr, s.mask)
            self.range = Range()
            self.pose, self.cloud, self.pose_whole = None, None, False
            return self._measure(self.lock._state(True, "segmented"), depth, q)
        self.log(f"fpv: no {label} in view")
        return None

    def update(self, refind: bool = True) -> Seen | None:
        """Follow the locked object into the next frame (segmenting again if lost)."""
        if self.lock is None:
            return None
        bgr, depth, q = self.sense()
        st = self.lock.update(bgr)
        if not st.ok and refind:
            near = self.last.uv if self.last is not None else None
            s = best(self.seg.segment(bgr), label=self.label, near_uv=near)
            if s is not None:
                self.log(f"fpv: lost {self.label}, found it again")
                self.lock.reset(bgr, s.mask)
                self.range.z_ref, self.range.area_ref = None, None
                st = self.lock._state(True, "segmented")
        if not st.ok:
            return None
        return self._measure(st, depth, q)

    def relock(self, refine: bool = True) -> Seen | None:
        """After a big move, put the lock back on the object without searching for it.

        Optical flow follows small motions between frames, not a jump from one pose to
        another. The object has not moved, though, and its 3D points are known: their
        projection into the new view IS its mask there. ``refine``: also run the
        segmenter once and take its mask of this object where it overlaps."""
        if self.lock is None:
            return None
        if self.cloud is None or len(self.cloud) < 10:
            return self.update()
        bgr, depth, q = self.sense()
        mask = self._projected_mask(q, bgr.shape[:2])
        if mask is None:
            self.log(f"fpv: the {self.label} is out of view from here")
            return None
        if refine:
            best_iou, best_mask = 0.25, None
            segs = self.seg.segment(bgr)
            for s in segs:
                if s.label != self.label:
                    continue
                iou = (s.mask & mask).sum() / max((s.mask | mask).sum(), 1)
                if iou > best_iou:
                    best_iou, best_mask = iou, s.mask
            if best_mask is not None:
                mask = best_mask
            self.occluded = self._touches(mask, segs)
        self.lock.reset(bgr, mask)
        self.range.z_ref, self.range.area_ref = None, None
        return self._measure(self.lock._state(True, "relocked"), depth, q)

    def _touches(self, mask, segs) -> bool:
        """Does the occluder's mask touch this one (so it may hide part of it)?"""
        if not self.occluder:
            return False
        k = np.ones((9, 9), np.uint8)
        grown = cv2.dilate(mask.astype(np.uint8), k) > 0
        return any(s.label == self.occluder and (s.mask & grown).any() for s in segs)

    def _projected_mask(self, q, shape) -> np.ndarray | None:
        T = np.asarray(self.arm.geom.T_base_cam(q), np.float64)
        g = self.arm.geom
        pc = (np.linalg.inv(T) @ np.column_stack([self.cloud, np.ones(len(self.cloud))]).T)[:3]
        pc = pc[:, pc[2] > 0.01]
        if pc.shape[1] < 10:
            return None
        uv = np.column_stack([g.fx * pc[0] / pc[2] + g.cx, g.fy * pc[1] / pc[2] + g.cy])
        h, w = shape
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if inside.mean() < 0.5:
            return None
        hull = cv2.convexHull(uv[inside].astype(np.int32))
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        return m > 0 if m.sum() >= 20 else None

    def release(self) -> None:
        self.lock, self.label, self.last, self.pose, self.cloud = None, None, None, None, None
        self.occluder, self.occluded = None, False

    # ---- measuring ----------------------------------------------------------------------
    def _measure(self, st: LockState, depth, q) -> Seen:
        geom = self.arm.geom
        T = geom.T_base_cam(q)
        md = mask_depth(depth, st.mask)
        rr = self.range.update(md, st.area)
        if md is not None:
            pts = points3d(depth, st.mask, geom, T)
            pose = fit_pose(pts, table_z=self.table_z)
            # keep the best-seen fit: a close, partial view (half the object out of frame
            # or in the stereo's blind range) must not replace a whole one from afar
            h, w = st.mask.shape
            x0, y0, x1, y1 = st.box
            whole = (x0 > 2 and y0 > 2 and x1 < w - 2 and y1 < h - 2 and md.valid >= 0.85
                     and not self.occluded)
            better = self.pose is None or (whole and (not self.pose_whole
                                                      or pose.n >= 0.6 * self.pose.n))
            if pose is not None and better:
                self.pose, self.cloud, self.pose_whole = pose, pts, whole
        surface = None
        if rr is not None:
            surface = geom.backproject(st.centroid, rr.z_m, T)
        ax = image_axis(st.mask)
        self.last = Seen(self.label or "", st, q, None if rr is None else rr.z_m,
                         None if rr is None else rr.source, surface, self.pose,
                         None if ax is None else ax[0], None if ax is None else ax[1])
        return self.last
