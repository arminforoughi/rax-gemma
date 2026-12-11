"""Where the object is, how it is turned and how tall it is, from its mask and depth.

    pts = points3d(depth_m, mask, geom, T_base_cam)      # the mask's pixels, in 3D
    pose = fit_pose(pts, table_z=0.0)                     # centre, yaw, top, height, size

From above (or from the side, a little), the depth pixels of a mask are the object's
visible surface. Seen from above in the base frame, their footprint's minimum-area
rectangle gives the centre, the long axis (yaw) and the length and width; the highest
points give the top, which is what a second object gets stacked on. Without depth,
:func:`image_axis` still gives the in-image orientation from the mask's shape alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def image_axis(mask) -> tuple[float, float] | None:
    """The mask's long axis in the image, in degrees [0, 180), and how elongated it is
    (length / width, 1 = round or square). None for an empty mask."""
    v, u = np.nonzero(mask)
    if len(u) < 10:
        return None
    pts = np.column_stack([u, v]).astype(np.float64)
    pts -= pts.mean(axis=0)
    w, vecs = np.linalg.eigh(np.cov(pts.T))
    major = vecs[:, 1]
    elong = float(np.sqrt(max(w[1], 1e-9) / max(w[0], 1e-9)))
    return math.degrees(math.atan2(major[1], major[0])) % 180.0, elong


def points3d(depth_m, mask, geom, T_base_cam, stride: int = 2, erode_px: int = 2,
             min_m: float = 0.03, max_m: float = 3.0) -> np.ndarray:
    """The mask's pixels with a depth reading, as base-frame points (N, 3)."""
    if depth_m is None or not np.any(mask):
        return np.empty((0, 3))
    m = mask.astype(np.uint8)
    if erode_px > 0:
        e = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8))
        m = e if e.any() else m
    v, u = np.nonzero(m[::stride, ::stride])
    v, u = v * stride, u * stride
    z = np.asarray(depth_m, np.float64)[v, u]
    ok = (z > min_m) & (z < max_m) & np.isfinite(z)
    u, v, z = u[ok], v[ok], z[ok]
    if len(z) == 0:
        return np.empty((0, 3))
    x = (u - geom.cx) / geom.fx * z
    y = (v - geom.cy) / geom.fy * z
    pc = np.column_stack([x, y, z, np.ones_like(z)])
    return (np.asarray(T_base_cam, np.float64) @ pc.T).T[:, :3]


@dataclass
class ObjectPose:
    center: np.ndarray      # base frame (x, y, z) of the footprint centre, z = mid-height
    top_z: float            # height of its top surface
    bottom_z: float
    yaw_deg: float          # long axis in the base frame, [0, 180)
    length: float           # along the long axis, metres
    width: float            # across it
    n: int                  # points it was fitted to

    @property
    def height(self) -> float:
        return self.top_z - self.bottom_z

    @property
    def elongation(self) -> float:
        return self.length / max(self.width, 1e-3)


def fit_pose(points: np.ndarray, table_z: float | None = None,
             trim: float = 5.0) -> ObjectPose | None:
    """Pose from the object's 3D points. ``table_z``: the surface it stands on (its
    bottom is hidden from above); otherwise the lowest points seen are taken."""
    if points is None or len(points) < 15:
        return None
    p = np.asarray(points, np.float64)
    # drop the extreme few per cent: stereo speckle and mask edges that caught the table
    lo, hi = np.percentile(p, [trim, 100 - trim], axis=0)
    keep = np.all((p >= lo - 1e-4) & (p <= hi + 1e-4), axis=1)
    p = p[keep] if keep.sum() >= 15 else p
    top = float(np.percentile(p[:, 2], 90))
    bottom = float(table_z) if table_z is not None else float(np.percentile(p[:, 2], 2))
    # the footprint from the top band only: seen at a slant, the near side face would
    # drag the centre towards the camera (the far side is hidden)
    band = p[p[:, 2] >= top - max(0.008, 0.25 * (top - bottom))]
    fp = band if len(band) >= 10 else p
    (cx, cy), (a, b), ang = cv2.minAreaRect((fp[:, :2] * 1000.0).astype(np.float32))
    a, b = a / 1000.0, b / 1000.0
    yaw = ang if a >= b else ang + 90.0
    length, width = max(a, b), min(a, b)
    return ObjectPose(np.array([cx / 1000.0, cy / 1000.0, (top + bottom) / 2]), top, bottom,
                      float(yaw % 180.0), float(length), float(width), int(len(p)))
