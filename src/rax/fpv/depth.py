"""How far away the locked object is, from stereo depth and, up close, from its size.

    rng = Range()
    est = rng.update(mask_depth(depth_m, mask), area)   # -> RangeReading(z_m, source)

Stereo gives the distance directly: the median depth over the mask (eroded, so the
edges where foreground and background mix do not count). Stereo cannot see closer
than its minimum range (the OAK-D: ~0.2 m, less with extended disparity), and the
camera rides behind the fingertips, so in the last few centimetres before a grasp the
depth goes blank. There the mask's size takes over: area grows as 1/z^2, so
z = z_ref * sqrt(area_ref / area), with (z_ref, area_ref) the last good stereo reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MaskDepth:
    z_m: float          # median depth along the optical axis over the mask
    spread_m: float     # interquartile range: large = mixed surfaces, small = one face
    valid: float        # share of the mask's pixels with a depth reading
    n: int


def mask_depth(depth_m, mask, erode_px: int = 3, min_valid: float = 0.15,
               min_m: float = 0.03, max_m: float = 3.0) -> MaskDepth | None:
    """The object's depth from a metric depth image aligned to the colour image.

    None when there is no depth image, or too little of the mask has a reading (the
    object is closer than the stereo's minimum range, or shiny, or out of view)."""
    if depth_m is None or mask is None or not np.any(mask):
        return None
    m = mask.astype(np.uint8)
    if erode_px > 0:
        e = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8))
        m = e if e.any() else m
    z = np.asarray(depth_m, np.float32)[m > 0]
    ok = (z > min_m) & (z < max_m) & np.isfinite(z)
    if ok.mean() < min_valid or ok.sum() < 10:
        return None
    zz = z[ok]
    q1, med, q3 = np.percentile(zz, [25, 50, 75])
    return MaskDepth(float(med), float(q3 - q1), float(ok.mean()), int(ok.sum()))


@dataclass
class RangeReading:
    z_m: float
    source: str         # "stereo" | "size"


class Range:
    """Distance to one object, fused over time: stereo when it reads, size when not."""

    def __init__(self, smooth: float = 0.5):
        self.smooth = smooth
        self.z_ref: float | None = None
        self.area_ref: int | None = None
        self.last: RangeReading | None = None

    def update(self, d: MaskDepth | None, area: int) -> RangeReading | None:
        if d is not None:
            z = d.z_m if self.last is None else (
                self.smooth * self.last.z_m + (1 - self.smooth) * d.z_m
                if self.last.source == "stereo" else d.z_m)
            self.z_ref, self.area_ref = d.z_m, max(int(area), 1)
            self.last = RangeReading(float(z), "stereo")
        elif self.z_ref is not None and area > 0:
            self.last = RangeReading(float(self.z_ref * np.sqrt(self.area_ref / area)), "size")
        return self.last
