"""Hold on to one object's mask from frame to frame with plain OpenCV: no model.

    lock = MaskLock(bgr, seg.mask)          # once, from the segmenter
    st = lock.update(next_bgr)              # every frame after: mask, box, scale, ...

Each frame, Lucas-Kanade optical flow follows corner points on the object; a RANSAC
similarity (shift, rotation, uniform scale) from those points moves the mask. The
scale is what makes this a range sensor too: an object twice as big in the picture
is half as far away. When too few points survive (a plain object, a blur), a
multi-scale template match around the last position takes over for that frame; if
that fails as well the lock reports ``ok=False`` and the caller segments again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .segment import box_of

_LK = dict(winSize=(21, 21), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


@dataclass
class LockState:
    ok: bool
    mask: np.ndarray
    box: tuple[float, float, float, float]
    centroid: tuple[float, float]
    scale: float = 1.0          # size now / size when locked (>1: closer)
    angle_deg: float = 0.0      # in-image rotation since locked
    points: int = 0
    how: str = "flow"           # flow | template | lost
    area: int = field(default=0)


class MaskLock:
    def __init__(self, bgr: np.ndarray, mask: np.ndarray, max_points: int = 120,
                 min_points: int = 8, fb_max_px: float = 1.5):
        self.max_points, self.min_points, self.fb_max_px = max_points, min_points, fb_max_px
        self.reset(bgr, mask)

    # ---- (re)starting ---------------------------------------------------------------
    def reset(self, bgr: np.ndarray, mask: np.ndarray) -> None:
        """Lock on ``mask`` in ``bgr`` (also used when a fresh segmentation arrives)."""
        self.gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.ref_mask = np.asarray(mask, bool)
        self.ref_area = max(int(self.ref_mask.sum()), 1)
        self.M = np.float32([[1, 0, 0], [0, 1, 0]])      # ref -> now
        self.mask = self.ref_mask.copy()
        x0, y0, x1, y1 = (int(v) for v in box_of(self.ref_mask))
        self.template = self.gray[y0:y1, x0:x1].copy()
        self.tmask = self.ref_mask[y0:y1, x0:x1].astype(np.uint8) * 255
        self.ref_box = (x0, y0, x1, y1)
        self.pts = self._seed(self.gray, self.mask)

    def _seed(self, gray, mask):
        m = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        pts = cv2.goodFeaturesToTrack(gray, self.max_points, 0.005, 4, mask=m, blockSize=5)
        pts = np.empty((0, 1, 2), np.float32) if pts is None else pts.astype(np.float32)
        if len(pts) < self.min_points:            # plain object: points on its outline
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
            if cs:
                c = max(cs, key=len).reshape(-1, 2).astype(np.float32)
                step = max(1, len(c) // 40)
                pts = np.vstack([pts, c[::step].reshape(-1, 1, 2)])
        return pts

    # ---- every frame ----------------------------------------------------------------
    def update(self, bgr: np.ndarray) -> LockState:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        step = self._flow(self.gray, gray) if len(self.pts) >= self.min_points else None
        how = "flow"
        if step is None:
            step, how = self._template(gray), "template"
        if step is None:
            self.gray = gray
            return self._state(False, "lost")
        self.M = _compose(step, self.M)
        h, w = gray.shape
        self.mask = cv2.warpAffine(self.ref_mask.astype(np.uint8), self.M, (w, h),
                                   flags=cv2.INTER_NEAREST) > 0
        if how == "template" or len(self.pts) < max(self.min_points, self.max_points // 3):
            self.pts = self._seed(gray, self.mask)
        self.gray = gray
        return self._state(bool(self.mask.any()), how)

    def _flow(self, g0, g1):
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, self.pts, None, **_LK)
        if p1 is None:
            return None
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **_LK)   # forward-backward
        fb = np.linalg.norm((self.pts - p0r).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_max_px)
        if good.sum() < self.min_points:
            return None
        a, b = self.pts[good].reshape(-1, 2), p1[good].reshape(-1, 2)
        S, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                             ransacReprojThreshold=2.0, maxIters=500)
        if S is None or inl is None or inl.sum() < self.min_points:
            return None
        keep = inl.ravel().astype(bool)
        self.pts = b[keep].reshape(-1, 1, 2).astype(np.float32)
        return S.astype(np.float32)

    def _template(self, gray):
        """The locked patch, searched near the last position at a few scales."""
        if self.template.size == 0:
            return None
        s_now = _scale(self.M)
        cx, cy = self._centroid()
        h, w = gray.shape
        best = None
        for f in (0.9, 1.0, 1.1):
            s = s_now * f
            tw, th = int(self.template.shape[1] * s), int(self.template.shape[0] * s)
            if tw < 8 or th < 8 or tw >= w or th >= h:
                continue
            t = cv2.resize(self.template, (tw, th))
            tm = cv2.resize(self.tmask, (tw, th), interpolation=cv2.INTER_NEAREST)
            r = int(max(tw, th) * 0.8) + 20
            x0, y0 = max(0, int(cx - tw / 2 - r)), max(0, int(cy - th / 2 - r))
            x1, y1 = min(w, int(cx + tw / 2 + r)), min(h, int(cy + th / 2 + r))
            roi = gray[y0:y1, x0:x1]
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            res = cv2.matchTemplate(roi, t, cv2.TM_CCORR_NORMED, mask=tm)
            _, sc, _, loc = cv2.minMaxLoc(res)
            if best is None or sc > best[0]:
                best = (sc, x0 + loc[0], y0 + loc[1], s)
        if best is None or best[0] < 0.85:
            return None
        sc, x, y, s = best
        # the similarity that puts the template's box at (x, y) at scale s, unrotated
        a0, b0 = self.ref_box[0], self.ref_box[1]
        full = np.float32([[s, 0, x - s * a0], [0, s, y - s * b0]])
        return _compose(full, _invert(self.M))           # step = full o M^-1

    # ---- what the caller sees -------------------------------------------------------
    def _centroid(self):
        v, u = np.nonzero(self.mask)
        if len(u) == 0:
            x0, y0, x1, y1 = self.ref_box
            c = self.M @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
            return float(c[0]), float(c[1])
        return float(u.mean()), float(v.mean())

    def _state(self, ok, how):
        return LockState(ok, self.mask, box_of(self.mask), self._centroid(), _scale(self.M),
                         float(np.degrees(np.arctan2(self.M[1, 0], self.M[0, 0]))),
                         int(len(self.pts)), how if ok else "lost", int(self.mask.sum()))


def _compose(A, B):
    """A o B for 2x3 affine matrices (B first)."""
    A3 = np.vstack([A, [0, 0, 1]])
    B3 = np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2].astype(np.float32)


def _invert(A):
    return cv2.invertAffineTransform(A).astype(np.float32)


def _scale(M):
    return float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
