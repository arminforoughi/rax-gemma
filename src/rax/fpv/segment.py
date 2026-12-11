"""Find an object once, as a mask: the first step of first-person-view manipulation.

    seg = YoloeSegmenter(["red cup", "blue box"])
    found = seg.segment(bgr)          # -> [Seg(mask, box, label, score), ...]
    cup = best(found, label="red cup")

The segmenter runs once per object (and again only if the lock is lost); from then on
:mod:`rax.fpv.lock` follows the mask with plain OpenCV. Any segmenter with a
``segment(bgr) -> list[Seg]`` method fits: :class:`YoloeSegmenter` (open vocabulary,
text prompts, ultralytics YOLOE) for the real camera, :class:`ColourSegmenter` (HSV,
no model) for the simulator and tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Seg:
    """One object in one image: its pixels, box, name and how sure the model was."""

    mask: np.ndarray                    # bool (H, W)
    box: tuple[float, float, float, float]   # x0, y0, x1, y1
    label: str = ""
    score: float = 1.0

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @property
    def centroid(self) -> tuple[float, float]:
        v, u = np.nonzero(self.mask)
        if len(u) == 0:
            x0, y0, x1, y1 = self.box
            return ((x0 + x1) / 2, (y0 + y1) / 2)
        return (float(u.mean()), float(v.mean()))


def box_of(mask: np.ndarray) -> tuple[float, float, float, float]:
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (float(u.min()), float(v.min()), float(u.max() + 1), float(v.max() + 1))


def best(segs: list[Seg], label: str | None = None, near_uv=None,
         avoid=None) -> Seg | None:
    """The one to act on: ``label`` only, then nearest ``near_uv`` (or the biggest).

    ``avoid(seg) -> bool`` drops candidates (e.g. the object already held)."""
    c = [s for s in segs if (label is None or s.label == label)
         and (avoid is None or not avoid(s))]
    if not c:
        return None
    if near_uv is not None:
        return min(c, key=lambda s: (s.centroid[0] - near_uv[0]) ** 2
                   + (s.centroid[1] - near_uv[1]) ** 2)
    return max(c, key=lambda s: s.score * s.area)


class YoloeSegmenter:
    """Open-vocabulary segmentation from text: ultralytics YOLOE (``yoloe-11s-seg.pt``).

    ``prompts`` are what to look for ("red cup", "wooden block"); each Seg's label is
    the prompt it matched. The model loads on first use (~1 min the first time, while
    the weights and the text encoder download; seconds after)."""

    def __init__(self, prompts, weights: str = "yoloe-11s-seg.pt", conf: float = 0.15,
                 device: str | None = None):
        self.weights, self.conf, self.device = weights, conf, device
        self.prompts: list[str] = []
        self._model = None
        self.set_prompts(prompts)

    def set_prompts(self, prompts) -> None:
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        if prompts != self.prompts:
            self.prompts = prompts
            if self._model is not None:
                self._model.set_classes(prompts, self._model.get_text_pe(prompts))

    def _load(self):
        if self._model is None:
            from ultralytics import YOLOE
            self._model = YOLOE(self.weights)
            self._model.set_classes(self.prompts, self._model.get_text_pe(self.prompts))
        return self._model

    def segment(self, bgr: np.ndarray) -> list[Seg]:
        m = self._load()
        r = m.predict(bgr, verbose=False, conf=self.conf, retina_masks=True,
                      **({"device": self.device} if self.device else {}))[0]
        if r.masks is None or r.boxes is None:
            return []
        h, w = bgr.shape[:2]
        out = []
        for mk, cls, sc, bx in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                    r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
            mask = mk > 0.5
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST) > 0
            if mask.sum() < 20:
                continue
            out.append(Seg(mask, tuple(float(v) for v in bx), self.prompts[int(cls)], float(sc)))
        return out


#: HSV ranges (hue in OpenCV's 0-179) for :class:`ColourSegmenter`.
HSV = {
    "red": [((0, 90, 60), (8, 255, 255)), ((170, 90, 60), (179, 255, 255))],
    "orange": [((9, 100, 80), (20, 255, 255))],
    "yellow": [((21, 90, 80), (34, 255, 255))],
    "green": [((35, 70, 50), (85, 255, 255))],
    "blue": [((95, 90, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (165, 255, 255))],
}


class ColourSegmenter:
    """Masks by colour, no model: "red block" -> the red blobs. For the simulator, tests
    and plain coloured objects. A prompt's colour is the first colour word in it."""

    def __init__(self, prompts, min_area: int = 60):
        self.prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.min_area = min_area

    def set_prompts(self, prompts) -> None:
        self.prompts = [prompts] if isinstance(prompts, str) else list(prompts)

    def segment(self, bgr: np.ndarray) -> list[Seg]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        out = []
        for prompt in self.prompts:
            colour = next((w for w in prompt.lower().split() if w in HSV), None)
            if colour is None:
                continue
            m = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in HSV[colour]:
                m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < self.min_area:
                    continue
                mask = lab == i
                out.append(Seg(mask, box_of(mask), prompt, 1.0))
        return out
