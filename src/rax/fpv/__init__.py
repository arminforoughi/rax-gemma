"""First-person-view manipulation: segment once, lock on, measure with stereo, grab, stack.

    from rax.fpv import Fpv, YoloeSegmenter, pick_and_stack
    fpv = Fpv(arm, YoloeSegmenter(["red block", "blue box"]))
    pick_and_stack(arm, fpv, "red block", "blue box")

Only the wrist camera: :mod:`segment` finds the object as a mask (YOLOE, text
prompts), :mod:`lock` follows the mask with OpenCV optical flow, :mod:`depth` reads
its distance from the stereo depth (and from its size when too close for stereo),
:mod:`pose` fits its centre, yaw, top and height in the arm's base frame,
:mod:`engine` keeps all of that up to date frame by frame, and :mod:`grab` drives the
arm. :mod:`sim` is a MuJoCo scene with a rendered depth camera to try it all in.
"""

from .depth import MaskDepth, Range, RangeReading, mask_depth
from .engine import Fpv, Seen
from .grab import FpvConfig, Held, grab, pick_and_stack, roll_for_yaw, stack_on
from .lock import LockState, MaskLock
from .pose import ObjectPose, fit_pose, image_axis, points3d
from .segment import ColourSegmenter, Seg, YoloeSegmenter, best

__all__ = ["Fpv", "Seen", "Seg", "YoloeSegmenter", "ColourSegmenter", "best", "MaskLock",
           "LockState", "mask_depth", "MaskDepth", "Range", "RangeReading", "image_axis",
           "points3d", "fit_pose", "ObjectPose", "grab", "stack_on", "pick_and_stack",
           "FpvConfig", "Held", "roll_for_yaw"]
