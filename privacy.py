"""Face blurring for the post-processed live stream.

Uses the detector's own `face` boxes (SH17 class 3), so it costs no extra inference.
Privacy favours recall, so it:
  - uses its own (low) score threshold, separate from the display threshold,
  - grows each box by `expand` so hairline/chin/ears are covered,
  - keeps blurring a face's last position for `hold_frames` frames when the
    detector misses it for a moment (stops faces "flashing" through),
  - can also blur `head` boxes (include_heads) for faces seen in profile.

Pixelation is the default: it is cheap and, unlike a light Gaussian, cannot be
undone by sharpening.
"""
import cv2
import numpy as np

FACE_LABELS = ("face",)
HEAD_LABELS = ("head",)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class FaceBlurrer:
    def __init__(self, method="pixelate", expand=0.2, min_score=0.2, hold_frames=8,
                 include_heads=False, blocks=8):
        if method not in ("pixelate", "gaussian"):
            raise ValueError("method must be 'pixelate' or 'gaussian'")
        self.method, self.expand, self.min_score = method, expand, min_score
        self.hold_frames, self.blocks = hold_frames, blocks
        self.labels = FACE_LABELS + (HEAD_LABELS if include_heads else ())
        self._held = []  # [(box, frames_left)] faces seen recently but missing now

    def reset(self):
        self._held = []

    def regions(self, dets):
        """Boxes to blur this frame (also advances the hold memory)."""
        current = [tuple(d.box) for d in dets if d.label in self.labels and d.score >= self.min_score]
        held = [(b, n - 1) for b, n in self._held
                if n - 1 >= 0 and not any(_iou(b, c) > 0.3 for c in current)]
        self._held = [(b, self.hold_frames) for b in current] + held
        return current + [b for b, _ in held]

    def apply(self, frame, dets):
        """Returns a copy of `frame` with every face region pixelated / blurred."""
        out = frame.copy()
        h, w = out.shape[:2]
        for x1, y1, x2, y2 in self.regions(dets):
            ex, ey = (x2 - x1) * self.expand, (y2 - y1) * self.expand
            x1, y1 = max(0, int(x1 - ex)), max(0, int(y1 - ey))
            x2, y2 = min(w, int(np.ceil(x2 + ex))), min(h, int(np.ceil(y2 + ey)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            roi = out[y1:y2, x1:x2]
            out[y1:y2, x1:x2] = self._pixelate(roi) if self.method == "pixelate" else self._gaussian(roi)
        return out

    def _pixelate(self, roi):
        rh, rw = roi.shape[:2]
        bw = max(1, min(self.blocks, rw))
        bh = max(1, min(rh, round(self.blocks * rh / rw)))
        small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def _gaussian(roi):
        # blur a 1/4-size copy and scale back up: same look as a huge kernel, ~16x cheaper
        rh, rw = roi.shape[:2]
        small = cv2.resize(roi, (max(1, rw // 4), max(1, rh // 4)), interpolation=cv2.INTER_AREA)
        k = max(3, (min(small.shape[:2]) // 2) | 1)
        small = cv2.GaussianBlur(small, (k, k), 0)
        return cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
