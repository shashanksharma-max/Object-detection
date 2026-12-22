"""Small ByteTrack-style multi-object tracker (numpy + scipy only).

- confident detections are matched to tracks first (IoU, Hungarian assignment),
  then low-score detections are used to keep existing tracks alive (ByteTrack's idea:
  a partly occluded worker often drops to a low score for a few frames),
- a track needs `min_hits` matches before it is reported (filters one-frame ghosts),
- a lost track is kept for `max_age` frames and can be re-matched (short occlusions),
- motion model: constant velocity on the box, smoothed.
"""
import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    a, b = np.asarray(a, np.float32)[:, None], np.asarray(b, np.float32)[None]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


class Track:
    def __init__(self, tid, box, score):
        self.id, self.box, self.score = tid, np.asarray(box, np.float32), score
        self.vel = np.zeros(4, np.float32)
        self.hits, self.lost, self.age = 1, 0, 1
        self.det = None  # Detection matched this frame (None if coasting)

    def predict(self):
        self.box = self.box + self.vel
        self.age += 1

    def update(self, det):
        box = np.asarray(det.box, np.float32)
        self.vel = 0.6 * self.vel + 0.4 * (box - (self.box - self.vel))
        self.box, self.score, self.det = box, det.score, det
        self.hits += 1
        self.lost = 0


class Tracker:
    def __init__(self, high=0.45, low=0.15, match_iou=0.3, low_match_iou=0.5, min_hits=2, max_age=30):
        self.high, self.low, self.match_iou, self.low_match_iou = high, low, match_iou, low_match_iou
        self.min_hits, self.max_age = min_hits, max_age
        self.tracks = []
        self._ids = itertools.count(1)

    def _match(self, tracks, dets, thr):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = iou_matrix([t.box for t in tracks], [d.box for d in dets])
        rows, cols = linear_sum_assignment(-iou)
        pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= thr]
        mt, md = {r for r, _ in pairs}, {c for _, c in pairs}
        return pairs, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(dets)) if j not in md]

    def update(self, dets):
        """dets: person Detections of one frame. Returns confirmed tracks seen this frame."""
        for t in self.tracks:
            t.predict()
            t.det = None
        high = [d for d in dets if d.score >= self.high]
        low = [d for d in dets if self.low <= d.score < self.high]

        pairs, un_t, un_d = self._match(self.tracks, high, self.match_iou)
        for r, c in pairs:
            self.tracks[r].update(high[c])
        rest = [self.tracks[i] for i in un_t]
        pairs2, un_t2, _ = self._match(rest, low, self.low_match_iou)
        for r, c in pairs2:
            rest[r].update(low[c])
        for i in un_t2:
            rest[i].lost += 1
        for j in un_d:
            self.tracks.append(Track(next(self._ids), high[j].box, high[j].score))
            self.tracks[-1].det = high[j]
        self.tracks = [t for t in self.tracks if t.lost <= self.max_age]
        return [t for t in self.tracks if t.det is not None and t.hits >= self.min_hits]
