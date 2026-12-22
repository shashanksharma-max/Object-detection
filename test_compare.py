"""Run on the LAPTOP. Checks our TFLite pipeline (yolo_tflite.Detector) against Ultralytics'
own PyTorch inference on the same images. If boxes/classes match, the pre/post-processing
we ship to the board is correct, and any difference on the board is down to the runtime.

Usage:  .venv/bin/python test_compare.py [images...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from yolo_tflite import Detector

HERE = Path(__file__).resolve().parent
M = HERE / "models"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(ref, got, thr=0.5):
    """fraction of reference detections found (same class, IoU>=thr) in `got`"""
    if not ref:
        return 1.0 if not got else 0.0
    hit, used = 0, set()
    for r in ref:
        best, bi = 0, -1
        for i, g in enumerate(got):
            if i in used or g[0] != r[0]:
                continue
            v = iou(r[2], g[2])
            if v > best:
                best, bi = v, i
        if best >= thr:
            hit += 1
            used.add(bi)
    return hit / len(ref)


def main():
    imgs = [Path(p) for p in sys.argv[1:]] or sorted((HERE / "samples").glob("*.jpg")) + \
        sorted((HERE / "captures").glob("*.jpg"))
    ok = True
    for size in ("n", "m"):
        pt = M / f"yolo11{size}.pt"
        if not pt.exists():
            continue
        ref_model = YOLO(str(pt))
        variants = {k: Detector(str(M / f"yolo11{size}_{k}.tflite"), conf=0.25)
                    for k in ("float32", "int8") if (M / f"yolo11{size}_{k}.tflite").exists()}
        print(f"\n===== yolo11{size}   (reference: ultralytics PyTorch)")
        for img_path in imgs:
            img = cv2.imread(str(img_path))
            r = ref_model.predict(img, imgsz=640, conf=0.25, iou=0.45, verbose=False)[0]
            ref = [(int(c), ref_model.names[int(c)], b.tolist(), float(s))
                   for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
            line = f"{img_path.name:14s} pt:{len(ref):2d} det"
            for k, det in variants.items():
                dets, t = det(img)
                got = [(d.cls, d.label, d.box, d.score) for d in dets]
                m = match(ref, got)
                line += f" | {k}: {len(got):2d} det, match {m*100:5.1f}%, {t['infer']:6.1f}ms"
                # float32 must reproduce PyTorch almost exactly; int8 is allowed some drift
                if k == "float32" and m < 0.9:
                    ok = False
            print(line)
            if ref:
                print("               pt classes: " + ", ".join(f"{n} {s:.2f}" for _, n, _, s in ref[:8]))
    print("\nRESULT:", "PASS — TFLite pipeline matches PyTorch" if ok else "FAIL — float32 mismatch")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
