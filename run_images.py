"""Run YOLO11n (TFLite) on image files and save annotated copies + a JSON of detections.
Works on the laptop (CPU) and on the board (add --npu to use the Hexagon NPU).

Examples:
  python run_images.py captures/                                  # laptop, CPU
  python run_images.py captures/ --npu                            # board, NPU via QNN delegate
  python run_images.py captures/cam0_04.jpg --bench 50 --npu      # timing
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import cv2

from yolo_tflite import Detector, draw, find_qnn_delegate

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="+", help="image files or folders")
    ap.add_argument("--model", default=str(HERE / "models/yolo11n_int8.tflite"))
    ap.add_argument("--labels", default=None)
    ap.add_argument("--npu", action="store_true", help="run on the Hexagon NPU (QNN delegate, HTP)")
    ap.add_argument("--delegate", default=None, help="explicit path to libQnnTFLiteDelegate.so")
    ap.add_argument("--qnn-opt", action="append", default=[], metavar="KEY=VALUE",
                    help="extra QNN delegate option, e.g. htp_precision=1 (FP16, for float models)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out", default=str(HERE / "outputs"))
    ap.add_argument("--bench", type=int, default=0, help="repeat inference N times per image for timing")
    args = ap.parse_args()

    delegate = args.delegate
    if args.npu and not delegate:
        delegate = find_qnn_delegate()
        if not delegate:
            print("[warn] --npu given but libQnnTFLiteDelegate.so not found; use --delegate PATH")

    qnn_opts = {"backend_type": "htp", **dict(o.split("=", 1) for o in args.qnn_opt)}
    det = Detector(args.model, args.labels, delegate=delegate, delegate_options=qnn_opts,
                   conf=args.conf, iou=args.iou)
    print(f"model: {Path(args.model).name}  |  {det.describe()}")

    files = []
    for s in args.source:
        p = Path(s)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"[skip] cannot read {f}")
            continue
        dets, t = det(img)  # first run includes warm-up / graph prep on the NPU
        if args.bench:
            times = []
            for _ in range(args.bench):
                _, tt = det(img)
                times.append(tt["infer"])
            t["infer_median"] = statistics.median(times)
        cv2.imwrite(str(out_dir / f"{f.stem}_det.jpg"), draw(img, dets))
        summary = ", ".join(f"{d.label} {d.score:.2f}" for d in dets) or "no objects"
        timing = " ".join(f"{k}={v:.1f}ms" for k, v in t.items())
        print(f"{f.name}: {len(dets)} det  [{summary}]  {timing}")
        report[f.name] = [{"label": d.label, "score": round(d.score, 4),
                           "box_xyxy": [round(v, 1) for v in d.box]} for d in dets]

    (out_dir / "detections.json").write_text(json.dumps(report, indent=2))
    print(f"annotated images + detections.json -> {out_dir}")


if __name__ == "__main__":
    main()
