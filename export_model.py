"""Run on the LAPTOP. Exports pretrained YOLO11 weights to TFLite for the IQ-8275.

For each model in models/ (e.g. yolo11n.pt, yolo11m.pt) this writes:
  models/<name>_int8.tflite     int8 weights + activations (for the Hexagon NPU), float32 in/out
  models/<name>_float32.tflite  (only with --fp32) unquantized reference, CPU
  models/coco_labels.txt        80 COCO class names (so the board does not need ultralytics)

Usage:
  .venv/bin/python export_model.py                       # exports every models/yolo11*.pt
  .venv/bin/python export_model.py --weights yolo11n.pt --fp32
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def export_one(pt: Path, imgsz: int, calib: str, fp32: bool, no_int8: bool = False):
    model = YOLO(str(pt))
    jobs = [] if no_int8 else [("int8", dict(int8=True, data=calib))]
    if fp32:
        jobs.append(("float32", {}))
    suffix = "" if imgsz == 640 else f"_{imgsz}"
    for tag, kw in jobs:
        out = Path(model.export(format="tflite", imgsz=imgsz, nms=False, **kw))
        # older exporters write a <name>_saved_model/ dir; newer ones write the .tflite directly
        src = out if out.suffix == ".tflite" else next(out.parent.glob(f"*{tag}*.tflite"))
        dst = pt.parent / f"{pt.stem}{suffix}_{tag}.tflite"
        if src.resolve() != dst.resolve():
            shutil.move(str(src), dst)
        print(f"  -> {dst.relative_to(HERE)}  ({dst.stat().st_size / 1e6:.1f} MB)")
    return model.names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", help="weights in models/ (default: all yolo11*.pt)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib", default="coco128.yaml", help="dataset yaml for int8 calibration")
    ap.add_argument("--fp32", action="store_true", help="also export an unquantized reference")
    ap.add_argument("--no-int8", action="store_true",
                    help="skip the int8 export (float32 only, for FP16 on the NPU via htp_precision=1)")
    args = ap.parse_args()

    # a weights path with a folder (models/sh17/yolo9e.pt) is used as-is, a bare name is looked up in models/
    pts = ([Path(w) if Path(w).parent != Path(".") else MODELS / w for w in args.weights]
           if args.weights else sorted(MODELS.glob("yolo11*.pt")))
    if not pts:
        raise SystemExit("no weights found in models/")
    for pt in pts:
        print(f"== exporting {pt}")
        names = export_one(pt.resolve(), args.imgsz, args.calib, args.fp32 or args.no_int8, args.no_int8)
        # COCO models share models/coco_labels.txt; others (SH17, ...) get labels.txt in their own folder
        labels = MODELS / "coco_labels.txt" if len(names) == 80 else pt.resolve().parent / "labels.txt"
        labels.write_text("\n".join(names[i] for i in range(len(names))) + "\n")
        print(f"  -> {labels.relative_to(HERE)} ({len(names)} classes)")


if __name__ == "__main__":
    main()
