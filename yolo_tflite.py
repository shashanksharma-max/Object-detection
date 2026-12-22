"""YOLO11 TFLite detector. Only needs numpy, opencv and a TFLite interpreter, so it runs
on the laptop and on the IQ-8275 board.

On the board, pass the Qualcomm QNN delegate to run on the Hexagon NPU (HTP):
    Detector(model, delegate="/usr/lib/libQnnTFLiteDelegate.so")
"""
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

# Common places the QNN TFLite delegate is installed on Qualcomm Linux / Ubuntu images.
QNN_DELEGATE_CANDIDATES = [
    "/usr/lib/libQnnTFLiteDelegate.so",
    "/usr/lib/aarch64-linux-gnu/libQnnTFLiteDelegate.so",
    "/usr/lib/qnn/libQnnTFLiteDelegate.so",
    "/opt/qcom/aistack/qairt/lib/aarch64-ubuntu-gcc9.4/libQnnTFLiteDelegate.so",
]


def find_qnn_delegate():
    for p in QNN_DELEGATE_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def _load_interpreter_api():
    """Return (Interpreter, load_delegate) from whichever TFLite runtime is installed."""
    try:
        from ai_edge_litert.interpreter import Interpreter, load_delegate
        return Interpreter, load_delegate
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
        return Interpreter, load_delegate
    except ImportError:
        pass
    import tensorflow as tf  # heavy fallback (laptop)
    return tf.lite.Interpreter, tf.lite.experimental.load_delegate


@dataclass
class Detection:
    cls: int
    label: str
    score: float
    box: tuple  # x1, y1, x2, y2 in original image pixels


class Detector:
    def __init__(self, model_path, labels_path=None, delegate=None, delegate_options=None,
                 conf=0.25, iou=0.45, threads=4):
        Interpreter, load_delegate = _load_interpreter_api()
        self.backend = "cpu"
        delegates = []
        if delegate:
            opts = delegate_options or {"backend_type": "htp"}
            try:
                delegates = [load_delegate(delegate, opts)]
                self.backend = f"qnn:{opts.get('backend_type', '?')}"
            except Exception as e:  # keep going on CPU so the pipeline still works
                print(f"[warn] could not load delegate {delegate}: {e}\n[warn] falling back to CPU")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"model not found: {model_path}")
        try:
            self.interp = Interpreter(model_path=model_path, experimental_delegates=delegates,
                                      num_threads=threads)
            self.interp.allocate_tensors()
        except Exception as e:
            if not delegates:
                raise
            print(f"[warn] delegate rejected the model ({e}); falling back to CPU")
            self.backend = "cpu"
            self.interp = Interpreter(model_path=model_path, num_threads=threads)
            self.interp.allocate_tensors()

        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        shp = self.inp["shape"]
        # litert-torch exports are NCHW [1,3,H,W]; onnx2tf/AI Hub exports are NHWC [1,H,W,3]
        self.nchw = shp[1] == 3 and shp[3] != 3
        self.h, self.w = (shp[2], shp[3]) if self.nchw else (shp[1], shp[2])
        self.conf, self.iou = conf, iou

        if labels_path is None:  # labels.txt next to the model (e.g. models/sh17/), else COCO
            d = os.path.dirname(os.path.abspath(model_path))
            labels_path = next((os.path.join(d, n) for n in ("labels.txt", "coco_labels.txt")
                                if os.path.exists(os.path.join(d, n))), None)
        self.labels = [l.strip() for l in open(labels_path)] if labels_path else []

    # ---------- pre / post processing ----------
    def _letterbox(self, img):
        h0, w0 = img.shape[:2]
        r = min(self.w / w0, self.h / h0)
        nw, nh = round(w0 * r), round(h0 * r)
        px, py = (self.w - nw) / 2, (self.h - nh) / 2
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.h, self.w, 3), 114, dtype=np.uint8)
        top, left = int(round(py - 0.1)), int(round(px - 0.1))
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def _quant_input(self, x_float):
        dt = self.inp["dtype"]
        if dt == np.float32:
            return x_float.astype(np.float32)
        scale, zp = self.inp["quantization"]
        q = np.round(x_float / scale + zp)
        info = np.iinfo(dt)
        return np.clip(q, info.min, info.max).astype(dt)

    def _dequant_output(self, y):
        if y.dtype == np.float32:
            return y
        scale, zp = self.out["quantization"]
        return (y.astype(np.float32) - zp) * scale

    def _decode(self, pred, r, left, top, shape0):
        if pred.shape[1] == 6 and pred.shape[0] > 6:  # YOLO26 end-to-end: (N, [x1,y1,x2,y2,score,cls]), no NMS
            return self._decode_e2e(pred, r, left, top, shape0)
        # pred: (84, N) or (N, 84) -> (N, 84): [cx, cy, w, h, 80 class scores]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        boxes, scores_all = pred[:, :4], pred[:, 4:]
        cls = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls)), cls]
        keep = scores >= self.conf
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        if not len(scores):
            return []
        if boxes.max() <= 2.0:  # TFLite exports output normalized coordinates
            boxes = boxes * np.array([self.w, self.h, self.w, self.h], dtype=np.float32)
        xyxy = np.empty_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

        # class-aware NMS (offset boxes per class)
        offs = cls[:, None].astype(np.float32) * 4096.0
        idx = cv2.dnn.NMSBoxes(_xywh(xyxy + offs), scores.tolist(), self.conf, self.iou)
        idx = np.array(idx).reshape(-1)
        return self._to_dets(xyxy[idx], scores[idx], cls[idx], r, left, top, shape0)

    def _decode_e2e(self, pred, r, left, top, shape0):
        keep = pred[:, 4] >= self.conf
        pred = pred[keep]
        if not len(pred):
            return []
        xyxy = pred[:, :4].copy()
        if xyxy.max() <= 2.0:
            xyxy *= np.array([self.w, self.h, self.w, self.h], dtype=np.float32)
        return self._to_dets(xyxy, pred[:, 4], pred[:, 5].astype(int), r, left, top, shape0)

    def _to_dets(self, xyxy, scores, cls, r, left, top, shape0):
        h0, w0 = shape0
        dets = []
        for i in range(len(scores)):
            x1, y1, x2, y2 = xyxy[i]
            x1 = float(np.clip((x1 - left) / r, 0, w0)); x2 = float(np.clip((x2 - left) / r, 0, w0))
            y1 = float(np.clip((y1 - top) / r, 0, h0)); y2 = float(np.clip((y2 - top) / r, 0, h0))
            c = int(cls[i])
            label = self.labels[c] if c < len(self.labels) else str(c)
            dets.append(Detection(c, label, float(scores[i]), (x1, y1, x2, y2)))
        dets.sort(key=lambda d: -d.score)
        return dets

    # ---------- public API ----------
    def __call__(self, bgr):
        """bgr: HxWx3 uint8 image (OpenCV order). Returns (detections, timings_ms)."""
        t0 = time.perf_counter()
        lb, r, left, top = self._letterbox(bgr)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0  # 1,H,W,3
        if self.nchw:
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        self.interp.set_tensor(self.inp["index"], self._quant_input(x))
        t1 = time.perf_counter()
        self.interp.invoke()
        t2 = time.perf_counter()
        y = self._dequant_output(self.interp.get_tensor(self.out["index"]))[0]
        dets = self._decode(y, r, left, top, bgr.shape[:2])
        t3 = time.perf_counter()
        return dets, {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}

    def describe(self):
        return (f"input {self.inp['shape'].tolist()} {np.dtype(self.inp['dtype']).name}, "
                f"output {self.out['shape'].tolist()} {np.dtype(self.out['dtype']).name}, "
                f"backend {self.backend}")


def _xywh(xyxy):
    b = np.asarray(xyxy, dtype=np.float32)
    return np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1).tolist()


def draw(bgr, dets):
    out = bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        color = tuple(int(c) for c in np.random.default_rng(d.cls).integers(64, 255, 3))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        txt = f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, txt, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out
