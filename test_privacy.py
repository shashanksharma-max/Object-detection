"""Tests for face blurring and the on/off control API. Runs anywhere (laptop or board):

  .venv/bin/python test_privacy.py        # expect: RESULT: PASS
"""
import json
import os
import tempfile
import threading
import time
import urllib.request
import urllib.error

import numpy as np

from privacy import FaceBlurrer
from control_api import ControlServer, Settings
from yolo_tflite import Detection

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' - ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILS.append(name)


def noise_frame(h=480, w=640, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def face(x1, y1, x2, y2, score=0.9, label="face"):
    return Detection(3 if label == "face" else 12, label, score, (x1, y1, x2, y2))


def test_blurrer():
    print("FaceBlurrer")
    f = noise_frame()
    orig = f.copy()
    b = FaceBlurrer(expand=0.0, hold_frames=0)
    out = b.apply(f, [face(100, 100, 200, 220)])
    roi_o, roi_n = orig[100:220, 100:200].astype(int), out[100:220, 100:200].astype(int)
    check("face region is changed", np.abs(roi_o - roi_n).mean() > 20)
    # pixelation: local variance inside the face collapses (noise -> flat blocks)
    check("face region is de-detailed", np.abs(np.diff(roi_n, axis=1)).mean() < 0.3 * np.abs(np.diff(roi_o, axis=1)).mean())
    outside = np.ones(f.shape[:2], bool); outside[100:220, 100:200] = False
    check("pixels outside the face untouched", np.array_equal(out[outside], orig[outside]))
    check("input frame not modified in place", np.array_equal(f, orig))

    out = FaceBlurrer(expand=0.0, hold_frames=0).apply(f, [face(0, 0, 50, 50, label="helmet")])
    check("non-face classes are not blurred", np.array_equal(out, orig))

    out = FaceBlurrer(expand=0.0, hold_frames=0, min_score=0.5).apply(f, [face(10, 10, 60, 60, score=0.3)])
    check("faces below min_score are not blurred", np.array_equal(out, orig))

    out = FaceBlurrer(expand=0.5, hold_frames=0).apply(f, [face(200, 200, 240, 240)])
    check("box is expanded around the face", not np.array_equal(out[185:195, 215:225], orig[185:195, 215:225]))

    out = FaceBlurrer(expand=0.3, hold_frames=0).apply(f, [face(-20, -20, 30, 30), face(620, 460, 700, 520)])
    check("boxes at / past the frame edge do not crash", out.shape == f.shape)

    out = FaceBlurrer(expand=0.0, hold_frames=0, method="gaussian").apply(f, [face(100, 100, 200, 220)])
    check("gaussian method also de-details", np.abs(out[100:220, 100:200].astype(int) - orig[100:220, 100:200]).mean() > 20)

    hb = FaceBlurrer(expand=0.0, hold_frames=3)
    hb.apply(f, [face(100, 100, 200, 220)])
    out1 = hb.apply(f, [])  # detector missed the face for one frame
    check("face stays blurred for a missed frame (hold)", not np.array_equal(out1[100:220, 100:200], orig[100:220, 100:200]))
    for _ in range(3):
        out_n = hb.apply(f, [])
    check("hold expires after hold_frames", np.array_equal(out_n, orig))

    ib = FaceBlurrer(expand=0.0, hold_frames=0, include_heads=True)
    out = ib.apply(f, [face(300, 50, 360, 120, label="head")])
    check("include_heads blurs head boxes too", not np.array_equal(out[50:120, 300:360], orig[50:120, 300:360]))

    big = noise_frame(1080, 1920)
    dets = [face(100 + i * 150, 300, 180 + i * 150, 400) for i in range(10)]
    t = time.perf_counter()
    for _ in range(20):
        FaceBlurrer().apply(big, dets)
    ms = (time.perf_counter() - t) / 20 * 1e3
    check(f"10 faces on 1080p in {ms:.1f} ms (< 15 ms)", ms < 15)


def _req(method, url, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    if token:
        r.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(r, timeout=3) as resp:
            return resp.status, json.loads(resp.read() or b"null"), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null"), dict(e.headers)


def test_api():
    print("Control API")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "settings.json")
        s = Settings(path, defaults={"face_blur": True})
        srv = ControlServer(s, host="127.0.0.1", port=0, token="secret")
        srv.start()
        base = f"http://127.0.0.1:{srv.port}"
        try:
            code, body, _ = _req("GET", f"{base}/api/v1/privacy/face-blur")
            check("request without token is rejected (401)", code == 401, str(code))
            code, body, hdr = _req("GET", f"{base}/api/v1/privacy/face-blur", token="secret")
            check("GET returns current state", code == 200 and body == {"enabled": True}, f"{code} {body}")
            check("CORS header present", "Access-Control-Allow-Origin" in hdr)
            code, body, _ = _req("PUT", f"{base}/api/v1/privacy/face-blur", {"enabled": False}, token="secret")
            check("PUT turns blur off", code == 200 and body == {"enabled": False} and s.get("face_blur") is False,
                  f"{code} {body}")
            code, body, _ = _req("POST", f"{base}/api/v1/privacy/face-blur", {"enabled": True}, token="secret")
            check("POST turns blur on", code == 200 and s.get("face_blur") is True, f"{code} {body}")
            code, body, _ = _req("PUT", f"{base}/api/v1/privacy/face-blur", {"enabled": "yes"}, token="secret")
            check("non-boolean value rejected (400)", code == 400 and s.get("face_blur") is True, f"{code} {body}")
            code, _, _ = _req("GET", f"{base}/api/v1/nope", token="secret")
            check("unknown path is 404", code == 404)
            code, body, _ = _req("GET", f"{base}/api/v1/status", token="secret")
            check("status endpoint reports settings", code == 200 and body["settings"]["face_blur"] is True, str(body))
            r = urllib.request.Request(f"{base}/api/v1/privacy/face-blur", method="OPTIONS")
            with urllib.request.urlopen(r, timeout=3) as resp:
                check("CORS preflight answered without token", resp.status == 204)
        finally:
            srv.stop()
        check("setting persisted to disk", json.load(open(path))["face_blur"] is True)
        check("setting reloads after restart", Settings(path, defaults={"face_blur": False}).get("face_blur") is True)

        # thread-safety smoke test: concurrent flips never corrupt the file
        s2 = Settings(path, defaults={"face_blur": True})
        ts = [threading.Thread(target=lambda v=i % 2 == 0: [s2.set("face_blur", v) for _ in range(50)]) for i in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
        check("concurrent writes leave valid JSON", isinstance(json.load(open(path))["face_blur"], bool))


if __name__ == "__main__":
    test_blurrer()
    test_api()
    print("RESULT:", "PASS" if not FAILS else f"FAIL ({len(FAILS)}): {FAILS}")
    raise SystemExit(1 if FAILS else 0)
