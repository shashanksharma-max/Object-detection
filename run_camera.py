"""Live YOLO on the IQ-8275 camera (IMX577, camera=0), inference on the Hexagon NPU.

Frames come from the Qualcomm camera service through a gst-launch-1.0 subprocess
(qtiqmmfsrc -> videoconvert -> raw BGR on stdout), so no python GStreamer bindings,
no OpenCV-GStreamer build and no sudo are needed.

Examples (on the board):
  python run_camera.py --npu --seconds 20 --save-video outputs/live.mp4
  python run_camera.py --npu --model models/yolo11m_int8.tflite --save-every 30
  python run_camera.py --npu --gbm            # if the plain caps fail to negotiate

Face blurring + control API (on by default, port 8080):
  python run_camera.py --npu --model models/sh17/yolo9e_float32.tflite --qnn-opt htp_precision=1 \
      --rotate 180 --classes person,helmet,head,face --api-token SECRET
  open  http://<board-ip>:8080/stream.mjpg?token=SECRET            (live post-processed view)
  curl -X PUT -H 'Authorization: Bearer SECRET' -d '{"enabled": false}' \
       http://<board-ip>:8080/api/v1/privacy/face-blur              (turn blurring off)

Web zone editor (draw no-go zones in the browser, detection + tracking live):
  python run_camera.py --web --source samples/crowd_site.mp4 --loop --realtime \
      --model models/sh17/yolo9s_float32.tflite --helmet-model models/ppe26s/yolo26s_ppe_1280_float32.tflite
  open  http://localhost:8080/

For testing on a laptop without the Qualcomm camera:
  python run_camera.py --source test --seconds 5
  python run_camera.py --source samples/clip.mp4
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from control_api import ControlServer, Settings, validate_zones
from privacy import FaceBlurrer
from safety import SafetyMonitor, Zone
from yolo_tflite import Detector, draw, find_qnn_delegate

HERE = Path(__file__).resolve().parent


def gst_command(source, w, h, fps, camera, gbm):
    tail = f"videoconvert ! video/x-raw,format=BGR,width={w},height={h} ! fdsink fd=1 sync=false"
    if source == "camera":
        mem = "(memory:GBM)" if gbm else ""
        head = (f"qtiqmmfsrc name=camsrc camera={camera} ! "
                f"video/x-raw{mem},format=NV12,width={w},height={h},framerate={fps}/1 ! ")
    elif source == "test":
        head = f"videotestsrc is-live=true pattern=ball ! video/x-raw,framerate={fps}/1 ! videoscale ! "
    else:  # video file
        head = f"filesrc location={shlex.quote(source)} ! decodebin ! videoscale ! videorate ! " \
               f"video/x-raw,framerate={fps}/1 ! "
    return ["gst-launch-1.0", "-q", "-e"] + shlex.split(head + tail)


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "models/yolo11n_int8.tflite"))
    ap.add_argument("--source", default="camera", help="'camera', 'test', or a video file path")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--gbm", action="store_true", help="use video/x-raw(memory:GBM) caps")
    ap.add_argument("--npu", action="store_true", help="run on the Hexagon NPU via QNN delegate")
    ap.add_argument("--delegate", default=None, help="path to libQnnTFLiteDelegate.so")
    ap.add_argument("--qnn-opt", action="append", default=[], metavar="KEY=VALUE",
                    help="extra QNN delegate option, e.g. htp_performance_mode=2")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Ctrl+C)")
    ap.add_argument("--save-video", default=None, help="write annotated MP4 here")
    ap.add_argument("--save-every", type=int, default=0, help="save an annotated JPEG every N frames")
    ap.add_argument("--log", default=str(HERE / "outputs/detections.jsonl"), help="per-frame JSON lines")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                    help="rotate frames before detection (the IQ-8275 camera is mounted upside down: 180)")
    ap.add_argument("--classes", default="", help="comma-separated labels to show/log (default: all)")
    # face blurring (applied to the post-processed output: stream, video, snapshots)
    ap.add_argument("--blur-faces", choices=("on", "off"), default=None,
                    help="initial state; later changed through the API and remembered in --settings")
    ap.add_argument("--blur-method", choices=("pixelate", "gaussian"), default="pixelate")
    ap.add_argument("--blur-min-score", type=float, default=0.2,
                    help="face score that triggers blurring (lower than --conf on purpose: privacy favours recall)")
    ap.add_argument("--blur-heads", action="store_true", help="also blur 'head' boxes (profile faces)")
    # control API
    ap.add_argument("--api-port", type=int, default=8080, help="0 disables the HTTP API and stream")
    ap.add_argument("--api-host", default="0.0.0.0")
    ap.add_argument("--api-token", default=os.environ.get("NEBULA_API_TOKEN"),
                    help="bearer token for the API (default: $NEBULA_API_TOKEN; none = open, LAN testing only)")
    ap.add_argument("--settings", default=str(HERE / "state/settings.json"))
    # safety rules
    ap.add_argument("--helmet-model", default=None,
                    help="second model for helmet / no-helmet (e.g. models/ppe26s/yolo26s_ppe_1280_float32.tflite)")
    ap.add_argument("--helmet-conf", type=float, default=0.25)
    ap.add_argument("--zone", default=None,
                    help="no-go zone: 'left-half', 'right-half' or x1,y1,x2,y2,... as 0..1 fractions")
    ap.add_argument("--crowd-threshold", type=int, default=5, help="crowd alert when MORE than this many are in the zone")
    ap.add_argument("--events-dir", default=str(HERE / "outputs/events"), help="events.jsonl + snapshots/")
    ap.add_argument("--web", action="store_true",
                    help="serve the zone editor page at / and track people; zones come from the page (saved in --settings)")
    ap.add_argument("--loop", action="store_true", help="video file: start again at the end")
    ap.add_argument("--realtime", action="store_true", help="video file: never play faster than --fps")
    args = ap.parse_args()
    if args.web and not args.api_port:
        raise SystemExit("--web needs the API (--api-port must not be 0)")

    delegate = args.delegate or (find_qnn_delegate() if args.npu else None)
    if args.npu and not delegate:
        print("[warn] libQnnTFLiteDelegate.so not found; running on CPU (use --delegate PATH)")
    qnn_opts = {"backend_type": "htp"}
    qnn_opts.update(dict(o.split("=", 1) for o in args.qnn_opt))
    det = Detector(args.model, delegate=delegate, delegate_options=qnn_opts,
                   conf=min(args.conf, args.blur_min_score), iou=args.iou)
    print(f"model {Path(args.model).name} | {det.describe()}")
    show = set(filter(None, args.classes.split(",")))
    unknown = show - set(det.labels)
    if unknown:
        raise SystemExit(f"--classes not in the model's labels: {sorted(unknown)}; labels are {det.labels}")
    if "face" not in det.labels:
        print("[warn] this model has no 'face' class, so face blurring has nothing to blur")

    det2 = None
    if args.helmet_model:
        det2 = Detector(args.helmet_model, delegate=delegate, delegate_options=qnn_opts,
                        conf=args.helmet_conf, iou=args.iou)
        print(f"helmet model {Path(args.helmet_model).name} | {det2.describe()} | labels {det2.labels}")
    settings = Settings(args.settings, defaults={"face_blur": True, "zones": []})
    if args.blur_faces is not None:
        settings.set("face_blur", args.blur_faces == "on")
    out_w, out_h = (args.height, args.width) if args.rotate in (90, 270) else (args.width, args.height)
    if args.zone:  # command-line zone replaces whatever the page saved before
        settings.set("zones", validate_zones([{
            "id": "zone-1", "name": "NO-GO ZONE", "points": Zone.fractions(args.zone),
            "crowd_limit": args.crowd_threshold, "no_helmet": True, "color": "#e62828"}]))
    monitor, applied_zones = None, None
    if args.zone or args.web:
        monitor = SafetyMonitor([], fps=args.fps, out_dir=args.events_dir)
        print(f"zones: {len(settings.get('zones') or [])} from {args.settings} | events -> {monitor.events_path}")
    blurrer = FaceBlurrer(method=args.blur_method, min_score=args.blur_min_score, include_heads=args.blur_heads)
    rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(args.rotate)
    status = {"model": Path(args.model).name, "backend": det.backend, "fps": 0.0, "infer_ms": 0.0, "frames": 0}
    server = None
    if args.api_port:
        def events_fn(after):
            if monitor is None:
                return []
            out = []
            for e in monitor.events_after(after):
                for k in ("snapshot", "snapshot_crop"):
                    if k in e:
                        e[k + "_url"] = "/snapshots/" + os.path.basename(e[k])
                out.append(e)
            return out
        server = ControlServer(settings, host=args.api_host, port=args.api_port, token=args.api_token,
                               status_fn=lambda: dict(status), events_fn=events_fn,
                               snapshot_dir=monitor.snap_dir if monitor else None,
                               web_dir=str(HERE / "web") if args.web else None).start()
        print(f"api: http://{args.api_host}:{server.port}/api/v1/status | stream: /stream.mjpg | "
              f"face blur {'ON' if settings.get('face_blur') else 'OFF'}"
              + ("" if args.api_token else " | [warn] no --api-token: anyone on the network can use the API"))
        if args.web:
            host = "localhost" if args.api_host in ("0.0.0.0", "") else args.api_host
            print(f"zone editor: http://{host}:{server.port}/" + (f"?token={args.api_token}" if args.api_token else ""))

    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    frame_bytes = args.width * args.height * 3
    proc = cap = None
    if args.source in ("camera", "test"):
        cmd = gst_command(args.source, args.width, args.height, args.fps, args.camera, args.gbm)
        print("gst:", " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    else:  # video file: OpenCV decodes it (works on laptops whose GStreamer lacks H.264)
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {args.source}")
        print(f"video: {args.source} ({cap.get(cv2.CAP_PROP_FRAME_COUNT):.0f} frames)")

    def next_frame():
        if cap is not None:
            ok, f = cap.read()
            if not ok and args.loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, f = cap.read()
            if not ok:
                return None
            return f if f.shape[:2] == (args.height, args.width) else cv2.resize(f, (args.width, args.height))
        raw = read_exact(proc.stdout, frame_bytes)
        return None if raw is None else np.frombuffer(raw, np.uint8).reshape(args.height, args.width, 3)
    writer = None
    if args.save_video:
        Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h))
    log = open(args.log, "w")

    stop = False

    def _sig(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    n, t_start, infer_ms, last_print = 0, time.time(), [], time.time()
    try:
        while not stop:
            if args.realtime and cap is not None:  # pace a file like a live camera
                time.sleep(max(0.0, t_start + n / args.fps - time.time()))
            frame = next_frame()
            if frame is None:
                break
            if rotate is not None:
                frame = cv2.rotate(frame, rotate)
            all_dets, t = det(frame)
            dets = [d for d in all_dets if d.score >= args.conf and (not show or d.label in show)]
            infer = t["infer"]
            helmet_dets = []
            if det2 is not None:
                helmet_dets, t2 = det2(frame)
                helmet_dets = [d for d in helmet_dets if d.label in ("helmet", "no-helmet", "person")]
                infer += t2["infer"]
            infer_ms.append(infer)
            n += 1
            # stream time: frame clock for files (processing may be slower than real time), wall clock live
            t_now = n / args.fps if cap is not None else time.time() - t_start

            log.write(json.dumps({"frame": n, "t": round(time.time() - t_start, 3),
                                  "dets": [{"label": d.label, "score": round(d.score, 3),
                                            "box": [round(v) for v in d.box]} for d in dets]}) + "\n")
            if settings.get("face_blur"):
                base = blurrer.apply(frame, all_dets)  # blur first, then draw on top
            else:
                blurrer.reset()
                base = frame
            if monitor is not None:
                zones = settings.get("zones")
                if zones is not applied_zones:  # changed from the page (Settings.set swaps the list)
                    for e in monitor.set_zones([Zone.from_dict(d, out_w, out_h) for d in zones or []]):
                        print(f"[event] {json.dumps(e)}", flush=True)
                    applied_zones = zones
                    print(f"[zones] now {len(monitor.zones)}: {', '.join(z.name for z in monitor.zones) or '-'}",
                          flush=True)
                for e in monitor.update(base, all_dets + helmet_dets, t_now):
                    print(f"[event] {json.dumps(e)}", flush=True)
            if server is not None or writer is not None or (args.save_every and n % args.save_every == 0):
                vis = monitor.render(base) if monitor is not None else draw(base, dets)
                if server is not None:
                    server.publish_frame(vis)
                if writer is not None:
                    writer.write(vis)
                if args.save_every and n % args.save_every == 0:
                    cv2.imwrite(str(out_dir / f"live_{n:06d}.jpg"), vis)

            now = time.time()
            if now - last_print >= 1.0:
                fps = n / (now - t_start)
                med = float(np.median(infer_ms[-60:]))
                status.update(fps=round(fps, 1), infer_ms=round(med, 1), frames=n, t=round(t_now, 1),
                              frame_size=[out_w, out_h])
                if monitor is not None:
                    status.update(run_id=monitor.run_id, people=len(monitor.visible), zone_counts=dict(monitor.counts),
                                  open_alerts=sum(c["event"] is not None for c in monitor.crowd.values())
                                  + sum(st.alerting() for st in monitor.states.values()))
                summary = ", ".join(f"{d.label} {d.score:.2f}" for d in dets[:6]) or "-"
                print(f"[{now - t_start:6.1f}s] frames {n:5d} | {fps:5.1f} fps | infer {med:6.1f} ms | {summary}",
                      flush=True)
                last_print = now
            if args.seconds and now - t_start >= args.seconds:
                break
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGINT)  # lets gst-launch -e send EOS and release the camera
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if server is not None:
            server.stop()
        if monitor is not None:
            for e in monitor.close_all():
                print(f"[event] {json.dumps(e)}", flush=True)
        log.close()

    if n == 0 and proc is not None:
        err = proc.stderr.read().decode(errors="replace")[-2000:]
        print("no frames received from GStreamer. stderr:\n" + err)
        if args.source == "camera" and not args.gbm:
            print("hint: try again with --gbm")
        sys.exit(1)
    el = time.time() - t_start
    print(f"done: {n} frames in {el:.1f}s = {n / el:.1f} fps | median infer "
          f"{np.median(infer_ms):.1f} ms | backend {det.backend}")
    if args.save_video:
        print(f"video: {args.save_video}")
    print(f"log:   {args.log}")


if __name__ == "__main__":
    main()
