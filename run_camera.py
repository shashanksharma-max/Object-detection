"""Live YOLO on the IQ-8275 camera (IMX577, camera=0), inference on the Hexagon NPU.

Only one program can open the camera. By default (--source shm) that is the sender program, and
this one reads the raw NV12 frames it shares at /tmp/edge-frames/csi_0 (GStreamer shmsink -> shmsrc).
--width/--height/--fps must match what the sender shares: shared memory carries no format.
If the sender is not up yet or restarts, this program waits and reconnects.
--source camera opens the camera directly instead (qtiqmmfsrc; nothing else may be using it).

Either way frames arrive through a gst-launch-1.0 subprocess (-> videoconvert -> raw BGR on
stdout), so no python GStreamer bindings, no OpenCV-GStreamer build and no sudo are needed.

Examples (on the board):
  python run_camera.py --npu --seconds 20 --save-video outputs/live.mp4
  python run_camera.py --npu --model models/yolo11m_int8.tflite --save-every 30
  python run_camera.py --npu --source camera          # open the camera directly
  python run_camera.py --npu --source camera --gbm    # if the plain caps fail to negotiate

Face blurring + control API (on by default, port 8080):
  python run_camera.py --npu --model models/sh17/yolo9e_float32.tflite --qnn-opt htp_precision=1 \
      --rotate 180 --classes person,helmet,head,face --api-token SECRET
  open  http://<board-ip>:8080/stream.mjpg?token=SECRET            (live post-processed view)
  curl -X PUT -H 'Authorization: Bearer SECRET' -d '{"enabled": false}' \
       http://<board-ip>:8080/api/v1/privacy/face-blur              (turn blurring off)

Zones come from the cloud through the API (PUT /api/v1/zones, see API.md) whenever the API is on;
--zone seeds one from the command line instead. Test on a looping video:
  python run_camera.py --source samples/crowd_site.mp4 --loop --realtime \
      --model models/sh17/yolo9s_float32.tflite --helmet-model models/ppe26s/yolo26s_ppe_float32.tflite

For testing on a laptop without the Qualcomm camera:
  python run_camera.py --source test --seconds 5
  python run_camera.py --source samples/clip.mp4
"""
import argparse
import json
import os
import select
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
from siren import Siren
from yolo_tflite import Detector, draw, find_qnn_delegate

HERE = Path(__file__).resolve().parent


def gst_command(source, w, h, fps, camera, gbm, shm_path=None):
    tail = f"videoconvert ! video/x-raw,format=BGR,width={w},height={h} ! fdsink fd=1 sync=false"
    if source == "camera":
        mem = "(memory:GBM)" if gbm else ""
        head = (f"qtiqmmfsrc name=camsrc camera={camera} ! "
                f"video/x-raw{mem},format=NV12,width={w},height={h},framerate={fps}/1 ! ")
    elif source == "shm":
        # The leaky queue keeps only the newest frame: a slow detector then skips frames instead of
        # lagging behind, and hands shared memory back at once so the sender never waits for us.
        head = (f"shmsrc socket-path={shlex.quote(shm_path)} is-live=true do-timestamp=true ! "
                f"video/x-raw,format=NV12,width={w},height={h},framerate={fps}/1 ! "
                f"queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! ")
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


class SharedCamera:
    """Frames another program shares through a GStreamer shmsink socket. Reconnects by itself."""

    STALL_S = 5.0  # no complete frame for this long = the sender is gone

    def __init__(self, path, w, h, fps, should_stop, on_state=lambda live: None):
        self.path, self.w, self.h, self.fps = path, w, h, fps
        self.should_stop, self.on_state = should_stop, on_state
        self.rows = h  # rows per shared frame, padding included (see _problem)
        self.proc = None
        self.live = None  # None until the first frame or the first wait
        self.waited = 0.0  # seconds spent without a camera (kept out of the fps figure)

    def read(self):
        """Next frame (BGR), waiting for the sender as long as it takes; None once should_stop()."""
        said, said_at, t0 = None, 0.0, time.time()
        while not self.should_stop():
            if self.proc is None:
                problem = self._problem()
                if problem:
                    self._set_live(False)
                    if problem != said or time.time() - said_at > 30:
                        print(f"[camera] waiting: {problem}", flush=True)
                        said, said_at = problem, time.time()
                    time.sleep(0.5)
                    continue
                self.proc = subprocess.Popen(
                    gst_command("shm", self.w, self.rows, self.fps, None, False, self.path),
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            raw = self._read_frame()
            if raw is not None:
                if said is not None:
                    self.waited += time.time() - t0
                self._set_live(True)
                return np.frombuffer(raw, np.uint8).reshape(self.rows, self.w, 3)[:self.h]
            self.close()
            if not self.should_stop():
                self._set_live(False)
                said, said_at = "the sender stopped sending frames", time.time()
                print(f"[camera] waiting: {said}", flush=True)
        return None

    def _set_live(self, live):
        if live != self.live:
            self.live = live
            if live:
                print(f"[camera] receiving frames from {self.path}", flush=True)
            self.on_state(live)

    def _problem(self):
        """Why we cannot read frames right now, or None. Fetches one raw frame to check its size,
        because a wrong --width/--height would otherwise just give a garbled picture."""
        if not os.path.exists(self.path):
            return f"{self.path} does not exist (is the sender running?)"
        if not os.access(self.path, os.R_OK | os.W_OK):
            return f"no permission to use {self.path} (the sender must share it with this user)"
        try:
            got = len(subprocess.run(
                ["gst-launch-1.0", "-q", "shmsrc", f"socket-path={self.path}", "num-buffers=1", "!", "fdsink", "fd=1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=self.STALL_S).stdout)
        except subprocess.TimeoutExpired:
            got = 0
        want = self.w * self.h * 3 // 2
        if got == 0:
            return f"no frames arriving on {self.path}"
        # Qualcomm buffers round the height up to a multiple of 16 or 32 (1080 -> 1088) and shmsink shares them
        # whole, so take the padded rows as part of the picture and cut them off after decoding.
        self.rows = next((r for r in (self.h, -(-self.h // 16) * 16, -(-self.h // 32) * 32)
                          if got == self.w * r * 3 // 2), None)
        if self.rows is None:
            return (f"frames on {self.path} are {got} bytes, but {self.w}x{self.h} NV12 is {want}: "
                    f"set --width/--height to the sender's size (or it is not tightly packed NV12)")
        return None

    def _read_frame(self):
        need, buf, deadline = self.w * self.rows * 3, bytearray(), time.time() + self.STALL_S
        while len(buf) < need:
            if self.should_stop() or time.time() > deadline:
                return None
            if select.select([self.proc.stdout], [], [], 0.25)[0]:
                chunk = self.proc.stdout.read(need - len(buf))
                if not chunk:
                    return None
                buf += chunk
        return bytes(buf)

    def close(self):
        if self.proc is not None:
            self.proc.kill()  # nothing to flush: the camera belongs to the sender
            self.proc.wait()
            self.proc.stdout.close()
            self.proc = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "models/yolo11n_int8.tflite"))
    ap.add_argument("--source", default="shm",
                    help="'shm' (default: frames shared by the sender program), 'camera' (open the camera "
                         "directly), 'test', or a video file path")
    ap.add_argument("--shm-path", default="/tmp/edge-frames/csi_0", help="--source shm: the sender's shmsink socket")
    ap.add_argument("--camera", type=int, default=0, help="--source camera: camera number")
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
    ap.add_argument("--alert-sound", default=str(HERE / "sounds/alert.mp3"),
                    help="MP3 played on this machine's speaker while an alert is open; the speaker is off until "
                         "switched on through the API (PUT /api/v1/speaker)")
    ap.add_argument("--speaker", default=None, metavar="NAME",
                    help="speaker for the alert sound, part of its name is enough (python speakers.py lists them); "
                         "default: USB, then built-in/wired, then HDMI with a screen; never Bluetooth")
    ap.add_argument("--loop", action="store_true", help="video file: start again at the end")
    ap.add_argument("--realtime", action="store_true", help="video file: never play faster than --fps")
    args = ap.parse_args()
    if args.source == "shm" and subprocess.run(["gst-inspect-1.0", "shmsrc"], stdout=subprocess.DEVNULL,
                                               stderr=subprocess.DEVNULL).returncode:
        raise SystemExit("GStreamer has no shmsrc plugin (package gstreamer1.0-plugins-bad), needed to read the "
                         "sender's frames; use --source camera to open the camera directly")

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
    settings = Settings(args.settings, defaults={"face_blur": True, "speaker": False, "zones": []})
    if args.blur_faces is not None:
        settings.set("face_blur", args.blur_faces == "on")
    out_w, out_h = (args.height, args.width) if args.rotate in (90, 270) else (args.width, args.height)
    if args.zone:  # command-line zone replaces whatever the cloud saved before
        settings.set("zones", validate_zones([{
            "id": "zone-1", "name": "NO-GO ZONE", "points": Zone.fractions(args.zone),
            "crowd_limit": args.crowd_threshold, "no_helmet": True, "color": "#e62828"}]))
    monitor, applied_zones = None, None
    if args.zone or args.api_port:  # with the API on, the cloud can add zones at any time
        monitor = SafetyMonitor([], fps=args.fps, out_dir=args.events_dir)
        print(f"zones: {len(settings.get('zones') or [])} from {args.settings} | events -> {monitor.events_path}")
    siren = Siren(args.alert_sound, enabled=lambda: settings.get("speaker"),
                  wanted=args.speaker) if monitor is not None else None
    if siren is not None:
        sp = siren.look()
        print(f"speaker: {'ON' if settings.get('speaker') else 'off'} | "
              + (f"{sp.label}{' (MUTED or volume 0)' if sp.muted else ''}" if sp else "[warn] no speaker found")
              + f" | {args.alert_sound}")
    blurrer = FaceBlurrer(method=args.blur_method, min_score=args.blur_min_score, include_heads=args.blur_heads)
    rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(args.rotate)
    status = {"model": Path(args.model).name, "backend": det.backend, "fps": 0.0, "infer_ms": 0.0, "frames": 0}
    if args.source == "shm":
        status["camera"] = "waiting"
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
                               status_fn=lambda: {**status, **({"speaker": siren.state()} if siren else {})},
                               events_fn=events_fn,
                               snapshot_dir=monitor.snap_dir if monitor else None).start()
        print(f"api: http://{args.api_host}:{server.port}/api/v1/status | stream: /stream.mjpg | "
              f"face blur {'ON' if settings.get('face_blur') else 'OFF'}"
              + ("" if args.api_token else " | [warn] no --api-token: anyone on the network can use the API"))

    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    frame_bytes = args.width * args.height * 3
    proc = cap = shared = None
    stop = False
    if args.source == "shm":
        def on_state(live):
            status.update(camera="live" if live else "waiting", **({} if live else {"fps": 0.0}))
        shared = SharedCamera(args.shm_path, args.width, args.height, args.fps, on_state=on_state,
                              should_stop=lambda: stop or bool(args.seconds and time.time() - t_start >= args.seconds))
        print(f"camera: shared frames from {args.shm_path}, {args.width}x{args.height} NV12 @ {args.fps} fps")
    elif args.source in ("camera", "test"):
        cmd = gst_command(args.source, args.width, args.height, args.fps, args.camera, args.gbm)
        print("gst:", " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    else:  # video file: OpenCV decodes it (works on laptops whose GStreamer lacks H.264)
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {args.source}")
        print(f"video: {args.source} ({cap.get(cv2.CAP_PROP_FRAME_COUNT):.0f} frames)")

    def next_frame():
        if shared is not None:
            return shared.read()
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
                if zones is not applied_zones:  # changed through the API (Settings.set swaps the list)
                    for e in monitor.set_zones([Zone.from_dict(d, out_w, out_h) for d in zones or []]):
                        print(f"[event] {json.dumps(e)}", flush=True)
                    applied_zones = zones
                    print(f"[zones] now {len(monitor.zones)}: {', '.join(z.name for z in monitor.zones) or '-'}",
                          flush=True)
                for e in monitor.update(base, all_dets + helmet_dets, t_now):
                    print(f"[event] {json.dumps(e)}", flush=True)
                siren.update(monitor.open_alerts())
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
                fps = n / max(1e-6, now - t_start - (shared.waited if shared else 0.0))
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
        if shared is not None:
            shared.close()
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
        if siren is not None:
            siren.close()
        if monitor is not None:
            for e in monitor.close_all():
                print(f"[event] {json.dumps(e)}", flush=True)
        log.close()

    if n == 0 and shared is not None:
        print(f"no frames received from {args.shm_path}")
        sys.exit(1)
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
