# YOLO11 on the Qualcomm IQ-8275 EVK

Pretrained YOLO11 (nano and medium, COCO 80 classes), exported to INT8 TFLite and run on the
board's Hexagon NPU through Qualcomm's QNN TFLite delegate. The camera is the IMX577 on CSI
(`camera=0`). Nothing on the board needs sudo.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `export_model.py` | laptop | `models/yolo11*.pt` -> `*_int8.tflite` (NPU) and `*_float32.tflite` (`--fp32`) + `coco_labels.txt` |
| `test_compare.py` | laptop | checks the TFLite pipeline against Ultralytics PyTorch on the same images |
| `yolo_tflite.py` | both | detector: letterbox, run TFLite (QNN delegate or CPU), decode, NMS, draw |
| `run_images.py` | both | detect on image files -> `outputs/*_det.jpg` + `outputs/detections.json` |
| `run_camera.py` | board | live camera -> YOLO -> console + optional MP4 / JPEG snapshots + `outputs/detections.jsonl` |
| `setup_board.sh` | board | user-space venv (numpy, opencv-headless, ai-edge-litert), finds the NPU delegate, smoke test |
| `privacy.py` | both | face blurring (pixelate/gaussian) on the post-processed output, with a hold so faces don't flash through on missed frames |
| `control_api.py` | both | stdlib HTTP API for the cloud: status, face blur, zones, events, snapshots, MJPEG live view; settings persisted in `state/settings.json` (full reference: `API.md`) |
| `tracker.py` | both | ByteTrack-style person tracker (numpy + scipy) |
| `safety.py` | both | no-go zone, per-person helmet voting, crowd + no-helmet alerts -> `events.jsonl` + snapshots |
| `siren.py` | both | plays `sounds/alert.mp3` on the machine's speaker while an alert is open (off until switched on through the API) |
| `speakers.py` | both | finds the machine's speakers and picks one; `python3 speakers.py` lists them without playing anything |
| `test_safety.py` | both | tests for tracker, zones (several, live edits) and alerts (`RESULT: PASS`) |
| `test_api.py` | both | tests for the zone / events / speaker / snapshot API |
| `test_siren.py`, `test_speakers.py` | both | tests for the alert sound and for choosing the speaker (silent) |
| `test_shm_camera.py` | both | tests for the shared-memory camera input (needs GStreamer's shm plugin) |
| `test_privacy.py` | both | tests for blurring and the API (`RESULT: PASS`) |
| `deploy.sh` | laptop | copy code, tests + the SH17 and helmet models to `ananant-board:~/yolo-model`; `--wheels` for offline board; `--pull` to fetch outputs |

## Not in this repo

Model weights, sample videos and outputs live outside git (see `.gitignore`).
Put the weights in `models/` before exporting:

| Folder | Weights | Source | Licence |
|---|---|---|---|
| `models/` | `yolo11n.pt`, `yolo11m.pt` | downloaded by Ultralytics on first use | AGPL-3.0 |
| `models/sh17/` | `yolo9s.pt`, `yolo9e.pt` | SH17 dataset release, https://github.com/ahmadmughees/SH17dataset | CC BY-NC-SA 4.0 (non-commercial) |
| `models/ppe26s/` | `yolo26s_ppe.pt` | https://huggingface.co/mpa-17/yolo26s-construction-ppe | AGPL-3.0 |

The `labels.txt` files next to them are in the repo. `.pt` files from SH17 need `pip install dill`.

## Laptop (already done once)

```bash
cd yolo-model
.venv/bin/python export_model.py --fp32     # re-export after changing weights / imgsz
.venv/bin/python test_compare.py            # expect: RESULT: PASS
.venv/bin/python run_images.py captures/ --model models/yolo11n_int8.tflite
```

## Board

```bash
# laptop
./deploy.sh                    # or ./deploy.sh --wheels if the board has no internet

# board  (ssh ananant-board)
cd ~/yolo-model
bash setup_board.sh            # venv + checks + speed of each model on the NPU
for t in test_*.py; do .venv/bin/python $t | tail -1; done      # each: RESULT: PASS

# On the board: the sender program shares the camera, this one reads its frames
export NEBULA_API_TOKEN=...    # never commit it
.venv/bin/python run_camera.py --npu --qnn-opt htp_precision=1 --qnn-opt htp_performance_mode=1 \
    --width 1920 --height 1080 --fps 30 \
    --model models/sh17/yolo9s_float32.tflite \
    --helmet-model models/ppe26s/yolo26s_ppe_float32.tflite
# Measured on the board, whole program with both models:
#   640 px 14.1 fps | 1280 px (*_1280_*, better on small helmets) 4.2 fps | 1280 px without htp_performance_mode 1.5 fps
# If the camera is mounted upside down add --rotate 180: upside-down people are hardly detected, so faces are
# not blurred either.

# laptop: fetch results
./deploy.sh --pull             # -> outputs/board/
```

**Camera input.** Only one program can open the camera. The default `--source shm` reads raw NV12 frames
that the sender program shares at `/tmp/edge-frames/csi_0` (`--shm-path`). `--width/--height/--fps` must match
the sender: the frame size is checked on every connect and a mismatch is printed (padding rows, 1080 -> 1088, are cut off). If the sender is not running or
restarts, the program waits and reconnects. `--source camera` opens the camera directly (nothing else may use it).

The output (stream, snapshots, saved video) has the same resolution as the input frames.

`run_camera.py` options: `--gbm` (with `--source camera`) if the camera caps fail to negotiate, `--width/--height/--fps`,
`--conf`, `--save-every N`, `--qnn-opt key=value` (extra QNN delegate options), `--source shm|camera|test|file.mp4`.

## Person / helmet / face model (SH17) + face blurring

Weights: `models/sh17/yolo9s.pt` and `yolo9e.pt` from the SH17 release (17 classes incl. person,
face, helmet, head; non-commercial licence). Exports for the board (float32 -> FP16 on the NPU):

```bash
.venv/bin/python export_model.py --weights models/sh17/yolo9s.pt --no-int8 --imgsz 1280
#  -> models/sh17/yolo9s_1280_float32.tflite + models/sh17/labels.txt
```

Laptop test on a video (OpenCV decodes files; `samples/site_test.mp4` is built from Pexels clips):

```bash
.venv/bin/python run_camera.py --source samples/site_test.mp4 --width 1280 --height 720 --fps 15 \
    --model models/sh17/yolo9s_1280_float32.tflite --classes person,helmet,head,face \
    --api-port 8090 --api-token test123 --save-video outputs/site_test_out.mp4
# live view:  http://localhost:8090/stream.mjpg?token=test123
# blur off:   curl -X PUT -H 'Authorization: Bearer test123' -d '{"enabled": false}' localhost:8090/api/v1/privacy/face-blur
# status:     curl -H 'Authorization: Bearer test123' localhost:8090/api/v1/status
```

No-go zone + alerts (second model for helmets, left half of the frame as the zone):

```bash
.venv/bin/python run_camera.py --source samples/crowd_site.mp4 --width 1920 --height 1080 --fps 15 \
    --model models/sh17/yolo9s_1280_float32.tflite \
    --helmet-model models/ppe26s/yolo26s_ppe_1280_float32.tflite \
    --zone left-half --crowd-threshold 5 --events-dir outputs/crowd_demo/events \
    --save-video outputs/crowd_demo/out.mp4
# crowd_in_zone: more than 5 people in the zone for 1 s;  no_helmet_in_zone: a person voted 'no helmet' in the zone
# --zone also takes a polygon as 0..1 fractions: --zone 0,0,0.5,0,0.5,1,0,1
```

On the board add `--npu --qnn-opt htp_precision=1 --qnn-opt htp_performance_mode=1` (FP16 on the HTP at full speed).

### Alert sound

`PUT /api/v1/speaker {"enabled": true}` switches the speaker on; it starts off. While an alert is open the
MP3 plays every 10 s (`--alert-sound other.mp3` for another sound). Needs `ffplay`, `mpg123` or `gst-play-1.0`.
The speaker is found automatically before every sound, so the same command works on every device: USB first, then
the built-in / wired output, then HDMI with a screen connected. Bluetooth is only used when named. If the choice is
wrong on a device: `--speaker "part of its name"` (if that speaker is missing, the best other one is used).
Without a sound server (PulseAudio / PipeWire) the sound cards are used directly; HDMI must then be named too.

```bash
python3 speakers.py        # lists the speakers and which one would be used; plays nothing
```

Do one listening test per device: software can't tell whether a speaker is switched on, turned up or wired up.
Tried on the laptop only so far; not on the board's speaker yet.

### Zones from the cloud

Whenever the API is on, the device tracks people and takes its zones from the API
(`PUT /api/v1/zones`); `--zone` seeds one zone from the command line instead. The web interface
lives on the cloud server and calls this device's API (see `API.md`); the device serves no web page.
Zones are saved in `state/settings.json` and applied to the running pipeline immediately (renaming a
zone or changing its limit keeps open alerts; reshaping or deleting a zone closes its alerts).

```bash
.venv/bin/python run_camera.py --source samples/crowd_site.mp4 --loop --realtime \
    --width 1920 --height 1080 --fps 15 \
    --model models/sh17/yolo9s_float32.tflite --helmet-model models/ppe26s/yolo26s_ppe_float32.tflite \
    --events-dir outputs/events
# laptop CPU: ~7 fps with both models at 640; the *_1280_* models are more accurate on helmets but ~1.5 fps
```

Full API reference for the cloud team: [`API.md`](API.md). Tests: `test_api.py`.

## Laptop baseline (x86 CPU, for comparison with the board)

| model | float32 | int8 | matches PyTorch |
|---|---|---|---|
| yolo11n | ~25-35 ms | ~14-23 ms | 100% |
| yolo11m | ~210-240 ms | ~75-85 ms | 100% (int8 drops 2 borderline 0.28-conf boxes) |

## Notes

- `qtiqmmfsrc` has no `num-buffers`; stop pipelines with Ctrl+C / `timeout -s INT` and `gst-launch-1.0 -e`.
- Quote remote globs in zsh: `scp 'ananant-board:~/captures/*.jpg' .`
- The current captures face the ceiling and are out of focus; the yellow lamps are detected as "orange".
