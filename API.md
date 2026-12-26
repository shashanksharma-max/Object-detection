# Device API (for the cloud server and web interface)

Every camera device runs `run_camera.py`, which serves this HTTP API (Python stdlib, `control_api.py`).
The cloud server calls it; the device never calls the cloud.

```
base URL   http://<device-host>:8080          (--api-port, default 8080; --api-host, default 0.0.0.0)
format     JSON in and out (except the stream and snapshots)
auth       Authorization: Bearer <token>      or   ?token=<token>   (for <img>/<video> URLs)
```

Start a device (zones are driven by the cloud whenever the API is on):

```bash
.venv/bin/python run_camera.py --api-token "$NEBULA_API_TOKEN" ...   # plus model / camera options
```

`--api-token` defaults to the `NEBULA_API_TOKEN` environment variable. **Without a token the API is open
to anyone who can reach the port**, so always set one outside a test bench.

## Endpoint list

| Method | Path | What it does |
|---|---|---|
| GET | `/api/v1/status` | device and pipeline status, current settings, live counts |
| GET | `/api/v1/privacy/face-blur` | is face blurring on? |
| PUT / POST | `/api/v1/privacy/face-blur` | turn face blurring on or off |
| GET | `/api/v1/speaker` | is the alert sound on? |
| PUT / POST | `/api/v1/speaker` | turn the alert sound on or off |
| GET | `/api/v1/zones` | current zone list |
| PUT / POST | `/api/v1/zones` | replace the whole zone list |
| GET | `/api/v1/events?after=<seq>` | alert events newer than `seq` |
| GET | `/snapshots/<name>.jpg` | evidence image of an event |
| GET | `/stream.mjpg` | live post-processed video (MJPEG) |
| OPTIONS | any | CORS preflight (no token needed) |

Errors are always `{"error": "<message>"}` with status `400` (bad input), `401` (missing or wrong
token) or `404` (unknown path / file).

---

## GET /api/v1/status

```json
{
  "settings": {
    "face_blur": true,
    "speaker": true,
    "zones": [ { "id": "zone-left", "name": "Left no-go", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
                 "crowd_limit": 5, "no_helmet": true, "color": "#e62828" } ]
  },
  "model": "yolo9s_float32.tflite",
  "backend": "cpu",
  "fps": 6.6,
  "infer_ms": 135.8,
  "frames": 1839,
  "t": 122.6,
  "frame_size": [1920, 1080],
  "run_id": "20261223-000756",
  "people": 10,
  "zone_counts": { "zone-left": 4 },
  "open_alerts": 2,
  "speaker": { "enabled": true, "playing": true, "alerts": [ { "type": "no_helmet_in_zone", "zone": "Left no-go" } ],
               "plays": 3, "last_played": "2026-12-24T19:21:19+05:30", "error": null,
               "output": { "label": "USB Audio Device", "name": "alsa_output.usb-...", "kind": "usb", "muted": false } }
}
```

| Field | Meaning |
|---|---|
| `fps`, `infer_ms` | processing speed (frames per second, median inference time) |
| `frames` | frames processed since start |
| `t` | stream time in seconds since start (the `t` used in events) |
| `frame_size` | `[width, height]` of the processed frame, in pixels; event `box`/`foot` use these pixels |
| `run_id` | changes every time the pipeline restarts (see Events) |
| `camera` | `live`, or `waiting` when no frames arrive from the program that shares the camera (the stream then stops and `people` / `zone_counts` keep their last values) |
| `people` | tracked people visible now |
| `zone_counts` | people inside each zone now, by zone id |
| `open_alerts` | crowd + no-helmet alerts currently open |
| `speaker` | `playing`: sound is playing right now; `alerts`: what the current or last sound was for; `plays`: sounds since start; `error`: why the last sound failed, or `null`; `output`: the speaker found at start or for the last sound (`kind`: `usb`, `wired`, `hdmi`, `bluetooth`; `muted`: muted or volume 0, so nobody hears it), `null` = no speaker found |

`fps` … `open_alerts` are refreshed once a second and appear about 1 s after start.
`run_id`, `people`, `zone_counts`, `open_alerts` are present whenever the API is on (zone tracking runs even before the first zone is set).

## Face blur

```
GET  /api/v1/privacy/face-blur          -> {"enabled": true}
PUT  /api/v1/privacy/face-blur          body {"enabled": false}   -> {"enabled": false}
```

`enabled` must be a JSON boolean, otherwise `400`. Applies to the live stream and to new snapshots
from the next frame on, and is remembered across restarts.

## Speaker

```
GET  /api/v1/speaker                    -> {"enabled": false}
PUT  /api/v1/speaker                    body {"enabled": true}    -> {"enabled": true}
```

Plays an MP3 (`--alert-sound`, default `sounds/alert.mp3`) on the device's own speaker when an alert opens,
and again every 10 s while any alert is open. Several alerts at once make one sound. **Off until switched
on**; remembered across restarts. Switching it off stops a sound that is playing.

The device looks for its speaker before every sound: USB first, then the built-in / wired output, then HDMI
with a screen connected; never Bluetooth. `--speaker NAME` on the device picks one by name. `playing` means the
sound was sent to that output, not that somebody heard it (a speaker may be switched off).

## Zones

```
GET  /api/v1/zones                      -> {"zones": [ ... ]}
PUT  /api/v1/zones                      body {"zones": [ ... ]}  -> {"zones": [ ...as saved... ]}
```

PUT **replaces the whole list** (send every zone, not just the changed one). Send `{"zones": []}` to
remove all zones. Saved on the device and applied to the running pipeline within one frame.

Zone object:

| Field | Type | Rules |
|---|---|---|
| `id` | string | required, unique, 1–32 chars of `A-Z a-z 0-9 _ -`; keep it stable when editing a zone |
| `name` | string | max 40 chars; shown on the video and in events (default: the id) |
| `points` | `[[x, y], ...]` | 3–64 corners, polygon in order; **fractions of the frame, 0..1, origin top-left** (`[0.5, 1]` = bottom middle) |
| `crowd_limit` | int or `null` | crowd alert when **more than** this many people are inside; `null` = no crowd alert; 0–1000 |
| `no_helmet` | bool | alert when a person without a helmet is inside (default `true`) |
| `color` | string | `#rrggbb`, colour drawn on the video (default `#e62828`) |

Max 16 zones; request body max 64 KB. Points are rounded to 4 decimals.

What happens to open alerts on PUT, per zone id:
- same id and same `points`: alerts stay open (renaming, new limit, new colour do not re-raise anything);
- `points` changed: that zone's alerts end with reason `zone changed`, people are re-counted;
- id no longer in the list: its alerts end with reason `zone deleted`;
- `crowd_limit` set to `null` or `no_helmet` set to `false`: that alert type ends with reason `rule turned off`.

A person counts as inside when their feet (bottom-centre of their box) have been inside the polygon
for 3 frames, and as outside after 8 frames out.

## Events

```
GET /api/v1/events?after=0              -> {"events": [ ... ]}   (oldest first)
```

Each event has a `seq` number that increases by 1. Poll with the highest `seq` you have:
`after=<last seq>` returns only newer events (an empty list if none). The device keeps the **last 300
events in memory**; everything is also appended to `events.jsonl` on the device (`--events-dir`).

**After a device restart `seq` starts again at 1 and `run_id` (in `/status`) changes.** Keep the
`run_id` next to your cursor; when it changes, poll from `after=0`. `event_id` contains the `run_id`,
so it is unique across restarts and safe as a database key.

Every alert produces a `start` event and later an `end` event with the same `event_id`.

### crowd_in_zone (more than `crowd_limit` people in a zone for 1 s; ends after 2 s at or below it)

```json
{"seq": 4, "type": "crowd_in_zone", "state": "start",
 "event_id": "crowd_in_zone-20261223-000756-0002", "zone_id": "zone-left", "zone": "Left no-go",
 "t": 11.13, "time": "2026-12-23T00:08:07+05:30", "count": 6, "limit": 5, "peak": 6,
 "snapshot": "outputs/events/snapshots/crowd_in_zone-20261223-000756-0002.jpg",
 "snapshot_url": "/snapshots/crowd_in_zone-20261223-000756-0002.jpg"}

{"seq": 9, "type": "crowd_in_zone", "state": "end",
 "event_id": "crowd_in_zone-20261223-000756-0002", "zone_id": "zone-left", "zone": "Left no-go",
 "t": 20.87, "time": "2026-12-23T00:08:17+05:30", "reason": "crowd dispersed", "duration_s": 9.74, "peak": 9}
```

### no_helmet_in_zone (a person without a helmet is inside a zone whose `no_helmet` rule is on)

```json
{"seq": 1, "type": "no_helmet_in_zone", "state": "start",
 "event_id": "no_helmet_in_zone-20261223-000756-0001", "zone_id": "zone-left", "zone": "Left no-go",
 "t": 10.2, "time": "2026-12-23T00:08:06+05:30", "track_id": 7,
 "box": [477, 417, 721, 826], "foot": [599, 826],
 "snapshot": "outputs/events/snapshots/no_helmet_in_zone-20261223-000756-0001.jpg",
 "snapshot_url": "/snapshots/no_helmet_in_zone-20261223-000756-0001.jpg",
 "snapshot_crop": "outputs/events/snapshots/no_helmet_in_zone-20261223-000756-0001_crop.jpg",
 "snapshot_crop_url": "/snapshots/no_helmet_in_zone-20261223-000756-0001_crop.jpg"}

{"seq": 3, "type": "no_helmet_in_zone", "state": "end",
 "event_id": "no_helmet_in_zone-20261223-000756-0001", "zone_id": "zone-left", "zone": "Left no-go",
 "t": 12.8, "time": "2026-12-23T00:08:09+05:30", "reason": "helmet on", "duration_s": 2.6, "track_id": 7}
```

One alert per person per visit to a zone. If the tracker loses the person and picks them up again
under a new id at the same spot, the same alert continues and its end event carries
`"track_ids": [7, 12]`. After a `helmet on` end the same person is not re-alerted for 20 s.

### Event fields

| Field | In | Meaning |
|---|---|---|
| `seq` | all | position in the feed (restarts at 1 with a new `run_id`) |
| `type` | all | `crowd_in_zone` or `no_helmet_in_zone` |
| `state` | all | `start` or `end` |
| `event_id` | all | `<type>-<run_id>-<n>`; same on start and end |
| `zone_id`, `zone` | all | zone id and its name |
| `t` | all | stream seconds since the pipeline started |
| `time` | all | device wall-clock time, ISO 8601 with UTC offset |
| `snapshot_url` | start | full frame with zones and boxes drawn (faces blurred if blur is on) |
| `snapshot_crop_url` | no-helmet start | close-up of the person (may be absent) |
| `snapshot`, `snapshot_crop` | start | file paths on the device (for debugging; use the `_url` fields) |
| `count`, `limit` | crowd start | people inside when it started, the limit at that time |
| `peak` | crowd | highest count so far / during the alert |
| `track_id` | no-helmet | tracker id of the person (also drawn as `#id` on the video) |
| `track_ids` | no-helmet end | all ids, when the person was re-tracked |
| `box`, `foot` | no-helmet start | person box `[x1, y1, x2, y2]` and feet point `[x, y]`, pixels of `frame_size` |
| `reason` | end | `crowd dispersed`, `left zone`, `helmet on`, `person lost`, `zone changed`, `zone deleted`, `rule turned off`, `stream ended` |
| `duration_s` | end | seconds between start and end |

## GET /snapshots/&lt;name&gt;.jpg

JPEG image (`image/jpeg`, cacheable for 1 h). Use the `snapshot_url` / `snapshot_crop_url` from an event
and add the token: `GET /snapshots/no_helmet_in_zone-20261223-000756-0001.jpg` with the
`Authorization` header, or `?token=` in an `<img src>`. Only file names from the snapshot folder are
accepted (no paths). Snapshots stay on the device; there is no clean-up yet, so copy them to cloud
storage when you receive the event.

## GET /stream.mjpg

`multipart/x-mixed-replace; boundary=frame` — a JPEG per frame (zones, people boxes, alert banners
drawn; faces blurred when face blur is on), up to 15 fps. A browser shows it directly in
`<img src="http://<device>:8080/stream.mjpg?token=...">`. The device encodes each frame once for all
viewers, but every viewer is a separate connection: for many web users, have the cloud server open
one connection and relay it.

## Notes for the cloud side

- The API is plain HTTP. Put it behind a VPN / tunnel or a TLS reverse proxy before it crosses the
  internet, because the token travels in every request.
- The device must be reachable from the cloud on its API port (it is usually behind NAT on site).
- CORS is open (`Access-Control-Allow-Origin: *`), so a browser page can call the device directly
  if it can reach it; server-to-server calls don't need CORS.
- Suggested polling: `/api/v1/events` every 1 s, `/api/v1/status` every 1–5 s.
- Camera heartbeat is not part of this API (handled separately).
