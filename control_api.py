"""Small HTTP control API + MJPEG preview for the board. Python stdlib only.

Endpoints (all JSON; auth with `Authorization: Bearer <token>` or `?token=<token>`):
  GET          /api/v1/status              runtime status + current settings
  GET          /api/v1/privacy/face-blur   -> {"enabled": true}
  PUT | POST   /api/v1/privacy/face-blur   body {"enabled": false}
  GET | PUT    /api/v1/zones               zone list, body {"zones": [{"id", "name", "points": [[x, y], ...]
                                           as 0..1 fractions, "crowd_limit": int|null, "no_helmet": bool,
                                           "color": "#rrggbb"}]}
  GET          /api/v1/events?after=N      events with seq > N (the page polls this)
  GET          /snapshots/<file>.jpg       event snapshots
  GET          /stream.mjpg                post-processed live view (what the web app shows)
  GET          /                           zone editor page (web/index.html, no token needed: holds no data)

Settings are persisted to a JSON file so a toggle survives a restart.

The web app reaches this API directly on the LAN or through a tunnel; a cloud
relay can later call Settings.set() the same way without touching the pipeline.
"""
import hmac
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2


class Settings:
    """Thread-safe key/value settings persisted to a JSON file."""

    def __init__(self, path, defaults):
        self.path = path
        self._lock = threading.Lock()
        self._data = dict(defaults)
        if path and os.path.exists(path):
            try:
                self._data.update(json.load(open(path)))
            except (OSError, ValueError) as e:
                print(f"[warn] ignoring unreadable settings file {path}: {e}")

    def get(self, key):
        with self._lock:
            return self._data.get(key)

    def snapshot(self):
        with self._lock:
            return dict(self._data)

    def set(self, key, value):
        with self._lock:
            self._data[key] = value
            if self.path:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                tmp = f"{self.path}.{threading.get_ident()}.tmp"
                with open(tmp, "w") as f:
                    json.dump(self._data, f, indent=2)
                os.replace(tmp, self.path)  # atomic: readers never see a half-written file


ZONE_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
SNAPSHOT_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,96}\.jpg$")


def validate_zones(zones):
    """Check a zone list from the web UI; returns a clean copy or raises ValueError."""
    if not isinstance(zones, list) or len(zones) > 16:
        raise ValueError("'zones' must be a list of at most 16 zones")
    out, ids = [], set()
    for z in zones:
        if not isinstance(z, dict):
            raise ValueError("each zone must be an object")
        zid = z.get("id")
        if not isinstance(zid, str) or not ZONE_ID.match(zid) or zid in ids:
            raise ValueError("zone 'id' must be unique, 1-32 chars of letters, digits, _ or -")
        ids.add(zid)
        pts = z.get("points")
        if not isinstance(pts, list) or not 3 <= len(pts) <= 64:
            raise ValueError(f"zone {zid}: 'points' needs 3 to 64 [x, y] pairs")
        clean = []
        for p in pts:
            if (not isinstance(p, list) or len(p) != 2
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in p)):
                raise ValueError(f"zone {zid}: points are [x, y] with 0 <= x, y <= 1")
            clean.append([round(float(p[0]), 4), round(float(p[1]), 4)])
        name = z.get("name", zid)
        if not isinstance(name, str) or len(name) > 40:
            raise ValueError(f"zone {zid}: 'name' must be text of at most 40 chars")
        limit = z.get("crowd_limit")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= 1000):
            raise ValueError(f"zone {zid}: 'crowd_limit' must be a whole number 0-1000 or null")
        no_helmet = z.get("no_helmet", True)
        if not isinstance(no_helmet, bool):
            raise ValueError(f"zone {zid}: 'no_helmet' must be true or false")
        color = z.get("color", "#e62828")
        if not isinstance(color, str) or not re.match(r"^#[0-9a-fA-F]{6}$", color):
            raise ValueError(f"zone {zid}: 'color' must look like #rrggbb")
        out.append({"id": zid, "name": name.strip() or zid, "points": clean, "crowd_limit": limit,
                    "no_helmet": no_helmet, "color": color})
    return out


class ControlServer:
    def __init__(self, settings, host="0.0.0.0", port=8080, token=None, cors_origin="*",
                 status_fn=None, stream_fps=15, jpeg_quality=80, events_fn=None, snapshot_dir=None,
                 web_dir=None):
        self.settings, self.token, self.cors_origin = settings, token, cors_origin
        self.status_fn = status_fn or (lambda: {})
        self.events_fn = events_fn or (lambda after: [])
        self.snapshot_dir, self.web_dir = snapshot_dir, web_dir
        self.stream_fps, self.jpeg_quality = stream_fps, jpeg_quality
        self._frame, self._frame_id, self._jpeg, self._jpeg_id = None, 0, None, -1
        self._cond = threading.Condition()
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = None

    # ---- pipeline side ----
    def publish_frame(self, bgr):
        """Hand over the latest post-processed frame (cheap: JPEG encoding happens lazily)."""
        with self._cond:
            self._frame, self._frame_id = bgr, self._frame_id + 1
            self._cond.notify_all()

    def start(self):
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="control-api", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def _latest_jpeg(self, after_id, timeout=2.0):
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id > after_id, timeout=timeout)
            if self._frame is None:
                return None, after_id
            if self._jpeg_id != self._frame_id:  # encode once per frame, shared by all viewers
                ok, buf = cv2.imencode(".jpg", self._frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                self._jpeg, self._jpeg_id = (buf.tobytes() if ok else None), self._frame_id
            return self._jpeg, self._frame_id

    # ---- HTTP side ----
    def _make_handler(srv):  # noqa: N805 - `srv` is the ControlServer, `self` is the request
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # keep the pipeline console readable
                pass

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", srv.cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, PUT, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

            def _json(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self._cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self, query):
                if not srv.token:
                    return True
                auth = self.headers.get("Authorization", "")
                given = auth[7:] if auth.startswith("Bearer ") else (query.get("token") or [""])[0]
                return hmac.compare_digest(given.encode(), srv.token.encode())

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n > 65536:
                    raise ValueError("body too large")
                return json.loads(self.rfile.read(n) or b"{}")

            def do_OPTIONS(self):  # CORS preflight from the browser, carries no token
                self.send_response(204)
                self._cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _file(self, path, ctype, cache="no-cache"):
                try:
                    data = open(path, "rb").read()
                except OSError:
                    return self._json(404, {"error": "not found"})
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                url = urlparse(self.path)
                if url.path in ("/", "/index.html") and srv.web_dir:
                    return self._file(os.path.join(srv.web_dir, "index.html"), "text/html; charset=utf-8")
                query = parse_qs(url.query)
                if not self._authorized(query):
                    return self._json(401, {"error": "unauthorized"})
                if url.path == "/api/v1/zones":
                    return self._json(200, {"zones": srv.settings.get("zones") or []})
                if url.path == "/api/v1/events":
                    try:
                        after = int((query.get("after") or ["0"])[0])
                    except ValueError:
                        return self._json(400, {"error": "'after' must be a number"})
                    return self._json(200, {"events": srv.events_fn(after)})
                if url.path.startswith("/snapshots/") and srv.snapshot_dir:
                    name = url.path[len("/snapshots/"):]
                    if not SNAPSHOT_NAME.match(name):  # no paths, no '..': only files in the snapshot folder
                        return self._json(404, {"error": "not found"})
                    return self._file(os.path.join(srv.snapshot_dir, name), "image/jpeg", "max-age=3600")
                if url.path == "/api/v1/privacy/face-blur":
                    return self._json(200, {"enabled": bool(srv.settings.get("face_blur"))})
                if url.path == "/api/v1/status":
                    return self._json(200, {"settings": srv.settings.snapshot(), **srv.status_fn()})
                if url.path == "/stream.mjpg":
                    return self._stream()
                return self._json(404, {"error": "not found"})

            def do_PUT(self):
                url = urlparse(self.path)
                if not self._authorized(parse_qs(url.query)):
                    return self._json(401, {"error": "unauthorized"})
                if url.path == "/api/v1/zones":
                    try:
                        zones = validate_zones(self._body().get("zones"))
                    except (ValueError, AttributeError) as e:
                        return self._json(400, {"error": str(e)})
                    srv.settings.set("zones", zones)
                    print(f"[api] {len(zones)} zone(s) set: {', '.join(z['name'] for z in zones) or '-'}", flush=True)
                    return self._json(200, {"zones": zones})
                if url.path != "/api/v1/privacy/face-blur":
                    return self._json(404, {"error": "not found"})
                try:
                    enabled = self._body().get("enabled")
                except (ValueError, AttributeError):
                    return self._json(400, {"error": "body must be JSON like {\"enabled\": true}"})
                if not isinstance(enabled, bool):
                    return self._json(400, {"error": "'enabled' must be true or false"})
                srv.settings.set("face_blur", enabled)
                print(f"[api] face blur {'ON' if enabled else 'OFF'} (from {self.client_address[0]})", flush=True)
                return self._json(200, {"enabled": enabled})

            do_POST = do_PUT

            def _stream(self):
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last, period = 0, 1.0 / max(1, srv.stream_fps)
                try:
                    while True:
                        t = time.time()
                        jpg, last = srv._latest_jpeg(last)
                        if jpg is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(max(0.0, period - (time.time() - t)))
                except (BrokenPipeError, ConnectionResetError):
                    pass  # viewer closed the page
        return Handler
