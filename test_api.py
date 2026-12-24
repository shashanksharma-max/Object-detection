"""Tests for the device API: zones, events, snapshots. Run: .venv/bin/python test_api.py"""
import json, os, sys, tempfile, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from control_api import ControlServer, Settings, validate_zones

d = tempfile.mkdtemp()
os.makedirs(os.path.join(d, "snaps"))
open(os.path.join(d, "snaps", "a-0001.jpg"), "wb").write(b"\xff\xd8jpg")
open(os.path.join(d, "secret.txt"), "w").write("x")
st = Settings(os.path.join(d, "s.json"), {"face_blur": True, "zones": []})
srv = ControlServer(st, host="127.0.0.1", port=0, token="tok", events_fn=lambda a: [{"seq": 1}] if a < 1 else [],
                    snapshot_dir=os.path.join(d, "snaps")).start()
base = f"http://127.0.0.1:{srv.port}"
FAILS = []
def req(method, path, body=None, auth=True):
    r = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None)
    if auth: r.add_header("Authorization", "Bearer tok")
    try:
        with urllib.request.urlopen(r) as f: return f.status, f.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name); cond or FAILS.append(name)

c, _ = req("GET", "/", auth=False); check("no web page: / needs token", c == 401)
c, _ = req("GET", "/index.html"); check("no web page: / is 404", c == 404)
c, _ = req("GET", "/api/v1/zones", auth=False); check("zones need token", c == 401)
z = {"id": "zone-a", "name": "Gate", "points": [[0, 0], [0.5, 0], [0.5, 1]], "crowd_limit": 3, "no_helmet": True, "color": "#ff0000"}
c, b = req("PUT", "/api/v1/zones", {"zones": [z]}); check("valid zone saved", c == 200 and json.loads(b)["zones"][0]["name"] == "Gate")
check("zones persisted to settings file", json.load(open(os.path.join(d, "s.json")))["zones"][0]["id"] == "zone-a")
for bad, why in [([dict(z, points=[[0, 0], [1, 1]])], "two points"), ([dict(z, points=[[0, 0], [2, 0], [0, 1]])], "x > 1"),
                 ([z, z], "duplicate id"), ([dict(z, id="../x")], "bad id"), ([dict(z, crowd_limit="5")], "limit as text"),
                 ([dict(z, color="red")], "bad colour"), ("nope", "not a list")]:
    c, _ = req("PUT", "/api/v1/zones", {"zones": bad}); check(f"rejects {why}", c == 400)
c, b = req("PUT", "/api/v1/zones", {"zones": [dict(z, crowd_limit=None)]}); check("crowd limit can be off", c == 200 and json.loads(b)["zones"][0]["crowd_limit"] is None)
c, b = req("GET", "/api/v1/speaker"); check("speaker is off by default", c == 200 and json.loads(b) == {"enabled": False})
c, b = req("PUT", "/api/v1/speaker", {"enabled": True}); check("speaker switched on", c == 200 and st.get("speaker") is True)
check("face blur untouched by the speaker switch", st.get("face_blur") is True)
c, _ = req("PUT", "/api/v1/speaker", {"enabled": "yes"}); check("speaker rejects non-boolean", c == 400)
c, _ = req("PUT", "/api/v1/speaker", {"enabled": False}, auth=False); check("speaker needs token", c == 401 and st.get("speaker") is True)
c, b = req("GET", "/api/v1/events?after=0"); check("events feed", c == 200 and json.loads(b)["events"] == [{"seq": 1}])
c, b = req("GET", "/api/v1/events?after=1"); check("events after seq", json.loads(b)["events"] == [])
c, _ = req("GET", "/api/v1/events?after=x"); check("bad after rejected", c == 400)
c, b = req("GET", "/snapshots/a-0001.jpg"); check("snapshot served", c == 200 and b.startswith(b"\xff\xd8"))
c, _ = req("GET", "/snapshots/..%2Fsecret.txt"); check("no path traversal (encoded)", c == 404)
c, _ = req("GET", "/snapshots/../secret.txt"); check("no path traversal", c == 404)
c, _ = req("GET", "/snapshots/a-0001.jpg", auth=False); check("snapshots need token", c == 401)
srv.stop()
print("RESULT:", "PASS" if not FAILS else f"FAIL {FAILS}")
raise SystemExit(1 if FAILS else 0)
