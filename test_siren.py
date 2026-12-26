"""Tests for the alert speaker. Silent: a fake player writes a line instead of making a sound.

  .venv/bin/python test_siren.py        # expect: RESULT: PASS
"""
import os
import tempfile
import time

import numpy as np

from safety import SafetyMonitor, Zone
from siren import Siren
from speakers import Speaker
from yolo_tflite import Detection

FAILS = []
d = tempfile.mkdtemp()
SOUND = os.path.join(d, "alert.mp3")
open(SOUND, "wb").write(b"x")
HELMET = [{"type": "no_helmet_in_zone", "zone": "Gate"}]
BOX = Speaker("box", "Test Speaker", "usb", "pulse")
CROWD = [{"type": "crowd_in_zone", "zone": "Gate"}]


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    cond or FAILS.append(name)


def make(name, on=True, seconds=0.2, code=0, **kw):
    """A Siren whose player appends to a log file, waits `seconds` and exits with `code`."""
    log, sw = os.path.join(d, name), {"on": on}
    kw.setdefault("find", lambda: [BOX])
    s = Siren(SOUND, enabled=lambda: sw["on"],
              command=["sh", "-c", f'echo "$0" >> {log}; exec sleep {seconds}; ' if not code else f"exit {code}"], **kw)
    return s, sw, lambda: len(open(log).readlines()) if os.path.exists(log) else 0


def wait_done(s):
    t = time.time()
    while s.state()["playing"] and time.time() - t < 5:
        time.sleep(0.02)


s, sw, plays = make("off", on=False)
for t in range(30):
    s.update(HELMET, now=t)
time.sleep(0.1)
check("speaker off: an alert plays nothing", plays() == 0 and not s.state()["playing"])

s, sw, plays = make("basic", every=10)
s.update([], now=0)
check("no alert: nothing plays", not s.state()["playing"])
t = time.time()
s.update(HELMET, now=1)
check("starting the sound does not hold up the video", time.time() - t < 0.1)
st = s.state()
check("alert: playing, and it says why", st["playing"] and st["alerts"] == HELMET and st["plays"] == 1)
s.update(HELMET + CROWD, now=1.05)
check("two alerts at once make one sound", s.state()["plays"] == 1)
wait_done(s)
check("sound finished without error", not s.state()["playing"] and s.state()["error"] is None and plays() == 1)
s.update(HELMET, now=9)
check("quiet between repeats", s.state()["plays"] == 1)
s.update(HELMET, now=11)
check("repeats every 10 s while the alert is open", s.state()["plays"] == 2)
wait_done(s)
s.update([], now=30)
check("silent once the alert has ended", s.state()["plays"] == 2)

s, sw, plays = make("switch", seconds=5)
s.update(HELMET, now=0)
sw["on"] = False
s.update(HELMET, now=0.1)
time.sleep(0.1)
check("switching off stops the sound at once", not s.state()["playing"] and s.state()["error"] is None)
sw["on"] = True
s.update(HELMET, now=0.2)
check("switching on during an alert plays at once", s.state()["playing"])
s.close()
check("closing the program stops the sound", not s.state()["playing"])

s, sw, plays = make("broken", code=3)
s.update(HELMET, now=0)
wait_done(s)
check("a failing player is reported", "3" in (s.state()["error"] or ""))
for text in ("No more combinations to try, audio open failed", "ERROR Could not open audio device for playback."):
    s = Siren(SOUND, enabled=lambda: True, find=lambda: [BOX], command=["sh", "-c", f"echo '{text}' >&2"])
    s.update(HELMET, now=0)
    wait_done(s)
    st = s.state()
    check(f"speaker can't be opened, player still says success: {text[:20]}...",
          "Test Speaker" in (st["error"] or "") and st["plays"] == 0 and st["last_played"] is None)
s = Siren(os.path.join(d, "missing.mp3"), enabled=lambda: True, find=lambda: [BOX], command=["true"])
s.update(HELMET, now=0)
check("a missing sound file is reported, not fatal", "missing.mp3" in (s.state()["error"] or "") and s.state()["plays"] == 0)
s = Siren(SOUND, enabled=lambda: True, find=lambda: [BOX], command=["no-such-player"])
s.update(HELMET, now=0)
check("a missing player is reported, not fatal", s.state()["error"] and not s.state()["playing"])
s, sw, plays = make("hung", seconds=30, max_s=0.1)
s.update(HELMET, now=0)
time.sleep(0.2)
s.update(HELMET, now=1)
check("a player that hangs is stopped and reported", not s.state()["playing"] and s.state()["error"])

here = []
s, sw, plays = make("plug", find=lambda: here)
s.update(HELMET, now=0)
check("no speaker: reported, nothing played", s.state()["error"] == "no speaker found" and s.state()["output"] is None and plays() == 0)
here.append(BOX)
s.update(HELMET, now=10)
st = s.state()
check("speaker plugged in later is used without a restart", st["playing"] and st["error"] is None and st["output"]["label"] == "Test Speaker")
wait_done(s)

# the real rules -> open_alerts() -> speaker
m = SafetyMonitor(Zone([(0, 0), (640, 0), (640, 720), (0, 720)], name="Gate"), fps=15, out_dir=os.path.join(d, "ev"))
frame = np.zeros((720, 1280, 3), np.uint8)
bare = [Detection(0, "person", 0.9, (300, 300, 360, 480)), Detection(12, "head", 0.8, (315, 300, 345, 335))]
s, sw, plays = make("rules")
seen = []
for i in range(30):
    m.update(frame, bare, i / 15)
    seen.append(m.open_alerts())
    s.update(seen[-1], now=i / 15)
check("no-helmet rule reaches the speaker", seen[0] == [] and seen[-1] == HELMET and s.state()["plays"] == 1)
for i in range(30, 60):
    m.update(frame, [], i / 15)
check("nobody visible any more: no open alert for the speaker", m.open_alerts() == [])
s.close()

print("RESULT:", "PASS" if not FAILS else f"FAIL {FAILS}")
raise SystemExit(1 if FAILS else 0)
