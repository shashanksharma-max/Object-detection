"""Tests for the tracker, no-go zone and alerts. Runs anywhere:

  .venv/bin/python test_safety.py        # expect: RESULT: PASS
"""
import json
import os
import tempfile

import numpy as np

from safety import SafetyMonitor, Zone
from tracker import Tracker
from yolo_tflite import Detection

FAILS = []
W, H, FPS = 1280, 720, 15


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' - ' + str(detail)) if detail and not cond else ''}")
    if not cond:
        FAILS.append(name)


def person(x, y, w=60, h=180, s=0.9):
    return Detection(0, "person", s, (x, y, x + w, y + h))


def helmet_on(p, s=0.8, label="helmet"):
    x1, y1, x2, _ = p.box
    w = x2 - x1
    return Detection(10, label, s, (x1 + 0.2 * w, y1 - 5, x2 - 0.2 * w, y1 + 25))


def head_on(p, s=0.8):
    x1, y1, x2, _ = p.box
    w = x2 - x1
    return Detection(12, "head", s, (x1 + 0.25 * w, y1, x2 - 0.25 * w, y1 + 35))


def test_tracker():
    print("Tracker")
    tr = Tracker()
    ids = []
    for i in range(30):  # one person walking right, another standing still
        tracks = tr.update([person(100 + 4 * i, 300), person(900, 300)])
        ids.append(sorted(t.id for t in tracks))
    check("two people get two stable ids", all(x == ids[5] for x in ids[5:]) and len(ids[5]) == 2, ids[-1])
    walker = min(ids[-1])
    for i in range(5):  # walker missed for 5 frames (occlusion)
        tr.update([person(900, 300)])
    tracks = tr.update([person(100 + 4 * 35, 300), person(900, 300)])
    check("id survives a short occlusion", walker in [t.id for t in tracks], [t.id for t in tracks])
    tr2 = Tracker()
    out = tr2.update([person(500, 300)])
    check("new track is tentative on its first frame", out == [])
    out = tr2.update([person(502, 300)])
    check("track confirmed on its second hit", len(out) == 1)


def test_zone():
    print("Zone")
    z = Zone.parse("left-half", W, H)
    check("left half contains a point at x=100", z.contains((100, 400)))
    check("left half excludes a point at x=1000", not z.contains((1000, 400)))
    z2 = Zone.parse("0,0,0.5,0,0.5,1,0,1", W, H)
    check("polygon spec equals left-half", z2.contains((100, 400)) and not z2.contains((1000, 400)))


def run(monitor, frames):
    events = []
    for i, dets in enumerate(frames):
        events += monitor.update(np.zeros((H, W, 3), np.uint8), dets, i / FPS)
    return events


def test_alerts():
    print("Alerts")
    with tempfile.TemporaryDirectory() as d:
        mon = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        # 6 helmeted people inside the zone for 3 s -> one crowd alert, no helmet alerts
        crowd = [person(20 + 100 * k, 300) for k in range(6)]
        dets = crowd + [helmet_on(p) for p in crowd] + [head_on(p) for p in crowd]
        ev = run(mon, [dets] * (3 * FPS))
        starts = [e for e in ev if e["type"] == "crowd_in_zone" and e["state"] == "start"]
        check("crowd alert fires once for >5 people", len(starts) == 1, ev)
        check("no helmet alert for helmeted people", not any(e["type"] == "no_helmet_in_zone" for e in ev))
        check("crowd event has a snapshot on disk", starts and os.path.exists(starts[0]["snapshot"]))
        check("crowd event reports the count", starts and starts[0]["count"] == 6, starts)
        # crowd shrinks to 4 for 3 s -> crowd alert ends
        ev = run(mon, [dets[:4] + [helmet_on(p) for p in crowd[:4]]] * (3 * FPS))
        check("crowd alert ends when the zone empties out", any(e["type"] == "crowd_in_zone" and e["state"] == "end" for e in ev), ev)
        check("events written to events.jsonl", os.path.exists(os.path.join(d, "events.jsonl")))
        lines = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"))]
        check("events.jsonl has start and end", [l["state"] for l in lines if l["type"] == "crowd_in_zone"] == ["start", "end"])

    with tempfile.TemporaryDirectory() as d:
        mon = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        # bare-headed person walks from the right half into the zone
        frames = []
        for i in range(4 * FPS):
            p = person(1100 - 15 * i, 300)
            frames.append([p, head_on(p)])
        ev = run(mon, frames)
        nh = [e for e in ev if e["type"] == "no_helmet_in_zone" and e["state"] == "start"]
        check("no-helmet alert fires once when entering the zone", len(nh) == 1, ev)
        check("alert only after the person is inside the zone", nh and nh[0]["foot"][0] < W / 2, nh)
        check("no-helmet event has snapshot", nh and os.path.exists(nh[0]["snapshot"]))
        # same person outside the zone, bare-headed -> no alert
        mon2 = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        p = person(1000, 300)
        ev = run(mon2, [[p, head_on(p)]] * (3 * FPS))
        check("no alert for a bare head outside the zone", not any(e["type"] == "no_helmet_in_zone" for e in ev))
        # helmet flickering off for 2 frames out of 10 must not alert
        mon3 = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        p = person(200, 300)
        frames = [[p, head_on(p)] + ([] if i % 5 == 0 else [helmet_on(p)]) for i in range(3 * FPS)]
        ev = run(mon3, frames)
        check("occasional missed helmet does not alert", not any(e["type"] == "no_helmet_in_zone" for e in ev), ev)
        # specialist 'no-helmet' label alone is enough evidence
        mon4 = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        ev = run(mon4, [[p, helmet_on(p, label="no-helmet")]] * (2 * FPS))
        check("'no-helmet' detection counts as no helmet", any(e["type"] == "no_helmet_in_zone" for e in ev), ev)


def test_alert_stability():
    print("Alert stability")
    with tempfile.TemporaryDirectory() as d:
        # soft cap: models call it 'helmet' in 40% of frames -> one alert, not a flicker of alerts
        mon = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        p = person(200, 300)
        frames = [[p, head_on(p)] + ([helmet_on(p)] if i % 5 in (0, 1) else []) for i in range(10 * FPS)]
        ev = run(mon, frames)
        starts = [e for e in ev if e["type"] == "no_helmet_in_zone" and e["state"] == "start"]
        check("ambiguous hat gives exactly one alert", len(starts) == 1, [(e['state'], e['t']) for e in ev])
        # person standing on the zone edge, feet flicker in/out every other frame -> one alert
        mon = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        frames = []
        for i in range(8 * FPS):
            q = person(W / 2 - 30 + (4 if i % 6 < 2 else -4), 300)
            frames.append([q, head_on(q)])
        ev = run(mon, frames)
        check("feet on the zone edge give one alert", len([e for e in ev if e["state"] == "start"]) == 1,
              [(e['state'], e['t']) for e in ev])
        # bare-headed person lost for 3 s (new track id afterwards) at the same spot -> same event continues
        mon = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        p = person(200, 300)
        frames = [[p, head_on(p)]] * (2 * FPS) + [[]] * (3 * FPS) + [[p, head_on(p)]] * (2 * FPS)
        ev = run(mon, frames)
        check("re-tracked person does not raise a second alert",
              len([e for e in ev if e["state"] == "start"]) == 1, [(e['state'], e['t']) for e in ev])
        # helmet put on for good -> alert ends
        mon = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        frames = [[p, head_on(p)]] * (2 * FPS) + [[p, head_on(p), helmet_on(p)]] * (3 * FPS)
        ev = run(mon, frames)
        # helmet flips on/off every 3 s (ambiguous hat): after a 'helmet on' close, 20 s cooldown
        mon2 = SafetyMonitor(Zone.parse("left-half", W, H), fps=FPS, crowd_threshold=5, out_dir=d)
        cyc = ([[p, head_on(p)]] * (3 * FPS) + [[p, head_on(p), helmet_on(p)]] * (3 * FPS)) * 3
        ev2 = run(mon2, cyc)
        check("same person is not re-alerted within the cooldown",
              len([e for e in ev2 if e["state"] == "start"]) == 1, [(e['state'], e['t']) for e in ev2])
        check("alert ends once a helmet is clearly on", any(e["state"] == "end" and e.get("reason") == "helmet on" for e in ev),
              [(e['state'], e['t'], e.get('reason')) for e in ev])


def zone(zid, spec, limit=5, no_helmet=True, name=None):
    return Zone.parse(spec, W, H, zone_id=zid, name=name or zid, crowd_limit=limit, no_helmet=no_helmet)


def test_multi_zone_and_editing():
    print("Several zones + live editing")
    with tempfile.TemporaryDirectory() as d:
        left, right = zone("L", "left-half", limit=2), zone("R", "right-half", limit=None)
        mon = SafetyMonitor([left, right], fps=FPS, out_dir=d)
        crowd = [person(20 + 120 * k, 300) for k in range(3)]  # 3 helmeted people on the left
        bare = person(1000, 300)  # bare head on the right
        frame = crowd + [helmet_on(p) for p in crowd] + [bare, head_on(bare)]
        ev = run(mon, [frame] * (2 * FPS))
        starts = [(e["type"], e["zone_id"]) for e in ev if e["state"] == "start"]
        check("crowd alert in the left zone only", ("crowd_in_zone", "L") in starts and ("crowd_in_zone", "R") not in starts, starts)
        check("no-helmet alert in the right zone only", ("no_helmet_in_zone", "R") in starts
              and ("no_helmet_in_zone", "L") not in starts, starts)
        check("counts per zone", mon.counts == {"L": 3, "R": 1}, mon.counts)

        # rename both + change the left limit (same shapes): open alerts carry on, nothing re-raised
        edited = [zone("L", "left-half", limit=1, name="Gate"), zone("R", "right-half", limit=None, name="Pit")]
        ev = mon.set_zones(edited) + run(mon, [frame] * FPS)
        check("renaming / new limit keeps open alerts", ev == [], [(e["type"], e["state"]) for e in ev])
        check("open alert shows the new zone name", mon.crowd["L"]["event"]["zone"] == "Gate")

        # switch the right zone's no-helmet rule off: its alert ends
        ev = mon.set_zones([edited[0], zone("R", "right-half", limit=None, no_helmet=False, name="Pit")])
        ev += run(mon, [frame] * FPS)
        check("turning the rule off ends the alert, no new one",
              [(e["type"], e["state"], e.get("reason")) for e in ev] == [("no_helmet_in_zone", "end", "rule turned off")], ev)

        # move the left zone so nobody is in it: crowd alert ends, no new one
        ev = mon.set_zones([zone("L", "0.9,0,1,0,1,0.1", limit=1, name="Gate")])
        ev += run(mon, [frame] * FPS)
        check("reshaped zone closes its alert", any(e["type"] == "crowd_in_zone" and e["state"] == "end"
                                                    and e["reason"] == "zone changed" for e in ev), ev)
        check("deleted zone is gone from counts", "R" not in mon.counts, mon.counts)
        check("no starts after the zone moved away", not any(e["state"] == "start" for e in ev), ev)


if __name__ == "__main__":
    test_tracker()
    test_zone()
    test_alerts()
    test_alert_stability()
    test_multi_zone_and_editing()
    print("RESULT:", "PASS" if not FAILS else f"FAIL ({len(FAILS)}): {FAILS}")
    raise SystemExit(1 if FAILS else 0)
