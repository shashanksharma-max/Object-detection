"""No-go zone monitoring: tracked people, helmet state per person, crowd and no-helmet alerts.

Any number of zones (polygons); each has its own crowd limit and no-helmet rule, and
the zone list can be replaced while running (set_zones, used by the web UI).

Per frame:
  1. people from all models are merged and tracked (tracker.py),
  2. each tracked person gets a helmet observation from the boxes in the top third of
     their box: 'helmet', 'no-helmet' (specialist label) or a bare 'head' (SH17),
  3. the observations are voted over the last 15 frames, so one missed helmet
     never raises an alert (alert opens at >= 60% 'no helmet' votes and only closes
     at >= 80% 'helmet' votes, so soft caps the models half-recognise don't flicker),
  4. a person enters a zone when their feet (bottom-centre of the box) have been
     inside the polygon for 3 frames in a row, and leaves after 8 frames outside,
  5. alerts, per zone:
       crowd_in_zone      more than `crowd_limit` people in the zone for 1 s
                          (ends after 2 s at or below the limit; crowd_limit None = off)
       no_helmet_in_zone  a person voted 'no helmet' is in the zone (if the zone's
                          no_helmet rule is on; one event per person per visit; ends when
                          they leave, put a helmet on, or stay lost for 10 s; a person
                          re-tracked under a new id at the same spot continues the event)
     each start/end is appended to <out_dir>/events.jsonl, starts get a snapshot.
"""
import datetime as dt
import json
import os
import threading
from collections import deque

import cv2
import numpy as np

from tracker import Tracker, iou_matrix

GREEN, RED, AMBER, WHITE = (60, 200, 60), (40, 40, 230), (0, 190, 255), (255, 255, 255)


def hex_to_bgr(s, default=RED):
    try:
        s = s.lstrip("#")
        return int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16)
    except (AttributeError, ValueError, IndexError):
        return default


class Zone:
    def __init__(self, points, name="NO-GO ZONE", zone_id="zone-1", crowd_limit=5, no_helmet=True, color=RED):
        self.points = np.asarray(points, np.int32)
        self.name, self.id = name, zone_id
        self.crowd_limit, self.no_helmet, self.color = crowd_limit, no_helmet, color

    @staticmethod
    def fractions(spec):
        """'left-half' | 'right-half' | 'x1,y1,x2,y2,...' in 0..1 fractions -> [[x, y], ...]."""
        presets = {"left-half": [0, 0, .5, 0, .5, 1, 0, 1], "right-half": [.5, 0, 1, 0, 1, 1, .5, 1]}
        vals = presets.get(spec) or [float(v) for v in spec.split(",")]
        if len(vals) < 6 or len(vals) % 2:
            raise ValueError("zone needs at least 3 x,y points")
        return [[float(x), float(y)] for x, y in zip(vals[::2], vals[1::2])]

    @classmethod
    def parse(cls, spec, w, h, **kw):
        return cls([(round(x * w), round(y * h)) for x, y in cls.fractions(spec)], **kw)

    @classmethod
    def from_dict(cls, d, w, h):
        """Web UI format: {"id", "name", "points": [[x, y], ...] as 0..1, "crowd_limit": int|null,
        "no_helmet": bool, "color": "#rrggbb"}."""
        return cls([(round(x * w), round(y * h)) for x, y in d["points"]], name=d.get("name") or d["id"],
                   zone_id=d["id"], crowd_limit=d.get("crowd_limit"), no_helmet=d.get("no_helmet", True),
                   color=hex_to_bgr(d.get("color")))

    def contains(self, pt):
        return cv2.pointPolygonTest(self.points, (float(pt[0]), float(pt[1])), False) >= 0


def _in_head(pbox, box):
    x1, y1, x2, y2 = pbox
    w, h = x2 - x1, y2 - y1
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x1 - 0.1 * w <= cx <= x2 + 0.1 * w and y1 - 0.1 * h <= cy <= y1 + 0.33 * h


class Membership:
    """One person in one zone: entry/exit hysteresis and the open no-helmet event."""

    def __init__(self):
        self.in_run = self.out_run = 0
        self.inside = False
        self.alert = None
        self.quiet_until = -1.0  # no new alert before this time (after a 'helmet on' close)

    def step(self, inside, enter=3, leave=8):
        self.in_run, self.out_run = (self.in_run + 1, 0) if inside else (0, self.out_run + 1)
        if not self.inside and self.in_run >= enter:
            self.inside = True
        elif self.inside and self.out_run >= leave:
            self.inside = False


class PersonState:
    def __init__(self):
        self.votes = deque(maxlen=15)
        self.zones = {}  # zone id -> Membership

    def ratios(self):
        n = len(self.votes)
        if n < 5:
            return 0.0, 0.0
        return (sum(v == "no_helmet" for v in self.votes) / n, sum(v == "helmet" for v in self.votes) / n)

    def helmet(self):
        no, yes = self.ratios()
        return "no_helmet" if no >= 0.6 else "helmet" if yes >= 0.5 else "unknown"

    def alerting(self):
        return any(m.alert for m in self.zones.values())


class SafetyMonitor:
    def __init__(self, zones, fps, crowd_threshold=None, out_dir="outputs/events", person_labels=("person",),
                 person_conf=0.15, recent=300):
        """zones: a Zone or a list of them. crowd_threshold, if given, overrides every zone's crowd_limit."""
        self.fps = fps
        self.out_dir = out_dir
        self.snap_dir = os.path.join(out_dir, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)
        self.events_path = os.path.join(out_dir, "events.jsonl")
        self.person_labels, self.person_conf = person_labels, person_conf
        self.tracker = Tracker()
        self.states = {}
        self.crowd = {}  # zone id -> {"event", "over", "under"}
        self._n_events = 0
        # unique per run, so event ids and snapshot names never repeat after a restart
        self.run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self._orphans = []  # open no-helmet events whose person was lost: (event, last box, t lost, zone id)
        self.orphan_s = 10.0
        self.realert_s = 20.0
        self.visible = []  # tracks drawn this frame
        self.counts = {}  # zone id -> people inside
        self.t = 0.0
        self.recent = deque(maxlen=recent)  # (seq, event) for the web UI feed
        self.seq = 0
        self._recent_lock = threading.Lock()  # the API thread reads the feed
        zones = [zones] if isinstance(zones, Zone) else list(zones or [])
        if crowd_threshold is not None:
            for z in zones:
                z.crowd_limit = crowd_threshold
        self.zones = zones

    @property
    def zone(self):  # single-zone callers
        return self.zones[0] if self.zones else None

    @property
    def in_zone_count(self):
        return sum(self.counts.values())

    def set_zones(self, zones):
        """Replace the zones while running; returns the end events this causes.

        A zone whose id and shape are unchanged keeps its people and open alerts, so renaming
        it or changing its crowd limit doesn't re-raise anything. A moved/reshaped zone starts
        over; a deleted zone, or a rule switched off, closes its open alerts."""
        old = {z.id: z for z in self.zones}
        new = {z.id: z for z in zones}
        out = []
        for zid, o in old.items():
            z = new.get(zid)
            if z is None:
                out += self._close_zone(zid, "zone deleted", reset=True)
            elif not np.array_equal(o.points, z.points):
                out += self._close_zone(zid, "zone changed", reset=True)
            else:
                if z.crowd_limit is None:
                    out += self._close_zone(zid, "rule turned off", helmet=False)
                if not z.no_helmet:
                    out += self._close_zone(zid, "rule turned off", crowd=False)
        for zid, z in new.items():  # open events show the zone's current name
            for ev in self._open_events(zid):
                ev["zone"] = z.name
        self.zones = list(zones)
        self.counts = {z.id: self.counts.get(z.id, 0) for z in self.zones}
        self._log(out)
        return out

    def open_alerts(self):
        """Alerts open right now for what is in view, one entry per rule and zone: [{"type", "zone"}]."""
        evs = [c["event"] for c in self.crowd.values() if c["event"] is not None]
        evs += [m.alert for tr in self.visible if tr.id in self.states
                for m in self.states[tr.id].zones.values() if m.alert]
        return [{"type": t, "zone": z} for t, z in dict.fromkeys((e["type"], e["zone"]) for e in evs)]

    def _open_events(self, zid):
        c = self.crowd.get(zid)
        evs = [c["event"]] if c and c["event"] is not None else []
        evs += [m.alert for st in self.states.values() for k, m in st.zones.items() if k == zid and m.alert]
        return evs + [o[0] for o in self._orphans if o[3] == zid]

    def _close_zone(self, zid, reason, crowd=True, helmet=True, reset=False):
        out = []
        c = self.crowd.get(zid)
        if crowd and c and c["event"] is not None:
            out.append(self._close(c["event"], reason, peak=c["event"]["peak"]))
            c["event"] = None
        if helmet:
            for st in self.states.values():
                m = st.zones.get(zid)
                if m is not None and m.alert is not None:
                    out.append(self._close(m.alert, reason))
                    m.alert = None
            for o in [o for o in self._orphans if o[3] == zid]:
                self._orphans.remove(o)
                out.append(self._close(o[0], reason))
        if reset:
            self.crowd.pop(zid, None)
            for st in self.states.values():
                st.zones.pop(zid, None)
        return out

    # ---------- per frame ----------
    def update(self, frame, dets, t):
        """frame: image used for snapshots (pass the privacy-blurred frame). Returns new events."""
        self.t = t
        persons = self._merge_people([d for d in dets if d.label in self.person_labels and d.score >= self.person_conf])
        seen = self.tracker.update(persons)
        evidence = [d for d in dets if d.label in ("helmet", "no-helmet", "head")]
        for tr in seen:
            st = self.states.setdefault(tr.id, PersonState())
            obs = self._observe(tr.box, evidence)
            if obs:
                st.votes.append(obs)
        # zone membership for every live track (coasting ones keep their last box)
        alive = [tr for tr in self.tracker.tracks if tr.hits >= self.tracker.min_hits and tr.lost <= 5]
        self.counts = {z.id: 0 for z in self.zones}
        for tr in alive:
            st = self.states.setdefault(tr.id, PersonState())
            foot = ((tr.box[0] + tr.box[2]) / 2, tr.box[3])
            for z in self.zones:
                m = st.zones.setdefault(z.id, Membership())
                m.step(z.contains(foot))
                self.counts[z.id] += m.inside
        self.visible = [tr for tr in alive if tr.lost <= 2]

        events = []
        for z in self.zones:
            events += self._crowd_events(frame, z)
            events += self._helmet_events(frame, alive, z)
        for gone in [k for k in self.states if k not in {tr.id for tr in self.tracker.tracks}]:
            st = self.states.pop(gone)
            for zid, m in st.zones.items():
                if m.alert:  # keep it open for a while: the same person may be re-tracked
                    self._orphans.append((m.alert, m.alert["_last_box"], t, zid))
        for o in [o for o in self._orphans if t - o[2] > self.orphan_s]:
            self._orphans.remove(o)
            events.append(self._close(o[0], "person lost", t_end=o[2]))
        self._log(events)
        return events

    def _log(self, events):
        for e in events:
            with open(self.events_path, "a") as f:
                f.write(json.dumps(e) + "\n")
            with self._recent_lock:
                self.seq += 1
                self.recent.append((self.seq, e))

    def events_after(self, seq):
        with self._recent_lock:
            return [dict(e, seq=s) for s, e in self.recent if s > seq]

    def _merge_people(self, persons):
        """Union of person boxes from several models; drop near-duplicates (keep higher score)."""
        persons = sorted(persons, key=lambda d: -d.score)
        kept = []
        for d in persons:
            if not kept or iou_matrix([d.box], [k.box for k in kept]).max() < 0.6:
                kept.append(d)
        return kept

    @staticmethod
    def _observe(pbox, evidence):
        mine = [d for d in evidence if _in_head(pbox, d.box)]
        hel = max((d.score for d in mine if d.label == "helmet"), default=0)
        no = max((d.score for d in mine if d.label == "no-helmet"), default=0)
        if hel and hel >= no:
            return "helmet"
        if no or any(d.label == "head" for d in mine):
            return "no_helmet"
        return None

    def _crowd_events(self, frame, z):
        c = self.crowd.setdefault(z.id, {"event": None, "over": 0, "under": 0})
        if z.crowd_limit is None:
            return []
        n = self.counts.get(z.id, 0)
        if n > z.crowd_limit:
            c["over"], c["under"] = c["over"] + 1, 0
        else:
            c["under"], c["over"] = c["under"] + 1, 0
        out = []
        if c["event"] is None and c["over"] >= self.fps:  # > limit for 1 s
            c["event"] = self._open("crowd_in_zone", frame, z, count=n, limit=z.crowd_limit, peak=n)
            out.append(self._public(c["event"]))
        elif c["event"] is not None:
            c["event"]["peak"] = max(c["event"]["peak"], n)
            if c["under"] >= 2 * self.fps:  # back under the limit for 2 s
                out.append(self._close(c["event"], "crowd dispersed", peak=c["event"]["peak"]))
                c["event"] = None
        return out

    def _helmet_events(self, frame, alive, z):
        out = []
        for tr in alive:
            st = self.states[tr.id]
            m = st.zones[z.id]
            no, yes = st.ratios()
            if m.alert is None and z.no_helmet and m.inside and no >= 0.6 and self.t >= m.quiet_until:
                orphan = self._near_orphan(tr.box, z.id)
                if orphan is not None:  # same person, new track id: continue the open event
                    m.alert = orphan
                    orphan.setdefault("track_ids", [orphan["track_id"]]).append(tr.id)
                else:
                    foot = [round(float((tr.box[0] + tr.box[2]) / 2)), round(float(tr.box[3]))]
                    m.alert = self._open("no_helmet_in_zone", frame, z, track_id=tr.id,
                                         box=[round(float(v)) for v in tr.box], foot=foot, highlight=tr.box)
                    out.append(self._public(m.alert))
            elif m.alert is not None and (not m.inside or yes >= 0.8):
                out.append(self._close(m.alert, "left zone" if not m.inside else "helmet on"))
                if m.inside:  # helmet on: ambiguous hats flip back and forth, so stay quiet a while
                    m.quiet_until = self.t + self.realert_s
                m.alert = None
            if m.alert is not None:
                m.alert["_last_box"] = tr.box.copy()
        return out

    def _near_orphan(self, box, zone_id):
        w = box[2] - box[0]
        fx, fy = (box[0] + box[2]) / 2, box[3]
        for o in self._orphans:
            ob = o[1]
            if o[3] == zone_id and abs((ob[0] + ob[2]) / 2 - fx) <= 1.5 * w and abs(ob[3] - fy) <= 1.5 * w:
                self._orphans.remove(o)
                return o[0]
        return None

    @staticmethod
    def _public(ev):
        return {k: v for k, v in ev.items() if not k.startswith("_")}

    def _close_open(self, reason):
        out = []
        for c in self.crowd.values():
            if c["event"] is not None:
                out.append(self._close(c["event"], reason, peak=c["event"]["peak"]))
        self.crowd = {}
        for st in self.states.values():
            for m in st.zones.values():
                if m.alert is not None:
                    out.append(self._close(m.alert, reason))
                    m.alert = None
        out += [self._close(o[0], "person lost", t_end=o[2]) for o in self._orphans]
        self._orphans = []
        return out

    def close_all(self, reason="stream ended"):
        """Close every open event (call at the end of a run); returns the end events."""
        out = self._close_open(reason)
        self._log(out)
        return out

    def _open(self, kind, frame, zone, highlight=None, **fields):
        self._n_events += 1
        eid = f"{kind}-{self.run_id}-{self._n_events:04d}"
        snap = os.path.join(self.snap_dir, f"{eid}.jpg")
        img = self.render(frame)
        crop_path = None
        if highlight is not None:
            x1, y1, x2, y2 = map(int, highlight)
            cv2.rectangle(img, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), RED, 4)
            h, w = frame.shape[:2]
            pad = int(0.3 * (y2 - y1))
            crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
            if crop.size:
                crop_path = snap.replace(".jpg", "_crop.jpg")
                cv2.imwrite(crop_path, crop)
        cv2.imwrite(snap, img)
        ev = {"type": kind, "state": "start", "event_id": eid, "zone_id": zone.id, "zone": zone.name,
              "t": round(self.t, 2), "time": _now(), "snapshot": snap,
              **fields}
        if crop_path:
            ev["snapshot_crop"] = crop_path
        return ev

    def _close(self, ev, reason, t_end=None, **fields):
        t_end = self.t if t_end is None else t_end
        return {"type": ev["type"], "state": "end", "event_id": ev["event_id"], "zone_id": ev["zone_id"],
                "zone": ev["zone"], "t": round(t_end, 2), "time": _now(),
                "reason": reason, "duration_s": round(t_end - ev["t"], 2),
                **{k: ev[k] for k in ("track_id", "track_ids") if k in ev}, **fields}

    # ---------- drawing ----------
    def render(self, frame):
        out = frame.copy()
        if self.zones:
            tint = out.copy()
            for z in self.zones:
                cv2.fillPoly(tint, [z.points], z.color)
            crowd_on = any(c["event"] for c in self.crowd.values())
            out = cv2.addWeighted(tint, 0.25 if crowd_on else 0.15, out, 0.75 if crowd_on else 0.85, 0)
        bars = []
        for z in self.zones:
            if self.crowd.get(z.id, {}).get("event") is not None:
                bars.append(f"CROWD ALERT: {self.counts.get(z.id, 0)} people in {z.name} (limit {z.crowd_limit})")
        for z in self.zones:
            ids = [tr.id for tr in self.visible
                   if self.states.get(tr.id) and (m := self.states[tr.id].zones.get(z.id)) and m.alert]
            if ids:
                bars.append(f"NO-HELMET ALERT in {z.name}: " + " ".join(f"#{i}" for i in ids))

        for z in self.zones:
            alarm = self.crowd.get(z.id, {}).get("event") is not None
            cv2.polylines(out, [z.points], True, RED if alarm else z.color, 5 if alarm else 3)
            x0, y0 = z.points.min(0)
            limit = "" if z.crowd_limit is None else f"/{z.crowd_limit}"
            # keep the zone tag below the alert banners
            _label(out, f"{z.name}  inside: {self.counts.get(z.id, 0)}{limit}",
                   (int(x0) + 10, max(int(y0) + 34, len(bars) * 42 + 34)), RED if alarm else z.color, 0.8)

        for tr in self.visible:
            st = self.states.get(tr.id)
            if st is None:
                continue
            state = st.helmet()
            color = {"helmet": GREEN, "no_helmet": RED}.get(state, AMBER)
            x1, y1, x2, y2 = map(int, tr.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 4 if st.alerting() else 2)
            txt = f"#{tr.id} " + {"helmet": "helmet", "no_helmet": "NO HELMET"}.get(state, "?")
            _label(out, txt, (x1, y1 - 4), color, 0.55)

        for i, txt in enumerate(bars):
            cv2.rectangle(out, (0, i * 42), (out.shape[1], i * 42 + 40), RED, -1)
            cv2.putText(out, txt, (14, i * 42 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)
        foot = f"t={self.t:5.1f}s   people: {len(self.visible)}   in zones: {self.in_zone_count}"
        cv2.putText(out, foot, (12, out.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        return out


def _now():
    """Device wall-clock time with its UTC offset, e.g. 2026-12-23T00:03:00+05:30."""
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _label(img, txt, org, color, scale):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = max(0, org[0]), max(th + 6, org[1])
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 2), color, -1)
    cv2.putText(img, txt, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
