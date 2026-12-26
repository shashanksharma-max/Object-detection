"""Plays an alert sound on this machine's speaker while a safety alert is open.

update() is called once per video frame and never blocks: the sound runs in its own player
process. One sound at a time, repeated every `every` seconds until no alert is open.
The speaker is looked up again before every sound (speakers.py), so it can be swapped while running.
"""
import datetime as dt
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

from speakers import choose, discover, player_command

PLAYERS = ("ffplay", "mpg123", "gst-play-1.0")
# ffplay and gst-play exit with 0 even when they can't open the speaker; only their messages tell
OPEN_FAILED = re.compile(rb"audio open failed|^ERROR ", re.M)


def find_player():
    """First installed command-line player that handles MP3, or None."""
    return next((p for p in PLAYERS if shutil.which(p)), None)


class Siren:
    def __init__(self, sound, enabled, every=10.0, max_s=30.0, wanted=None, find=discover,
                 command=None):
        """sound: audio file. enabled: function returning the on/off switch. wanted: speaker name (part of it is
        enough). find: lists the speakers. command: replaces the player (tests), gets the file last."""
        self.sound, self.enabled, self.every, self.max_s = sound, enabled, every, max_s
        self.wanted, self.find, self.command = wanted, find, command
        self.player = command[0] if command else find_player()
        self._lock = threading.RLock()  # the API thread reads state()
        self._proc, self._started = None, None
        self._speaker, self._warned = None, False
        self._messages, self._before = None, None  # the player's error output; last_played before this sound
        self._plays, self._alerts, self._last, self._error = 0, [], None, None

    def update(self, alerts, now=None):
        """alerts: the alerts open right now, [{"type", "zone"}, ...]."""
        now = time.time() if now is None else now
        with self._lock:
            self._reap()
            if not self.enabled():
                self._stop()
                self._started = None  # switched back on during an alert: play at once
                return
            if self._proc is not None:
                if now - self._started > self.max_s:
                    self._stop()
                    self._error = f"player did not finish within {self.max_s:g} s"
                return
            if alerts and (self._started is None or now - self._started >= self.every):
                self._play(alerts, now)

    def _play(self, alerts, now):
        self._started = now  # also after a failure, so it is retried every `every` seconds, not every frame
        if not os.path.isfile(self.sound):
            return self._fail(f"sound file not found: {self.sound}")
        if not self.player:
            return self._fail("no MP3 player installed (ffplay, mpg123 or gst-play-1.0)")
        if self.look() is None:
            return self._fail("no speaker found")
        cmd, env = ((self.command + [self.sound], {}) if self.command else
                    player_command(self.player, self._speaker, self.sound))
        self._messages = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=self._messages, env={**os.environ, **env})
        except OSError as e:
            return self._fail(f"cannot start {self.player}: {e}")
        self._plays, self._alerts, self._error = self._plays + 1, list(alerts), None
        self._before, self._last = self._last, dt.datetime.now().astimezone().isoformat(timespec="seconds")
        print(f"[speaker] playing {os.path.basename(self.sound)} on {self._speaker.label}"
              + (" (MUTED or volume 0 in the system settings)" if self._speaker.muted else "") + ": "
              + ", ".join(f"{a['type']} ({a['zone']})" for a in alerts), flush=True)

    def look(self):
        """Find the speaker to use now; returns it (speakers.Speaker) or None."""
        with self._lock:
            self._speaker = s = choose(self.find(), self.wanted)
            missing = bool(self.wanted and s and self.wanted.lower() not in f"{s.label} {s.name}".lower())
            if missing and not self._warned:
                print(f"[speaker] '{self.wanted}' not found, using {s.label}", flush=True)
            self._warned = missing
            return s

    def _fail(self, msg):
        self._error = msg
        print(f"[speaker] {msg}", flush=True)

    def _reap(self):
        if self._proc is not None and self._proc.poll() is not None:
            code, self._proc = self._proc.returncode, None
            self._messages.seek(0)
            unopened = OPEN_FAILED.search(self._messages.read())
            if code or unopened:
                self._plays, self._last = self._plays - 1, self._before  # it made no sound
                self._fail(f"could not open {self._speaker.label}" if unopened else
                           f"{self.player} failed on {self._speaker.label} (exit code {code})")

    def _stop(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def state(self):
        """For the status API: what the speaker is doing now and what it played last."""
        with self._lock:
            self._reap()
            s = self._speaker
            return {"enabled": bool(self.enabled()), "playing": self._proc is not None, "alerts": list(self._alerts),
                    "plays": self._plays, "last_played": self._last, "error": self._error,
                    "output": {"label": s.label, "name": s.name, "kind": s.kind, "muted": s.muted} if s else None}

    def close(self):
        with self._lock:
            self._stop()
