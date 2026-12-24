"""Plays an alert sound on this machine's speaker while a safety alert is open.

update() is called once per video frame and never blocks: the sound runs in its own player
process. One sound at a time, repeated every `every` seconds until no alert is open.
"""
import datetime as dt
import os
import shutil
import subprocess
import threading
import time

PLAYERS = (["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"],
           ["mpg123", "-q"],
           ["gst-play-1.0", "--no-interactive", "-q"])


def find_player():
    """First installed command-line player that handles MP3, or None."""
    return next((cmd for cmd in PLAYERS if shutil.which(cmd[0])), None)


class Siren:
    def __init__(self, sound, enabled, every=10.0, max_s=30.0, command=None):
        """sound: audio file. enabled: function returning the on/off switch. command: player, gets the file last."""
        self.sound, self.enabled, self.every, self.max_s = sound, enabled, every, max_s
        self.command = command or find_player()
        self._lock = threading.RLock()  # the API thread reads state()
        self._proc, self._started = None, None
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
        if not self.command:
            return self._fail("no MP3 player installed (ffplay, mpg123 or gst-play-1.0)")
        try:
            self._proc = subprocess.Popen(self.command + [self.sound], stdin=subprocess.DEVNULL,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            return self._fail(f"cannot start {self.command[0]}: {e}")
        self._plays, self._alerts, self._error = self._plays + 1, list(alerts), None
        self._last = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        print(f"[speaker] playing {os.path.basename(self.sound)}: "
              + ", ".join(f"{a['type']} ({a['zone']})" for a in alerts), flush=True)

    def _fail(self, msg):
        self._error = msg
        print(f"[speaker] {msg}", flush=True)

    def _reap(self):
        if self._proc is not None and self._proc.poll() is not None:
            code, self._proc = self._proc.returncode, None
            if code:
                self._fail(f"{self.command[0]} failed (exit code {code})")

    def _stop(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def state(self):
        """For the status API: what the speaker is doing now and what it played last."""
        with self._lock:
            self._reap()
            return {"enabled": bool(self.enabled()), "playing": self._proc is not None, "alerts": list(self._alerts),
                    "plays": self._plays, "last_played": self._last, "error": self._error}

    def close(self):
        with self._lock:
            self._stop()
