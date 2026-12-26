"""Finds the speakers of this machine and picks the one for the alert sound.

Order: the one asked for by name, a USB speaker, the built-in / wired output, HDMI with a screen
connected. Bluetooth is only used when asked for by name (it may be somebody's earbuds).

  python3 speakers.py [NAME]     # list what is found and what would be used; plays nothing
"""
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass

ORDER = ("usb", "wired", "hdmi")  # kinds that may be chosen automatically, best first


@dataclass
class Speaker:
    name: str              # what the player needs: PulseAudio/PipeWire sink or ALSA device
    label: str             # for people
    kind: str              # usb | wired | hdmi | bluetooth
    api: str               # pulse | alsa
    usable: bool = True    # False: nothing is plugged in there, or it can't be told
    default: bool = False  # the system's default output
    muted: bool = False    # muted or volume 0 in the system settings


def parse_pulse(sinks, default=""):
    """`pactl -f json list sinks` -> speakers (PulseAudio, and PipeWire through its PulseAudio interface)."""
    out = []
    for s in sinks:
        p, name = s.get("properties") or {}, s["name"]
        if p.get("device.class") == "abstract" or name == "auto_null":
            continue  # 'Dummy Output' and other outputs without hardware
        port = next((x for x in s.get("ports") or [] if x.get("name") == s.get("active_port")), {})
        where = f"{name} {port.get('name', '')} {port.get('type', '')}".lower()
        if p.get("device.bus") == "bluetooth" or name.startswith("bluez"):
            kind = "bluetooth"
        elif "hdmi" in where or "displayport" in where:
            kind = "hdmi"
        elif p.get("device.bus") == "usb" or ".usb-" in name:
            kind = "usb"
        else:
            kind = "wired"
        volume = [v.get("value", 1) for v in (s.get("volume") or {}).values()]
        out.append(Speaker(name, s.get("description") or name, kind, "pulse",
                           usable=port.get("availability") != "not available", default=name == default,
                           muted=bool(s.get("mute")) or (bool(volume) and max(volume) == 0)))
    return out


def list_pulse():
    env = {**os.environ, "LC_ALL": "C.UTF-8"}

    def pactl(*args):  # short timeout: this runs between two video frames (normally ~10 ms)
        return subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=1, env=env, check=True).stdout
    try:
        info = re.search(r"^Default Sink: (.+)$", pactl("info"), re.M)
        return parse_pulse(json.loads(pactl("-f", "json", "list", "sinks")), info.group(1) if info else "")
    except (OSError, subprocess.SubprocessError, ValueError):
        return []  # no sound server, or it doesn't answer


def list_alsa(root="/proc/asound"):
    """Sound cards straight from the kernel, for devices without a sound server."""
    try:
        cards = re.findall(r"^ *(\d+) \[(\S+) *\]: .*? - (.+)$", open(f"{root}/cards").read(), re.M)
        pcms = open(f"{root}/pcm").read().splitlines()
    except OSError:
        return []
    cards, out = {int(n): (cid, title) for n, cid, title in cards}, []
    for line in pcms:
        m = re.match(r"(\d+)-(\d+): (.*)", line)
        if not m or "playback" not in line or int(m[1]) not in cards:
            continue
        card, dev = int(m[1]), int(m[2])
        cid, title = cards[card]
        text = f"{title} {m[3]}".lower()
        kind = ("hdmi" if re.search(r"hdmi|display ?port", text) else
                "usb" if os.path.exists(f"{root}/card{card}/usbid") else "wired")
        # by card name, not number: numbers change between restarts
        out.append(Speaker(f"plughw:CARD={cid},DEV={dev}", f"{title}, {m[3].split(':')[0].strip()}", kind, "alsa",
                           usable=kind != "hdmi"))  # whether a screen is connected can't be told reliably here
    return out


def discover():
    return list_pulse() or list_alsa()


def choose(speakers, wanted=None):
    """Best speaker, or None. wanted: part of a name or label; if it isn't there, the best other one is used."""
    if wanted:
        w = wanted.lower()
        hits = [s for s in speakers if w in s.label.lower() or w in s.name.lower()]
        if hits:
            return max(hits, key=lambda s: (s.usable, s.default))
    auto = [s for s in speakers if s.usable and s.kind in ORDER]
    return min(auto, key=lambda s: (ORDER.index(s.kind), not s.default), default=None)


def player_command(player, speaker, sound):
    """(command, extra environment) that makes `player` play `sound` on `speaker`."""
    if player == "ffplay":
        cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", sound]
        if speaker.api == "pulse":
            return cmd, {"SDL_AUDIODRIVER": "pulseaudio", "PULSE_SINK": speaker.name}
        return cmd, {"SDL_AUDIODRIVER": "alsa", "AUDIODEV": speaker.name}
    if player == "mpg123":
        return ["mpg123", "-q", "-o", speaker.api, "-a", speaker.name, sound], {}
    return ["gst-play-1.0", "--no-interactive", "-q",
            f"--audiosink={speaker.api}sink device=\"{speaker.name}\"", sound], {}


if __name__ == "__main__":
    found, name = discover(), " ".join(sys.argv[1:]) or None
    best = choose(found, name)
    for s in found:
        print(f"{'->' if s is best else '  '} {s.kind:9} {s.label}  [{s.name}]"
              + ("" if s.usable else "  (nothing connected, or unknown)") + ("  MUTED or volume 0" if s.muted else "")
              + ("  (system default)" if s.default else ""))
    if name and best and name.lower() not in f"{best.label} {best.name}".lower():
        print(f"'{name}' not found")
    print(f"alert sound would play on: {best.label}" if best else "no speaker found")
