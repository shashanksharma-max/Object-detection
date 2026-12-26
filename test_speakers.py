"""Tests for finding and choosing the speaker. Plays nothing: made-up sound cards only.

  .venv/bin/python test_speakers.py        # expect: RESULT: PASS
"""
import os
import tempfile

from speakers import choose, list_alsa, parse_pulse, player_command

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    cond or FAILS.append(name)


def sink(name, label, bus="pci", port="analog-output-speaker", avail="availability unknown", vol=40000, **kw):
    return {"name": name, "description": label, "mute": False, "volume": {"mono": {"value": vol}}, "active_port": port,
            "ports": [{"name": port, "type": "", "availability": avail}], "properties": {"device.bus": bus}, **kw}


BUILTIN = sink("alsa_output.pci-0000_00_1f.3.analog-stereo", "Built-in Audio Analog Stereo")
USB = sink("alsa_output.usb-Jabra_510-00.analog-stereo", "Jabra Speak 510", bus="usb", port="analog-output")
HDMI = sink("alsa_output.pci-0000_01_00.1.hdmi-stereo", "HDA NVidia Digital Stereo (HDMI)", port="hdmi-output-0", avail="available")
HDMI_OFF = sink("alsa_output.pci-0000_01_00.1.hdmi-stereo", "HDA NVidia (HDMI)", port="hdmi-output-0", avail="not available")
BT = sink("bluez_sink.00_11.a2dp_sink", "Earbuds", bus="bluetooth", port="headset-output", avail="available")
NULL = sink("auto_null", "Dummy Output", bus=None)


def pick(sinks, wanted=None, default=""):
    s = choose(parse_pulse(sinks, default), wanted)
    return s and s.label


check("USB before built-in and HDMI, whatever the default is", pick([HDMI, BUILTIN, USB], default=HDMI["name"]) == "Jabra Speak 510")
check("built-in before HDMI", pick([HDMI, BUILTIN]) == "Built-in Audio Analog Stereo")
check("HDMI with a screen when there is nothing else", pick([HDMI, BT]) == HDMI["description"])
check("HDMI without a screen is not used", pick([HDMI_OFF]) is None)
check("Bluetooth is never chosen by itself, even as the default", pick([BT], default=BT["name"]) is None)
check("Bluetooth is used when named", pick([BUILTIN, BT], "earbuds") == "Earbuds")
check("a named speaker wins over the order", pick([USB, BUILTIN], "built-in") == "Built-in Audio Analog Stereo")
check("a named speaker that is missing: the best other one", pick([BUILTIN], "jabra") == "Built-in Audio Analog Stereo")
check("'Dummy Output' is not a speaker", pick([NULL]) is None)
check("no speakers at all", pick([]) is None and pick([], "jabra") is None)
other = dict(USB, name="alsa_output.usb-Other", description="Other USB")
check("two USB speakers: the system default one", pick([USB, other], default=other["name"]) == "Other USB")
check("volume 0 and mute are noticed", [s.muted for s in parse_pulse([BUILTIN, dict(BUILTIN, mute=True), sink("x", "X", vol=0)])] == [False, True, True])

d = tempfile.mkdtemp()
open(f"{d}/cards", "w").write(" 0 [NVidia         ]: HDA-Intel - HDA NVidia\n                      HDA NVidia at 0x76 irq 17\n"
                              " 1 [PCH            ]: HDA-Intel - HDA Intel PCH\n                      HDA Intel PCH at 0x62\n"
                              " 2 [Device         ]: USB-Audio - USB Audio Device\n                      Generic USB\n")
open(f"{d}/pcm", "w").write("00-03: HDMI 0 : HDMI 0 : playback 1\n01-00: ALC256 Analog : ALC256 Analog : playback 1 : capture 1\n"
                            "01-02: Mic : Mic : capture 1\n02-00: USB Audio : USB Audio : playback 1 : capture 1\n")
os.makedirs(f"{d}/card2")
open(f"{d}/card2/usbid", "w").write("0d8c:0014\n")
a = list_alsa(d)
check("no sound server: cards found, microphones left out", [s.kind for s in a] == ["hdmi", "wired", "usb"])
check("no sound server: USB first, by card name not number", choose(a).name == "plughw:CARD=Device,DEV=0")
check("no sound server: built-in without USB, never the silent HDMI", choose(a[:2]).name == "plughw:CARD=PCH,DEV=0" and choose(a[:1]) is None)
check("no sound cards folder", list_alsa(d + "/none") == [])

p = parse_pulse([USB])[0]
check("ffplay is sent to the chosen speaker", player_command("ffplay", p, "a.mp3")[1] == {"SDL_AUDIODRIVER": "pulseaudio", "PULSE_SINK": USB["name"]})
check("ffplay without a sound server", player_command("ffplay", a[2], "a.mp3")[1] == {"SDL_AUDIODRIVER": "alsa", "AUDIODEV": a[2].name})
check("mpg123 is sent to the chosen speaker", player_command("mpg123", p, "a.mp3")[0][2:6] == ["-o", "pulse", "-a", USB["name"]])
check("gst-play is sent to the chosen speaker", f'--audiosink=pulsesink device="{USB["name"]}"' in player_command("gst-play-1.0", p, "a.mp3")[0])

print("RESULT:", "PASS" if not FAILS else f"FAIL {FAILS}")
raise SystemExit(1 if FAILS else 0)
