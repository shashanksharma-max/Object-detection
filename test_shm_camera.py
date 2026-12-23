"""Tests for the shared-memory camera input against a real shmsink sender. Run: .venv/bin/python test_shm_camera.py
Needs GStreamer's shm plugin (gstreamer1.0-plugins-bad); does not touch the camera or any model."""
import os, re, signal, subprocess, tempfile, threading, time
from run_camera import SharedCamera

if subprocess.run(["gst-inspect-1.0", "shmsink"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
    raise SystemExit("SKIP: GStreamer has no shm plugin here")
W, H, FPS = 1920, 1080, 15
SOCK = os.path.join(tempfile.mkdtemp(), "csi_0")
FAILS = []
def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name, info); cond or FAILS.append(name)
def sender(color="0xffff0000", w=W, h=H, extra=""):
    if os.path.exists(SOCK): os.unlink(SOCK)
    return subprocess.Popen(
        (f"gst-launch-1.0 -v videotestsrc is-live=true pattern=solid-color foreground-color={color} ! "
         f"video/x-raw,format=NV12,width={w},height={h},framerate={FPS}/1 ! identity name=count silent=false ! "
         f"shmsink socket-path={SOCK} shm-size=40000000 wait-for-connection=false sync=false").split(),
        stdout=open(SOCK + ".log", "w"), stderr=subprocess.DEVNULL)
def sent():
    return len(re.findall(r"last-message = chain", open(SOCK + ".log").read()))
def kill(p):
    p.kill(); p.wait()

stop, states = False, []
cam = SharedCamera(SOCK, W, H, FPS, should_stop=lambda: stop, on_state=states.append)
procs = []
threading.Timer(1.5, lambda: procs.append(sender())).start()
t = time.time(); f = cam.read()
check("waits for a sender that starts later", f is not None and time.time() - t > 1.4 and states == [False, True], states)
check("full frame, right colour (red, BGR)", f.shape == (H, W, 3) and f[5, 5, 2] > 240 and f[-5, -5, 0] < 15, f[5, 5])

t = time.time(); n = 0
while time.time() - t < 3: cam.read(); n += 1
check("keeps up with the sender", 12 <= n / 3 <= 18, f"{n / 3:.1f} fps")

a, t = sent(), time.time()
for _ in range(5): cam.read(); time.sleep(0.8)
rate = (sent() - a) / (time.time() - t)
check("a slow reader does not slow the sender", rate > 13, f"sender at {rate:.1f} fps")

kill(procs[0]); procs.append(sender("0xff0000ff"))
t = time.time()
while (f := cam.read())[5, 5, 0] < 200 and time.time() - t < 15: pass
check("reconnects after the sender restarts", f[5, 5, 0] > 240 and states[-2:] == [False, True], f[5, 5])

procs[1].send_signal(signal.SIGSTOP); threading.Timer(1.5, lambda: globals().update(stop=True)).start()
t = time.time()
while cam.read() is not None: pass
check("stops promptly while the sender is frozen", time.time() - t < 3, f"{time.time() - t:.1f} s")
cam.close(); procs[1].send_signal(signal.SIGCONT); kill(procs[1])

stop, early = False, []
procs.append(sender()); time.sleep(1)
cam2 = SharedCamera(SOCK, W, H, FPS, should_stop=lambda: False, on_state=early.append)
cam2.read(); cam2.read(); cam2.close(); kill(procs[2])
check("reports live when the sender was already running", early == [True], early)

procs.append(sender(h=1088)); time.sleep(1)  # what the board's camera buffers look like
cam3 = SharedCamera(SOCK, W, H, FPS, should_stop=lambda: False)
f = cam3.read(); cam3.close(); kill(procs[3])
check("cuts off the padding rows (1088 -> 1080)", f.shape == (H, W, 3) and f[-1, -1, 2] > 240, f.shape)

procs.append(sender(w=1280, h=720)); time.sleep(1)
check("wrong size is reported, not shown garbled", "1382400 bytes" in (cam._problem() or ""), cam._problem())
kill(procs[4])
print("RESULT:", "PASS" if not FAILS else f"FAIL {FAILS}")
raise SystemExit(1 if FAILS else 0)
