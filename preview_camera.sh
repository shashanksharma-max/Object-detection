#!/usr/bin/env bash
# Live camera preview on the monitor attached to the IQ-8275 board. No model, no sudo.
# Can be started from an SSH session: it finds the desktop session on the monitor and
# draws into it (Wayland or X11). Without a desktop, it draws straight to the screen (KMS).
#
#   bash preview_camera.sh                    # camera 0, 1280x720@30, auto-detect display
#   bash preview_camera.sh -c 1 -r 1920x1080  # other camera / resolution
#   bash preview_camera.sh -f                 # show live fps in the corner
#   bash preview_camera.sh -s x11             # force a sink: wayland | x11 | kms
#   bash preview_camera.sh -n                 # dry run: print the pipeline only
#   bash preview_camera.sh -t 30              # stop after 30 s (otherwise Ctrl+C)
# Stop with Ctrl+C: the camera is released cleanly.
set -u

CAM=0; RES=1280x720; FPS=30; SINK=auto; SHOW_FPS=0; DRY=0; SECS=0; GBM=0
usage() { sed -n '2,13p' "$0"; exit 1; }
while getopts "c:r:p:s:t:fngh" o; do
  case $o in
    c) CAM=$OPTARG ;; r) RES=$OPTARG ;; p) FPS=$OPTARG ;; s) SINK=$OPTARG ;;
    t) SECS=$OPTARG ;; f) SHOW_FPS=1 ;; n) DRY=1 ;; g) GBM=1 ;; *) usage ;;
  esac
done
W=${RES%x*}; H=${RES#*x}

# ---- find the display -------------------------------------------------------------
detect_wayland() {
  for d in "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" /run/user/*; do
    for s in "$d"/wayland-[0-9]; do
      [ -S "$s" ] && [ -w "$s" ] && { export XDG_RUNTIME_DIR="$d" WAYLAND_DISPLAY="$(basename "$s")"; return 0; }
    done
  done
  return 1
}
detect_x11() {
  for n in ${DISPLAY#:} 0 1; do
    [ -S "/tmp/.X11-unix/X$n" ] || continue
    export DISPLAY=":$n"
    [ -z "${XAUTHORITY:-}" ] && [ -f "$HOME/.Xauthority" ] && export XAUTHORITY="$HOME/.Xauthority"
    return 0
  done
  return 1
}

if [ "$SINK" = auto ]; then
  if detect_wayland; then SINK=wayland
  elif detect_x11; then SINK=x11
  else SINK=kms; fi
else
  case $SINK in wayland) detect_wayland || echo "[warn] no writable wayland socket found";;
                x11) detect_x11 || echo "[warn] no X display found";; esac
fi

case $SINK in
  # waylandsink takes NV12 directly (no CPU conversion) on Qualcomm compositors
  wayland) CONV="";                                   VSINK="waylandsink fullscreen=true sync=false" ;;
  x11)     CONV="videoconvert ! ";                    VSINK="xvimagesink sync=false" ;;
  kms)     CONV="videoconvert ! video/x-raw,format=BGRx ! "; VSINK="kmssink sync=false" ;;
  *) echo "unknown sink $SINK"; exit 1 ;;
esac
[ "$SINK" = x11 ] && ! gst-inspect-1.0 xvimagesink >/dev/null 2>&1 && VSINK="ximagesink sync=false"
[ "$SHOW_FPS" = 1 ] && { CONV="videoconvert ! "; VSINK="fpsdisplaysink sync=false text-overlay=true video-sink=${VSINK%% *}"; }

MEM=""; [ "$GBM" = 1 ] && MEM="(memory:GBM)"
PIPE="qtiqmmfsrc name=camsrc camera=$CAM ! video/x-raw$MEM,format=NV12,width=$W,height=$H,framerate=$FPS/1 ! queue max-size-buffers=2 leaky=downstream ! ${CONV}${VSINK}"

echo "camera $CAM  ${W}x${H}@${FPS}  sink: $SINK  ${WAYLAND_DISPLAY:+(WAYLAND_DISPLAY=$WAYLAND_DISPLAY XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR)}${DISPLAY:+(DISPLAY=$DISPLAY)}"
echo "gst-launch-1.0 -e $PIPE"
[ "$DRY" = 1 ] && exit 0

mesg n 2>/dev/null   # silence the journald broadcast spam in this terminal
if [ "$SECS" != 0 ]; then
  timeout -s INT "$SECS" gst-launch-1.0 -e $PIPE
else
  gst-launch-1.0 -e $PIPE
fi
rc=$?
if [ $rc -ne 0 ] && [ $rc -ne 124 ]; then
  echo
  echo "preview failed (exit $rc). Things to try:"
  echo "  bash $0 -g                 # GBM caps (some IM SDK versions need them)"
  echo "  bash $0 -s x11 | -s kms    # another display path"
  echo "  loginctl list-sessions; ls -l /run/user/*/wayland-* /tmp/.X11-unix/   # who owns the monitor"
fi
