#!/usr/bin/env bash
# Run ON THE BOARD (no sudo needed). Creates ~/yolo-model/.venv with numpy, opencv and the
# LiteRT (TFLite) runtime, then checks the camera plugin and the Qualcomm QNN NPU delegate.
#
#   cd ~/yolo-model && bash setup_board.sh
#
# If the board has no internet, run ./deploy.sh --wheels on the laptop first; this script
# then installs from ~/yolo-model/wheels instead of PyPI.
set -u
cd "$(dirname "$0")"
VENV=.venv
PKGS="numpy<2.3 opencv-python-headless ai-edge-litert scipy"

echo "== python: $(python3 --version 2>&1)  arch: $(uname -m)"

if [ ! -x "$VENV/bin/python" ]; then
  # --system-site-packages reuses any numpy/opencv already installed system-wide
  if ! python3 -m venv --system-site-packages "$VENV" 2>/dev/null; then
    echo "[warn] python3-venv unavailable; bootstrapping with virtualenv in user space"
    python3 -m pip install --user -q virtualenv 2>/dev/null \
      || { curl -sSL https://bootstrap.pypa.io/virtualenv.pyz -o /tmp/virtualenv.pyz && python3 /tmp/virtualenv.pyz --system-site-packages "$VENV"; }
    [ -x "$VENV/bin/python" ] || python3 -m virtualenv --system-site-packages "$VENV"
  fi
fi
PY="$VENV/bin/python"
[ -x "$PY" ] || { echo "[error] could not create a virtualenv"; exit 1; }

if [ -d wheels ] && ls wheels/*.whl >/dev/null 2>&1; then
  echo "== installing from local wheels/"
  "$PY" -m pip install -q --no-index --find-links wheels $PKGS
else
  echo "== installing from PyPI"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q $PKGS
fi

echo "== python packages"
"$PY" - <<'EOF'
import numpy, cv2
from ai_edge_litert.interpreter import Interpreter
print("  numpy", numpy.__version__, "| opencv", cv2.__version__, "| litert OK")
EOF

echo "== camera plugin"
gst-inspect-1.0 qtiqmmfsrc >/dev/null 2>&1 && echo "  OK   qtiqmmfsrc" || echo "  MISSING qtiqmmfsrc"
gst-inspect-1.0 videoconvert >/dev/null 2>&1 && echo "  OK   videoconvert" || echo "  MISSING videoconvert"

gst-inspect-1.0 shmsrc >/dev/null 2>&1 && echo "  OK   shmsrc (frames shared by the sender program)" \
  || echo "  MISSING shmsrc (package gstreamer1.0-plugins-bad): only --source camera will work"

echo "== QNN TFLite delegate (Hexagon NPU)"
DLG=$(ls /usr/lib/libQnnTFLiteDelegate.so /usr/lib/aarch64-linux-gnu/libQnnTFLiteDelegate.so \
          /usr/lib/qnn/libQnnTFLiteDelegate.so 2>/dev/null | head -1)
if [ -z "$DLG" ]; then
  DLG=$(find /usr /opt -name 'libQnnTFLiteDelegate.so' 2>/dev/null | head -1)
fi
if [ -n "$DLG" ]; then
  echo "  found: $DLG"
  ls "$(dirname "$DLG")"/libQnnHtp*.so 2>/dev/null | head -3 | sed 's/^/  /'
else
  echo "  NOT FOUND - inference will fall back to CPU"
fi

echo "== speed of each model (NPU in FP16 if available, else CPU)"
for m in models/sh17/yolo9s_float32 models/sh17/yolo9s_1280_float32 \
         models/ppe26s/yolo26s_ppe_float32 models/ppe26s/yolo26s_ppe_1280_float32; do
  echo "-- $m"
  "$PY" run_images.py samples/bus.jpg --model "$m.tflite" --npu ${DLG:+--delegate "$DLG"} \
      --qnn-opt htp_precision=1 --bench 20 2>&1 | grep -vE "^INFO: Created" | tail -6
done
