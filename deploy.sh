#!/usr/bin/env bash
# Run ON THE LAPTOP. Copies the code + the SH17 and helmet models to the board at ~/yolo-model.
#
#   ./deploy.sh                 # code + tests + both models at 640 and 1280 px + sample images
#   ./deploy.sh --wheels        # also ship aarch64 Python wheels (board without internet)
#   ./deploy.sh --pull          # fetch outputs/ back from the board into outputs/board/
#
# Uses the ssh alias from ~/.ssh/config (key auth). Override with HOST=other-alias ./deploy.sh
set -euo pipefail
cd "$(dirname "$0")"
HOST=${HOST:-ananant-board}
REMOTE=yolo-model

if [ "${1:-}" = "--pull" ]; then
  mkdir -p outputs/board
  ssh "$HOST" "cd ~/$REMOTE && tar czf - outputs" | tar xzf - -C outputs/board --strip-components=1
  echo "pulled -> outputs/board/"; ls -la outputs/board | tail -n +2
  exit 0
fi

FILES=(yolo_tflite.py run_images.py run_camera.py control_api.py privacy.py tracker.py safety.py siren.py speakers.py
       setup_board.sh preview_camera.sh README.md API.md
       test_api.py test_siren.py test_speakers.py test_safety.py test_privacy.py test_shm_camera.py
       models/sh17/labels.txt models/sh17/yolo9s_float32.tflite models/sh17/yolo9s_1280_float32.tflite
       models/ppe26s/labels.txt models/ppe26s/yolo26s_ppe_float32.tflite models/ppe26s/yolo26s_ppe_1280_float32.tflite
       sounds/alert.mp3
       samples/bus.jpg samples/zidane.jpg)

if [ "${1:-}" = "--wheels" ]; then
  PYV=$(ssh "$HOST" "python3 -c 'import sys;print(f\"{sys.version_info[0]}{sys.version_info[1]}\")'")
  echo "== board python ${PYV}; downloading aarch64 wheels"
  rm -rf wheels && mkdir wheels
  .venv/bin/python -m pip download -q -d wheels --only-binary=:all: \
      --platform manylinux2014_aarch64 --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64 \
      --python-version "$PYV" "numpy<2.3" opencv-python-headless ai-edge-litert scipy pip
  FILES+=(wheels)
fi

echo "== copying to $HOST:~/$REMOTE"
tar czf - "${FILES[@]}" | ssh "$HOST" "mkdir -p ~/$REMOTE/outputs && tar xzf - -C ~/$REMOTE && ls -la ~/$REMOTE ~/$REMOTE/models"
echo
echo "next, on the board:"
echo "  cd ~/$REMOTE && bash setup_board.sh"
echo "  then start run_camera.py: see 'On the board' in README.md"
