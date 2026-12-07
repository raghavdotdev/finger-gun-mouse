#!/bin/bash
# Finger Gun Mouse v3 for macOS. Used by the numbered .command files in this folder.
cd "$(dirname "$0")" || exit 1
OLD="$HOME/Downloads/gesture_mouse_mac"
PY=""
if [ -x ".venv-mac/bin/python" ]; then PY=".venv-mac/bin/python"
elif [ -x "$OLD/.venv-mac/bin/python" ]; then PY="$OLD/.venv-mac/bin/python"
fi
if [ -z "$PY" ]; then
  echo "=== First run setup (a few minutes) ==="
  CONDA=""
  for c in conda "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda" /opt/homebrew/bin/conda; do
    if command -v "$c" >/dev/null 2>&1; then CONDA="$c"; break; fi
  done
  if [ -z "$CONDA" ]; then echo "Need conda or Python 3.12 with tkinter."; read -r -p "Press Return to close."; exit 1; fi
  "$CONDA" create -y -p "$PWD/.venv-mac" -c conda-forge --override-channels python=3.12 tk pip || { read -r -p "Could not create Python 3.12. Press Return."; exit 1; }
  PY=".venv-mac/bin/python"
  "$PY" -m pip install -r requirements.txt || { read -r -p "Install failed. Press Return."; exit 1; }
fi
if [ ! -f hand_landmarker.task ] && [ -f "$OLD/hand_landmarker.task" ]; then cp "$OLD/hand_landmarker.task" .; fi
mkdir -p troubleshooting
echo "Using $PY"
"$PY" gesture_mouse.py "$@" 2>&1 | tee -a troubleshooting/terminal_log.txt
echo
echo "Finished. You can close this window."
