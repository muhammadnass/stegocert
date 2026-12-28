#!/usr/bin/env bash
# One-time setup on Ubuntu. CPU only; no NVIDIA packages.
set -euo pipefail
cd "$(dirname "$0")"
free_mb=$(df -Pm . | awk 'NR==2{print $4}')
if [ "$free_mb" -lt 3000 ]; then
  echo "Only ${free_mb} MB free here; please free at least 3000 MB first."; exit 1
fi
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "Python 3.10 or newer is needed."; exit 1
fi
if ! python3 -c 'import ensurepip' 2>/dev/null; then
  echo "Please run:  sudo apt install python3-venv   and start this script again."; exit 1
fi
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
python -m experiments.s5_calibrate_tool     # fits the certifier for your library versions (seconds)
python -m pytest -q
echo
echo "Ready. Start the app with:   bash start_app.sh"
