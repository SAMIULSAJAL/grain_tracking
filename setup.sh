#!/usr/bin/env bash
# Set up the Linux NVIDIA GPU environment and notebook kernel.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! command -v python3.12 >/dev/null 2>&1; then
    echo 'Python 3.12 is required. Install it and its venv support, then rerun this script.' >&2
    exit 1
fi
if ! command -v git >/dev/null 2>&1; then
    echo 'Git is required to install SAM3. Install Git, then rerun this script.' >&2
    exit 1
fi

python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name grain-tracking-thesis --display-name 'Grain Tracking Thesis'

echo
echo 'Setup complete. Activate the environment and open Jupyter:'
echo '  source .venv/bin/activate'
echo '  jupyter lab'
if [[ -f checkpoints/sam3.pt ]]; then
    echo 'Existing checkpoint found: checkpoints/sam3.pt'
else
    echo 'Obtain sam3.pt separately and place it in checkpoints/.'
fi
