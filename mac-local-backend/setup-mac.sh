#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it from https://brew.sh, then rerun this script."
  exit 1
fi

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "Installing Python 3.11..."
  brew install python@3.11
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing FFmpeg..."
  brew install ffmpeg
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "Installing Cloudflare Tunnel client..."
  brew install cloudflared
fi

if [ ! -d .venv ]; then
  python3.11 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r backend/requirements.txt

echo
echo "Setup complete."
echo "Terminal 1: ./mac-local-backend/start-backend.sh"
echo "Terminal 2: ./mac-local-backend/start-tunnel.sh"
