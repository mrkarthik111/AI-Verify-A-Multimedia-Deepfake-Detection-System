#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT_DIR/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "Environment missing. Run ./mac-local-backend/setup-mac.sh first."
  exit 1
fi

cd "$ROOT_DIR/backend"
exec "$PYTHON" -m uvicorn app:app --host 0.0.0.0 --port 3000
