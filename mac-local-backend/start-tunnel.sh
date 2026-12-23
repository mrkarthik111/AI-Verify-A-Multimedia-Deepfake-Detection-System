#!/usr/bin/env bash
set -euo pipefail

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared missing. Run ./mac-local-backend/setup-mac.sh first."
  exit 1
fi

echo "Starting temporary public tunnel to http://localhost:3000"
echo "Copy the https://...trycloudflare.com URL from the output."
echo "This URL changes when the quick tunnel is restarted."
exec cloudflared tunnel --url http://localhost:3000
