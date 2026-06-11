#!/usr/bin/env bash
set -euo pipefail

APP_URL="${APP_URL:-http://localhost:5173}"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared is not installed."
  echo "Install it first: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
  exit 1
fi

echo "Starting a free Cloudflare Quick Tunnel for ${APP_URL}"
echo "Keep this terminal open while participants are using the app."
echo "Share only the https://*.trycloudflare.com URL printed by cloudflared."
echo

exec cloudflared tunnel --url "${APP_URL}"
