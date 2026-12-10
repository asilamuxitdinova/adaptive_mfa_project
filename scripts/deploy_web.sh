#!/usr/bin/env bash
# Build the Vue website and the Go server, and (re)start them on the project server.
#
# Run from the project root on the laptop, AFTER pushing and `git pull` on the server:
#     bash scripts/deploy_web.sh            # server = the "kronk" entry in ~/.ssh/config
#     bash scripts/deploy_web.sh myserver
#
# Laptop: results/site_data.json (numbers) and web/dist (Vue build). Server: builds server/mfaweb with Go,
# then restarts the mfa-web service (deploy/mfa-web.service). One-time setup: deploy/README.md.
set -euo pipefail
HOST="${1:-kronk}"
cd "$(dirname "$0")/.."

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" scripts/build_website.py                          # writes results/site_data.json
(cd web && { [ -d node_modules ] || npm ci --no-audit --no-fund; } && npm run build)

ssh "$HOST" 'mkdir -p ~/adaptive_mfa_project/web/dist.new'
scp -q -r web/dist/. "$HOST:adaptive_mfa_project/web/dist.new/"
scp -q results/site_data.json "$HOST:adaptive_mfa_project/results/site_data.json"
ssh "$HOST" 'set -e; cd ~/adaptive_mfa_project
  rm -rf web/dist && mv web/dist.new web/dist
  export PATH=$PATH:/snap/bin:/usr/local/go/bin
  (cd server && go build -o mfaweb .)
  sudo systemctl restart mfa-web && sleep 2
  echo "deployed: $(curl -s -o /dev/null -w "page %{http_code}" http://localhost/), $(curl -s -o /dev/null -w "api %{http_code}" http://localhost/api/room)"'
