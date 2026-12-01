#!/usr/bin/env bash
# Rebuild the project website from the latest results and put it on the web server.
#
# Run from the project root on the laptop:
#     bash scripts/deploy_website.sh            # server = the "kronk" entry in ~/.ssh/config
#     bash scripts/deploy_website.sh myserver   # another SSH host
#
# The server runs nginx with /etc/nginx/sites-available/adaptive-mfa, serving /var/www/adaptive-mfa
# (set up once on 2026-12-01; nginx starts automatically after a reboot).
set -euo pipefail
HOST="${1:-kronk}"
cd "$(dirname "$0")/.."

# the build only needs the Python standard library, so any Python 3 works (venv not required)
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" scripts/build_website.py
scp -q website/index.html "$HOST:/tmp/adaptive-mfa-index.html"
ssh "$HOST" 'sudo install -m 644 /tmp/adaptive-mfa-index.html /var/www/adaptive-mfa/index.html && rm /tmp/adaptive-mfa-index.html'
echo "deployed to $HOST: $(ssh "$HOST" 'curl -s -o /dev/null -w "HTTP %{http_code}" http://localhost/')"
