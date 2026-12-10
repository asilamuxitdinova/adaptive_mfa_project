# Deploying the website

The website is a **Vue 3** app (`web/`) served by a **Go** server (`server/`), which also runs the API: the
live typing arena (our trained keystroke model, re-implemented in Go), the situation lab (trust function and
factor selector, ported to Go) and the results. nginx forwards everything to the Go server.

| Piece | On the server (`kronk`) |
|---|---|
| Go server | `server/mfaweb` (built from `server/` with `go build`), systemd service `mfa-web` |
| Vue app | `web/dist/` (built on the laptop with `npm run build`, copied by `scripts/deploy_web.sh`) |
| Numbers | `results/site_data.json` (from `scripts/build_website.py`) and `results/trust_model.json` |
| Keystroke model | `models/keystroke_typenet.json` (from `scripts/export_go_model.py`; not in git) |
| nginx config | `/etc/nginx/sites-available/adaptive-mfa` (copy of `deploy/nginx-adaptive-mfa.conf`) |
| Service file | `/etc/systemd/system/mfa-web.service` (copy of `deploy/mfa-web.service`) |
| Admin key | `/etc/typing-api.env`, root-only: `TYPING_ADMIN_KEY=...` (resets the typing arena) |

## One-time setup (on the server, after `git pull`)

```bash
cd ~/adaptive_mfa_project
source .venv/bin/activate && python scripts/export_go_model.py        # models/keystroke_typenet.json
(cd server && go build -o mfaweb .)
[ -f /etc/typing-api.env ] || { echo "TYPING_ADMIN_KEY=$(openssl rand -hex 16)" | sudo tee /etc/typing-api.env >/dev/null; sudo chmod 600 /etc/typing-api.env; }
sudo systemctl disable --now typing-api 2>/dev/null || true                # the older Python API used the same port
sudo cp deploy/mfa-web.service /etc/systemd/system/mfa-web.service
sudo systemctl daemon-reload && sudo systemctl enable mfa-web
sudo cp deploy/nginx-adaptive-mfa.conf /etc/nginx/sites-available/adaptive-mfa && sudo nginx -t && sudo systemctl restart nginx   # (a reload did not pick up config changes on this server)
```
Then, from the laptop: `bash scripts/deploy_web.sh` (builds and copies the Vue app, builds Go, starts the service).

## Everyday use

- **Update the website** after code or result changes: push, `git pull` on the server, then on the laptop
  `bash scripts/deploy_web.sh`.
- **Develop locally:** `go run ./server -static web/dist` (needs `models/keystroke_typenet.json`), or for live
  reloading run `npm run dev` in `web/` next to `go run ./server` (Vite forwards `/api` to Go).
- **Empty the typing arena before a presentation:**
  ```bash
  ssh kronk 'curl -s -X POST localhost:8001/api/reset -H "Content-Type: application/json" -d "{\"admin_key\":\"$(sudo sed -n "s/^TYPING_ADMIN_KEY=//p" /etc/typing-api.env)\"}"'
  ```
- **Check it:** `ssh kronk 'systemctl status mfa-web --no-pager; curl -s localhost/api/room | head -c 300'`
- **Tests:** `cd server && go test ./...` (the model parity test needs `models/keystroke_typenet.json`).

Profiles live in memory only: restarting the service also empties the arena. Only 128-number keystroke embeddings
are kept (never the keys typed), and they expire after 12 hours.

The older single-page site (`website/`, built by `scripts/build_website.py`) and the Python typing API
(`scripts/serve_typing_api.py`) still work and stay as a fallback.
