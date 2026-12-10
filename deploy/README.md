# Deploying the website and the typing challenge

The website (`website/index.html`) is a static page served by nginx on the project server (`kronk`). The live
typing challenge on it calls a small API (`scripts/serve_typing_api.py`) that runs the trained keystroke model;
nginx forwards `/api/` to it.

| Piece | On the server |
|---|---|
| Static page | `/var/www/adaptive-mfa/index.html` (updated by `bash scripts/deploy_website.sh` from the laptop) |
| nginx config | `/etc/nginx/sites-available/adaptive-mfa` (copy of `deploy/nginx-adaptive-mfa.conf`) |
| API service | `/etc/systemd/system/typing-api.service` (copy of `deploy/typing-api.service`) |
| Admin key | `/etc/typing-api.env`, root-only: `TYPING_ADMIN_KEY=...` |
| Model | `models/keystroke_typenet.pt` in the project folder (from `scripts/train_keystroke.py`) |

## One-time setup (on the server, after `git pull`)

```bash
cd ~/adaptive_mfa_project
sudo cp deploy/typing-api.service /etc/systemd/system/typing-api.service
echo "TYPING_ADMIN_KEY=$(openssl rand -hex 16)" | sudo tee /etc/typing-api.env >/dev/null && sudo chmod 600 /etc/typing-api.env
sudo systemctl daemon-reload && sudo systemctl enable --now typing-api
sudo cp deploy/nginx-adaptive-mfa.conf /etc/nginx/sites-available/adaptive-mfa && sudo nginx -t && sudo systemctl restart nginx   # (a reload did not pick up config changes on this server)
```

## Everyday use

- **Update the page:** `bash scripts/deploy_website.sh` (on the laptop).
- **Update the API code:** `git pull` on the server, then `sudo systemctl restart typing-api`.
- **Empty the room before a presentation** (deletes all profiles and attempts):
  ```bash
  ssh kronk 'curl -s -X POST localhost:8001/api/reset -H "Content-Type: application/json" -d "{\"admin_key\":\"$(sudo sed -n "s/^TYPING_ADMIN_KEY=//p" /etc/typing-api.env)\"}"'
  ```
- **Check it:** `ssh kronk 'systemctl status typing-api --no-pager; curl -s localhost/api/status | head -c 300'`

Profiles live in memory only: restarting the service also empties the room. Only 128-number keystroke embeddings
are kept (never the keys typed), and they expire after 12 hours.
