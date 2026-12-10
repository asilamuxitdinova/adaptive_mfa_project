"""
Web API for the live typing challenge on the project website (src/typing_service.py).

Endpoints (JSON):
    GET  /api/status                                   profiles, live acceptance rates, leaderboard
    POST /api/enrol   {name, samples: [5 samples]}     -> {id, name, token, self_similarity}
    POST /api/verify  {profile_id, sample, attacker?}  -> {score, threshold, accepted}   (recorded)
    POST /api/score   {profile_id, sample}             -> {score, threshold, accepted}   (live meter, not recorded)
    POST /api/delete  {profile_id, token}              removes your own profile
    POST /api/reset   {admin_key}                      clears the room (key from $TYPING_ADMIN_KEY)
A sample is a list of [keyCode, press_ms, release_ms] for each key, as the browser records it.

Run on the server behind nginx (see deploy/README.md):
    python scripts/serve_typing_api.py --port 8001
Run locally with the website for testing (open http://localhost:8001/):
    python scripts/serve_typing_api.py --port 8001 --static website
"""
import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.typing_service import BadSample, Embedder, TypingRoom  # noqa: E402

MAX_BODY = 256 * 1024
DEFAULT_THRESHOLD_G = "5"        # threshold measured with 5 enrolled sentences


def default_threshold(results: Path) -> float:
    path = results / "keystroke_enrolment.json"
    if path.exists():
        return float(json.loads(path.read_text())["results"]["TypeNet-style LSTM (trained)"][DEFAULT_THRESHOLD_G]["threshold"])
    return 0.4613                 # value from the run of 2026-11-25, if the results file is missing


def make_handler(room: TypingRoom, admin_key: str | None, static_dir: Path | None):
    class Handler(SimpleHTTPRequestHandler):
        server_version = "typing-challenge"
        sys_version = ""

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(static_dir or ROOT), **kw)

        def log_message(self, fmt, *args):     # keep logs short: method, path, status (no bodies)
            sys.stderr.write(f"{self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}\n")

        def send_json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/status":
                return self.send_json(HTTPStatus.OK, room.status())
            if path.startswith("/api/"):
                return self.send_json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            if static_dir is None:
                return self.send_json(HTTPStatus.NOT_FOUND, {"error": "this server only serves /api/"})
            return super().do_GET()

        def do_HEAD(self):
            self.send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "use GET or POST"})

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError
            except ValueError:
                return self.send_json(HTTPStatus.BAD_REQUEST, {"error": "send a JSON object"})
            try:
                if path == "/api/enrol":
                    return self.send_json(HTTPStatus.OK, room.enrol(data.get("name"), data.get("samples")))
                if path in ("/api/verify", "/api/score"):
                    out = room.verify(str(data.get("profile_id")), data.get("sample"),
                                      attacker=data.get("attacker"), live=path == "/api/score")
                    return self.send_json(HTTPStatus.OK, out)
                if path == "/api/delete":
                    room.delete(str(data.get("profile_id")), data.get("token"))
                    return self.send_json(HTTPStatus.OK, {"deleted": True})
                if path == "/api/reset":
                    if not admin_key or data.get("admin_key") != admin_key:
                        return self.send_json(HTTPStatus.FORBIDDEN, {"error": "wrong admin key"})
                    room.reset()
                    return self.send_json(HTTPStatus.OK, {"reset": True})
                return self.send_json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            except BadSample as e:
                return self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except KeyError as e:
                return self.send_json(HTTPStatus.NOT_FOUND, {"error": str(e).strip("'\"")})
            except PermissionError as e:
                return self.send_json(HTTPStatus.FORBIDDEN, {"error": str(e)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "keystroke_typenet.pt")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--threshold", type=float, help="decision threshold (default: measured EER threshold, 5 enrolled)")
    parser.add_argument("--static", type=Path, help="also serve this folder (local testing)")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"no trained model at {args.model}: train it with scripts/train_keystroke.py")
    threshold = args.threshold if args.threshold is not None else default_threshold(args.results)
    room = TypingRoom(Embedder(args.model), threshold)
    admin_key = os.environ.get("TYPING_ADMIN_KEY")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(room, admin_key, args.static))
    print(f"typing challenge API on http://{args.host}:{args.port}/api/status | threshold {threshold:.4f} | "
          f"reset {'enabled' if admin_key else 'disabled (set TYPING_ADMIN_KEY)'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
