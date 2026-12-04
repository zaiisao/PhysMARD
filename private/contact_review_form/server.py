#!/usr/bin/env python3
"""Loopback-only, password-protected server for the blinded contact review form."""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
STATE_PATH = ROOT / "server_annotations.json"
ALLOWED_LABELS = {"definite_contact", "definite_noncontact", "ambiguous_unobservable"}
STATE_LOCK = threading.Lock()
PASSWORD = ""


class Handler(BaseHTTPRequestHandler):
    server_version = "ContactReview/1.0"

    def log_message(self, fmt: str, *args) -> None:
        # Keep request logs free of credentials and annotation text.
        print(f"{self.client_address[0]} {fmt % args}", flush=True)

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        try:
            scheme, encoded = auth.split(" ", 1)
            username, password = base64.b64decode(encoded, validate=True).decode().split(":", 1)
        except Exception:
            return False
        return (scheme.lower() == "basic" and username == "reviewer"
                and hmac.compare_digest(password, PASSWORD))

    def _require_auth(self) -> bool:
        if self._authorized():
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Blinded Contact Review", charset="UTF-8"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        return False

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._require_auth():
            return
        path = unquote(self.path.split("?", 1)[0])
        if path == "/api/annotations":
            with STATE_LOCK:
                data = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {"answers": {}, "annotator": "User"}
            self._send(200, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            return
        if path == "/":
            target = ROOT / "index.html"
        elif path.startswith("/cases/"):
            target = (ROOT / path.lstrip("/")).resolve()
            if ROOT not in target.parents:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
        else:
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            body = target.read_bytes()
        except OSError:
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        content_type = "image/png" if target.suffix == ".png" else "text/html; charset=utf-8"
        self._send(200, body, content_type)

    def do_POST(self) -> None:
        if not self._require_auth():
            return
        if self.path != "/api/annotations":
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not (0 < size <= 300_000):
                raise ValueError("invalid body size")
            incoming = json.loads(self.rfile.read(size))
            answers = incoming.get("answers", {})
            if not isinstance(answers, dict) or len(answers) > 220:
                raise ValueError("invalid answers")
            clean = {}
            for case_id, answer in answers.items():
                if not str(case_id).isdigit() or int(case_id) not in range(220) or not isinstance(answer, dict):
                    raise ValueError("invalid case")
                label = answer.get("label", "")
                if label not in ALLOWED_LABELS and label != "":
                    raise ValueError("invalid label")
                comment = str(answer.get("reason_comment", ""))[:2000]
                clean[str(int(case_id))] = {"label": label, "reason_comment": comment}
            data = {"answers": clean, "annotator": str(incoming.get("annotator", "User"))[:120]}
            encoded = json.dumps(data, ensure_ascii=False, indent=2).encode()
            with STATE_LOCK:
                temporary = STATE_PATH.with_suffix(".tmp")
                temporary.write_bytes(encoded)
                os.chmod(temporary, 0o600)
                temporary.replace(STATE_PATH)
            self._send(200, b'{"saved":true}', "application/json")
        except (ValueError, json.JSONDecodeError, TypeError):
            self._send(400, b'{"saved":false,"error":"invalid annotation data"}', "application/json")


def main() -> None:
    global PASSWORD
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="Use loopback; access remotely through SSH forwarding.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    PASSWORD = os.environ.get("CONTACT_REVIEW_PASSWORD") or secrets.token_urlsafe(24)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Contact review form: http://127.0.0.1:{args.port}/", flush=True)
    print("Login username: reviewer", flush=True)
    print(f"Login password: {PASSWORD}", flush=True)
    print("Server is bound to loopback; use an SSH tunnel for remote access.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
