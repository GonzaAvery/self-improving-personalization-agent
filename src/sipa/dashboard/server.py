"""Read-only viewer for a written study. Spec §7."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sipa.dashboard.report import load_metrics, render_html


def serve(metrics_path: Path, host: str, port: int) -> None:
    document = load_metrics(metrics_path)
    page = render_html(document).encode()
    body = json.dumps(document).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/metrics.json"):
                self._send(body, "application/json; charset=utf-8")
                return
            self._send(page, "text/html; charset=utf-8")

        def _send(self, payload: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"SIPA study report at http://{host}:{port}/")
    server.serve_forever()
