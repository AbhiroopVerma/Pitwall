"""Preview the dashboard on your own computer.

    python -m pitwall.dashboard            # builds the site, opens http://127.0.0.1:8050
    python -m pitwall.dashboard --port 9000 --no-browser

The dashboard is a static website: the page, the JavaScript engine (web/engine.js, a port
of model.py) and the race data (built by export.py). This just builds it and serves it,
the same files GitHub Pages serves at https://pitwall.abhiroopverma.com.
"""
from __future__ import annotations

import argparse
import functools
import tempfile
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .export import build


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always the latest build while editing
        super().end_headers()


def serve(site: Path, port: int) -> ThreadingHTTPServer:
    handler = functools.partial(Quiet, directory=str(site))
    for p in range(port, port + 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", p), handler)
        except OSError:
            continue
    raise SystemExit(f"no free port from {port}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build and preview the PITWALL dashboard locally")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    site = build(Path(tempfile.mkdtemp(prefix="pitwall-site-")), domain=None)
    server = serve(site, a.port)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"PITWALL dashboard at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
