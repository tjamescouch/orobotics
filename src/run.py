"""Local zero-dependency static HTTP launcher for the `orobotics` browser workbench.

    python3 src/run.py [--port 8080] [--no-browser]
"""
from __future__ import annotations

import argparse
import http.server
import pathlib
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wgsl": "text/plain",
        ".sel": "text/plain",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "viewer"), **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the zero-backend orobotics workbench locally")
    ap.add_argument("--port", type=int, default=8765, help="Port to listen on (0 for ephemeral)")
    ap.add_argument("--no-browser", action="store_true", help="Do not open browser tab automatically")
    args = ap.parse_args()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"orobotics workbench serving viewer/ at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
