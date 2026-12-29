"""Headless Chrome runner for driving `viewer/index.html` and WebGPU WGSL 4,096-path MPPI kernels."""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def find() -> str | None:
    named = [shutil.which(n) for n in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")]
    return os.environ.get("CHROME") or next((n for n in named if n), None) or (MAC if os.path.exists(MAC) else None)


SOFTWARE_FLAGS = [
    ["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--disable-vulkan-surface"],
    ["--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    ["--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface", "--ignore-gpu-blocklist"],
]


def run(page: str = "ui.html", timeout: float = 90.0) -> dict:
    if not os.environ.get("OROBOTICS_SOFTWARE_GPU"):
        return _run_once(page, timeout, [])
    if page != "gpu.html":
        return _run_once(page, timeout, ["--no-sandbox"])
    last = {}
    for flags in SOFTWARE_FLAGS:
        last = _run_once(page, timeout, ["--no-sandbox", *flags])
        if last.get("adapter"):
            break
    return last


def _run_once(page: str, timeout: float, extra_flags: list[str]) -> dict:
    done = threading.Event()
    answer: dict = {}

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".mjs": "text/javascript",
            ".wgsl": "text/plain",
        }

        def __init__(self, *a):
            super().__init__(*a, directory=str(ROOT))

        def log_message(self, *a):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            answer.update(json.loads(self.rfile.read(length)))
            self.send_response(204)
            self.end_headers()
            done.set()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    flags = [
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-timer-throttling",
        "--enable-unsafe-webgpu",
        *extra_flags,
    ]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        proc = subprocess.Popen(
            [find(), *flags, f"--user-data-dir={home}", f"http://127.0.0.1:{server.server_port}/tests/{page}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not done.wait(timeout):
                raise TimeoutError(f"Headless Chrome timed out on {page}")
        finally:
            proc.terminate()
            proc.wait(20)
            server.shutdown()
    if "fatalError" in answer:
        raise RuntimeError(answer["fatalError"])
    return answer
