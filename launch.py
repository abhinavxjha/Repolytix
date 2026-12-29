"""Run a single local Repolytix instance and open it when ready."""

import argparse
import json
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "data" / "local-server.log"
HOST = "127.0.0.1"
PORT = 5173
HTTP = build_opener(ProxyHandler({}))


def ready():
    try:
        with HTTP.open(f"http://{HOST}:{PORT}/_local/ready", timeout=1) as response:
            return json.load(response) == {"application": "Repolytix"}
    except (OSError, URLError, ValueError):
        return False


def open_when_ready():
    for _ in range(60):
        if ready():
            webbrowser.open(f"http://localhost:{PORT}/")
            return
        time.sleep(0.5)
    message = f"Check port {PORT} and {LOG} for startup errors."
    if sys.stderr:
        print(message, file=sys.stderr)
    elif sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "Repolytix", 16)


def serve():
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    LOG.parent.mkdir(exist_ok=True)
    delay = 1
    while True:
        # Never interfere with another process already using the local port.
        with socket.socket() as probe:
            if probe.connect_ex((HOST, PORT)) == 0:
                return
        if LOG.exists() and LOG.stat().st_size > 2_000_000:
            LOG.replace(LOG.with_suffix(".previous.log"))
        started = time.monotonic()
        with LOG.open("ab") as log:
            child = subprocess.run(
                [str(python), "-m", "uvicorn", "app.local:app",
                 "--host", HOST, "--port", str(PORT), "--no-access-log"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if child.returncode == 0:
            return
        if time.monotonic() - started > 60:
            delay = 1
        if delay > 30:
            return
        time.sleep(delay)
        delay *= 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        threading.Thread(target=open_when_ready).start()
    serve()
