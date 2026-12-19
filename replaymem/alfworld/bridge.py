"""Bridge WSL loopback to the Windows CUDA endpoints via WSL interoperability."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import subprocess
import sys
import threading
import time

WINDOWS_CURL = "/mnt/c/Windows/System32/curl.exe"
WINDOWS_HOST = sys.argv[1]
STOP = Path(sys.argv[2])


class Bridge(BaseHTTPRequestHandler):
    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        paths = {8001: {"/health", "/v1/models", "/v1/chat/completions"},
                 8002: {"/health", "/v1/models", "/v1/embeddings"}}
        port = self.server.server_port
        if self.path not in paths[port]:
            self.send_error(404)
            return
        cmd = [
            WINDOWS_CURL, "--noproxy", "*", "--silent", "--show-error", "--max-time", "150",
            "-H", "Authorization: Bearer replaymem-local", "-w", "\n%{http_code}",
            f"http://{WINDOWS_HOST}:{port}{self.path}",
        ]
        data = None
        if self.command == "POST":
            data = self.rfile.read(int(self.headers["Content-Length"]))
            cmd.extend(["-H", "Content-Type: application/json", "--data-binary", "@-"])
        proc = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode:
            payload = json.dumps({"error":proc.stderr.decode(errors="replace")}).encode()
            status = 502
        else:
            payload, _, raw_status = proc.stdout.rpartition(b"\n")
            status = int(raw_status.strip())
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


servers = [ThreadingHTTPServer(("127.0.0.1", port), Bridge) for port in (8001, 8002)]
for server in servers:
    threading.Thread(target=server.serve_forever, daemon=True).start()
while not STOP.exists():
    time.sleep(1)
for server in servers:
    server.shutdown()
