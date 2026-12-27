"""On-demand loopback dashboard. No model calls, telemetry or file browser."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser

import asset_library as library
import dashboard_video
import studio as s
import studio_requests as approvals
import joblog
import gpu_handoff as gpu


def online(port):
    try:
        with socket.create_connection(("127.0.0.1", port), 0.25):
            return True
    except OSError:
        return False


def system():
    data = gpu.gpu_status()
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=3,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        data["total_mib"], data["utilization"] = map(int, r.stdout.splitlines()[0].split(","))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        data.update(total_mib=None, utilization=None)
    data["model"] = next(iter(data["shared"] + data["private"]), None)
    if data["shared"]:
        try:
            code, out = gpu._docker_run(
                "exec", data["shared"][0], "cat", "/run/glimmer-settings/active.args", timeout=2
            )
            args = out.splitlines()
            if not code and "--model-id" in args:
                data["model"] = args[args.index("--model-id") + 1][:70]
        except (OSError, IndexError):
            pass
    elif "claude-local-ninfer" in data["private"]:
        name = "claude-local-ninfer"
        code, raw = gpu._docker_run("inspect", "--format", "{{json .Args}}", name, timeout=2)
        if not code:
            try:
                args = json.loads(raw)
                mid = args[args.index("--model-id") + 1]
                label = {
                    "muse-glimmer-1.5-30b": "Glimmer",
                    "muse-glimmer-1.5-30b-uncensored": "Glimmer U",
                    "gemma4": "Gemma 4",
                }.get(mid)
                if label:
                    data["model"] = label
                    if (
                        gpu._docker_run("exec", name, "test", "-e", "/dev/shm/studio.pause", timeout=2)[0]
                        == 0
                    ):
                        data["mode"] = "paused for GPU work"
            except (TypeError, AttributeError, ValueError, IndexError):
                pass
    data["blender"] = online(9876)
    data["comfy"] = online(8188)
    data["queued"] = None
    if data["comfy"]:
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with op.open("http://127.0.0.1:8188/queue", timeout=1) as resp:
                q = json.load(resp)
            data["queued"] = sum(len(q[k]) for k in ("queue_running", "queue_pending"))
        except (OSError, KeyError, ValueError):
            pass
    return data


def snapshot():
    assets = library.index()["items"]
    recent = joblog.jobs(12)
    req = []
    for path in (s.ROOT / "approvals").glob("*/request.json"):
        req.append(approvals.status(path.parent.name))
    logs = list((s.ROOT / "advisor").glob("*.json"))
    return dict(
        system=system(),
        project=s.ROOT.name,
        advisor_calls=len(logs),
        timestamp=int(time.time()),
        videos=dashboard_video.state(),
        assets=[
            {k: it.get(k) for k in ("title", "category", "revision", "triangles", "created", "dimensions_m")}
            for it in assets
        ],
        requests=sorted(req, key=lambda x: x["created"], reverse=True)[:30],
        jobs=[
            {k: j.get(k) for k in ("kind", "status", "id", "elapsed_s", "progress", "updated")}
            for j in recent
        ],
    )


def launch(open_browser=True, port=0):
    secret = secrets.token_hex(20)
    page = Path(__file__).with_name("dashboard.html").read_text("utf-8").replace("STUDIO_TOKEN", secret)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'nonce-"
                + secret
                + "'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def valid(self):
            return self.headers.get("Host") == origin[7:]

        def do_GET(self):
            if not self.valid():
                return self.reply({}, status=403)
            if self.path == "/":
                return self.reply(page.encode(), "text/html; charset=utf-8")
            if self.path == "/state":
                return self.reply(snapshot())
            if self.path.startswith("/video/"):
                return dashboard_video.stream(self)
            if self.path.startswith("/thumb/"):
                try:
                    key = self.path.split("/")[-1]
                    folder = s.folder("revisions", key)
                    info = s.record(key, False)
                    if not library.best(info):
                        raise ValueError()
                    target = Path(s.read(folder / "catalog.json")["thumbnail"]).resolve()
                    if target.name != "beauty.png" or not target.is_relative_to(s.ROOT / "reviews"):
                        raise ValueError()
                    return self.reply(target.read_bytes(), "image/png")
                except (OSError, KeyError, ValueError):
                    pass
            self.reply({}, status=404)

        def do_POST(self):
            if (
                not self.valid()
                or self.headers.get("Origin") != origin
                or not secrets.compare_digest(self.headers.get("X-Studio", ""), secret)
            ):
                return self.reply({}, status=403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2048:
                    raise ValueError()
                req = json.loads(self.rfile.read(size))
                if self.path == "/decision":
                    return self.reply(approvals.decide(req["key"], req["decision"]))
                if self.path == "/restore":
                    import pixal3d_server as pix

                    key = req["key"]
                    if not library.best(s.record(key, False)):
                        raise ValueError()
                    restored = s.restore(pix.run_blender, key)
                    return self.reply({"working_file": restored["working_file"]})
                if self.path == "/close":
                    self.reply({"closed": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                self.reply({}, status=404)
            except Exception:
                self.reply(
                    {"error": "Request could not be completed. Check the revision and refresh."}, status=400
                )

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    origin = "http://127.0.0.1:" + str(server.server_port)
    if open_browser:
        webbrowser.open(origin)
    return server


if __name__ == "__main__":
    import sys

    config = Path.home() / ".local/bin/claude-local-mcp.json"
    if config.exists():
        value = (
            json.loads(config.read_text("utf-8-sig"))["mcpServers"]["pixal3d"]
            .get("env", {})
            .get("PIXAL3D_BLENDER")
        )
        if value:
            os.environ.setdefault("PIXAL3D_BLENDER", value)
    with launch("--headless" not in sys.argv) as app:
        print(f"http://127.0.0.1:{app.server_port}", flush=True)
        app.serve_forever()
