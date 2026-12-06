#!/usr/bin/env python3
"""Local reverse proxy: fixed port on this machine -> current cloudflared tunnel URL.

Why this exists: `cloudflared tunnel --url ...` issues a NEW random
*.trycloudflare.com hostname on every start. Clients (DeepSeek Harness,
ChatGPT-compatible clients, curl scripts) would otherwise need editing each run.
Point them at http://127.0.0.1:<port>/v1 once; this relay reads the current
upstream from config.json on every request.

Config: ~/.config/colab-gguf-server/config.json
  { "base_url": "https://xxx.trycloudflare.com", "port": 8080 }
"""
import http.server
import json
import os
import socketserver
import sys
import urllib.error
import urllib.request

CONFIG = os.path.expanduser(
    os.environ.get(
        "COLAB_GGUF_CONFIG",
        "~/.config/colab-gguf-server/config.json",
    )
)


def load_config():
    with open(CONFIG) as f:
        return json.load(f)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _forward(self, method):
        try:
            cfg = load_config()
            base = cfg["base_url"].rstrip("/")
        except Exception as e:
            self.send_error(503, f"config unreadable ({CONFIG}): {e}")
            return

        url = base + self.path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None

        req = urllib.request.Request(url, data=body, method=method)
        for k, v in self.headers.items():
            if k.lower() in ("host", "connection", "content-length", "accept-encoding"):
                continue
            req.add_header(k, v)

        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                data = r.read()
                self.send_response(r.status)
                for k, v in r.headers.items():
                    if k.lower() in ("transfer-encoding", "connection", "content-encoding"):
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            self.send_header(
                "Content-Type", e.headers.get("Content-Type", "application/json")
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:
            msg = json.dumps(
                {"error": {"message": f"relay upstream failed: {e}", "type": "relay_error"}}
            ).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

    do_GET = lambda self: self._forward("GET")
    do_POST = lambda self: self._forward("POST")
    do_PUT = lambda self: self._forward("PUT")
    do_DELETE = lambda self: self._forward("DELETE")
    do_PATCH = lambda self: self._forward("PATCH")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    try:
        cfg = load_config()
    except Exception as e:
        print(f"!! cannot read {CONFIG}: {e}", file=sys.stderr)
        print("   run scripts/start.sh first (it creates the config)", file=sys.stderr)
        return 1
    port = int(cfg.get("port", 8080))
    try:
        srv = Server(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"!! port {port} already in use: {e}", file=sys.stderr)
        return 1
    print(f"relay 127.0.0.1:{port} -> {cfg['base_url']}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
