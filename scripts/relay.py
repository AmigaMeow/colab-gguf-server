#!/usr/bin/env python3
"""Local reverse proxy: fixed port on this machine -> current cloudflared tunnel URL.

Why this exists: `cloudflared tunnel --url ...` issues a NEW random
*.trycloudflare.com hostname on every start. Clients (DeepSeek Harness,
ChatGPT-compatible clients, curl scripts) would otherwise need editing each run.
Point them at http://127.0.0.1:<port>/v1 once; this relay reads the current
upstream from config.json on every request.

Streaming matters: this MUST forward Server-Sent Events incrementally. Buffering
the whole response (the obvious `resp.read()` implementation) makes an
interactive client look frozen — measured TTFB went from 0.05 s direct to 3.9 s
buffered, and every token arrived in one burst at the end.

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
    os.environ.get("COLAB_GGUF_CONFIG", "~/.config/colab-gguf-server/config.json")
)

# Response headers that describe the body encoding rather than the payload.
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
# Request headers the proxy must not copy verbatim.
DROP_REQUEST = HOP_BY_HOP | {"host", "content-length", "accept-encoding"}


def load_config():
    with open(CONFIG) as f:
        return json.load(f)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_error_json(self, status, message):
        body = json.dumps(
            {"error": {"message": message, "type": "relay_error"}}
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method):
        try:
            cfg = load_config()
            base = cfg["base_url"].rstrip("/")
        except Exception as e:
            self._send_error_json(503, f"config unreadable ({CONFIG}): {e}")
            return

        url = base + self.path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None

        req = urllib.request.Request(url, data=body, method=method)
        for k, v in self.headers.items():
            if k.lower() in DROP_REQUEST:
                continue
            req.add_header(k, v)

        try:
            resp = urllib.request.urlopen(req, timeout=None)
        except urllib.error.HTTPError as e:
            # Upstream answered with an error: pass the body through unchanged so
            # the client sees the provider's own message.
            data = e.read()
            self.send_response(e.code)
            self.send_header(
                "Content-Type", e.headers.get("Content-Type", "application/json")
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        except Exception as e:
            text = f"{type(e).__name__}: {e}"
            # A dead Colab session shows up as SSL EOF / refused / timeout. Say so,
            # otherwise the client only sees an opaque 502 and assumes a bug.
            if any(k in text for k in ("EOF occurred", "Connection refused",
                                       "URLError", "timed out", "TimeoutError")):
                text += (" -- the Colab session is probably gone (idle reclamation or "
                         "stopped). Re-run scripts/start.sh to rebuild it.")
            self._send_error_json(502, f"relay upstream failed: {text}")
            return

        with resp:
            status = resp.status
            headers = resp.headers
            self.send_response(status)
            for k, v in headers.items():
                if k.lower() in HOP_BY_HOP:
                    continue
                self.send_header(k, v)

            # Decide how to delimit the body. For SSE we must stream without a
            # Content-Length and let connection framing (or chunked) carry it.
            content_type = (headers.get("Content-Type") or "").lower()
            is_sse = "text/event-stream" in content_type
            declared_len = headers.get("Content-Length")

            if is_sse or declared_len is None:
                # Stream chunked: we cannot know the length up front.
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        # chunked framing: hex length CRLF data CRLF
                        self.wfile.write(f"{len(chunk):X}\r\n".encode())
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            # Known length: still stream, but honour the exact byte count.
            self.send_header("Content-Length", declared_len)
            self.end_headers()
            try:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")

    def do_PUT(self):
        self._forward("PUT")

    def do_DELETE(self):
        self._forward("DELETE")

    def do_PATCH(self):
        self._forward("PATCH")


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
    print(f"relay 127.0.0.1:{port} -> {cfg['base_url']} (streaming)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
