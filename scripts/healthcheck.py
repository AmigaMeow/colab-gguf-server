#!/usr/bin/env python3
"""Verify the whole chain is alive: tunnel -> llama-server.

Run before trusting the endpoint, and from start.sh after configuration.
Exits non-zero with a plain-language reason when any link is down, so a dead
session reports "session gone" instead of surfacing as a Cloudflare 530.

Usage:  python3 healthcheck.py [--json]
"""
import json
import os
import sys
import urllib.error
import urllib.request

CONFIG = os.path.expanduser(
    os.environ.get("COLAB_GGUF_CONFIG", "~/.config/colab-gguf-server/config.json")
)


def probe(url, key, timeout=15):
    """Return (ok, detail). ok means the model endpoint answered as a model."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/models")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(4000).decode("utf-8", "replace")
        if '"data"' in body or '"models"' in body:
            return True, "ok"
        return False, f"unexpected body: {body[:120]}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read(200).decode('utf-8', 'replace')[:120]}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main():
    try:
        cfg = json.load(open(CONFIG))
    except Exception as e:
        print(f"FAIL config unreadable ({CONFIG}): {e}")
        return 2

    base = cfg.get("base_url", "")
    key = cfg.get("api_key", "")
    port = cfg.get("port", 8080)

    checks = []
    # 1. local relay answers at all
    ok_local, det_local = probe(f"http://127.0.0.1:{port}", key, timeout=10)
    checks.append(("relay 127.0.0.1:%s" % port, ok_local, det_local))

    # 2. the tunnel target directly (isolates relay from upstream)
    ok_tun, det_tun = probe(base, key)
    checks.append((f"tunnel {base.split('//')[-1][:40]}", ok_tun, det_tun))

    if "--json" in sys.argv:
        print(json.dumps(
            {"ok": all(c[1] for c in checks),
             "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks]},
            indent=2))
    else:
        for name, ok, detail in checks:
            print(f"{'OK  ' if ok else 'FAIL'} {name}: {detail}")

    if not all(c[1] for c in checks):
        print("\nDiagnosis:")
        dead = ("530" in det_tun or "timeout" in det_tun.lower()
                or "EOF occurred" in det_tun or "URLError" in det_tun)
        if not ok_tun and dead:
            print("  The tunnel hostname resolves but no origin answers it.")
            print("  Most likely the Colab session is gone: idle reclamation, an")
            print("  explicit stop, or the GPU was preempted. A dead session leaves")
            print("  relay and tunnel processes behind, which then surface as")
            print("  Cloudflare 530 or an SSL EOF - never as a clear error.")
            print("  Fix: re-run start.sh. It creates a session when none exists,")
            print("       re-issues the tunnel, and rewrites config.json.")
        elif "401" in det_tun:
            print("  Tunnel reaches the server but the API key is rejected.")
            print("  Fix: re-read /content/.api_key on the VM and rewrite config.json.")
        elif "524" in det_tun:
            print("  Generation exceeded Cloudflare's 120s proxy timeout.")
            print("  Fix: stream the request (see references/pitfalls.md §19).")
        else:
            print("  Re-run start.sh; it rebuilds the whole chain.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
