#!/bin/bash
# Optional: keep the local relay running permanently, so the client's
# http://127.0.0.1:8080/v1 works whenever the tunnel is up, without the agent
# having to babysit a foreground process.
#
#   ./install-local.sh            # register + start (macOS launchd / Linux systemd --user)
#   ./install-local.sh --remove   # unregister
#
# Without this, start.sh runs the relay with nohup and it exits when you reboot.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RELAY="$HERE/relay.py"
CONFIG_DIR="${HOME}/.config/colab-gguf-server"
LABEL="com.colab-gguf-server.relay"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UNIT="$HOME/.config/systemd/user/colab-gguf-server-relay.service"

say() { printf "\033[1;36m[install]\033[0m %s\n" "$*"; }
die() { printf "\033[1;31m[install] ERROR:\033[0m %s\n" "$*" >&2; exit 1; }

# Resolve a stable python3 (launchd PATH is minimal and macOS may resolve to a
# sandboxed Xcode interpreter that cannot read ~/Downloads).
PY="$(command -v python3)" || die "python3 not found"
case "$PY" in /usr/bin/python3) ;; *) PY="/usr/bin/python3" ;; esac
[ -x "$PY" ] || die "no usable python3"

# relay.py must live outside TCC-protected folders (~/Downloads, ~/Desktop,
# ~/Documents) or launchd gets "Operation not permitted" reading it.
RUN_DIR="$HOME/.local/share/colab-gguf-server"
mkdir -p "$RUN_DIR" "$CONFIG_DIR"
cp -f "$RELAY" "$RUN_DIR/relay.py"
chmod +x "$RUN_DIR/relay.py"

remove_all() {
  if [ "$(uname)" = "Darwin" ] && [ -f "$PLIST" ]; then
    launchctl unload "$PLIST" 2>/dev/null || true
    rm -f "$PLIST"
    say "launchd agent removed"
  fi
  if [ "$(uname)" = "Linux" ] && [ -f "$UNIT" ]; then
    systemctl --user disable --now colab-gguf-server-relay 2>/dev/null || true
    rm -f "$UNIT"
    systemctl --user daemon-reload 2>/dev/null || true
    say "systemd unit removed"
  fi
  pkill -f "colab-gguf-server/relay.py" 2>/dev/null || true
  pkill -f "$RUN_DIR/relay.py" 2>/dev/null || true
}

if [ "${1:-}" = "--remove" ]; then
  remove_all; say "done"; exit 0
fi

[ -f "$CONFIG_DIR/config.json" ] || say "note: $CONFIG_DIR/config.json missing (run start.sh once)"

remove_all

if [ "$(uname)" = "Darwin" ]; then
  mkdir -p "$(dirname "$PLIST")"
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PY</string>
    <string>$RUN_DIR/relay.py</string>
  </array>
  <key>WorkingDirectory</key><string>$RUN_DIR</string>
  <key>EnvironmentVariables</key>
  <dict><key>COLAB_GGUF_CONFIG</key><string>$CONFIG_DIR/config.json</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$CONFIG_DIR/relay.log</string>
  <key>StandardErrorPath</key><string>$CONFIG_DIR/relay.err.log</string>
</dict>
</plist>
EOF
  launchctl load "$PLIST" || die "launchctl load failed"
  sleep 2
  if launchctl list 2>/dev/null | grep -qF "$LABEL"; then
    say "launchd agent loaded ($LABEL)"
  else
    say "warning: $LABEL not listed by launchctl"
  fi
elif [ "$(uname)" = "Linux" ]; then
  mkdir -p "$(dirname "$UNIT")"
  cat > "$UNIT" <<EOF
[Unit]
Description=colab-gguf-server local relay (127.0.0.1 -> cloudflared tunnel)
After=network.target

[Service]
Type=simple
ExecStart=$PY $RUN_DIR/relay.py
Environment=COLAB_GGUF_CONFIG=$CONFIG_DIR/config.json
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable --now colab-gguf-server-relay || die "systemctl enable failed"
  say "systemd user unit enabled"
else
  die "unsupported OS: $(uname)"
fi

sleep 1
if curl -s -o /dev/null --max-time 3 http://127.0.0.1:8080/v1/models 2>/dev/null; then
  say "relay reachable on http://127.0.0.1:8080"
else
  say "relay registered; it will answer once a tunnel is active"
fi
say "remove later with: $0 --remove"
