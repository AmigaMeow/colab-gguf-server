#!/bin/bash
# Stop the GPU session and release billing. Also kills the local relay.
#
#   ./stop.sh            # stops colab-gguf-<GPU>
#   ./stop.sh --all      # stops every colab-gguf-* session (recommended)
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG_DIR="${HOME}/.config/colab-gguf-server"

say() { printf "\033[1;33m[stop]\033[0m %s\n" "$*"; }

command -v colab >/dev/null 2>&1 || { echo "colab CLI not found" >&2; exit 1; }

# local relay is useless once the tunnel dies
pkill -f "colab-gguf-server/scripts/relay.py" 2>/dev/null && say "relay stopped" || true

GPU="${GPU:-A100}"
SESSION="${SESSION:-colab-gguf-$GPU}"

if [ "${1:-}" = "--all" ]; then
  names=$(colab sessions 2>/dev/null | grep -oE "colab-gguf-[A-Za-z0-9]+" | sort -u)
  [ -z "$names" ] && say "no colab-gguf sessions running"
  for n in $names; do
    say "stopping $n"
    colab stop -s "$n" >/dev/null 2>&1 || solve=1
  done
else
  if colab sessions 2>/dev/null | grep -q "$SESSION"; then
    say "stopping $SESSION"
    colab stop -s "$SESSION" || say "stop failed — check: colab sessions"
  else
    say "no active session named $SESSION"
  fi
fi

sleep 2
left=$(colab sessions 2>/dev/null | grep -c "colab-gguf" || true)
if [ "${left:-0}" -gt 0 ]; then
  say "WARNING: $left colab-gguf session(s) still listed — run ./stop.sh --all"
else
  say "done, GPU released"
fi
colab usage 2>/dev/null | sed 's/^/  /' || true
