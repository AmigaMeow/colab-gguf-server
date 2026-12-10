#!/bin/bash
# ============================================================================
# One command: create/reuse a Colab GPU session, restore the model from your
# Drive (or HuggingFace), start llama-server + cloudflared, then expose it at a
# fixed local address  http://127.0.0.1:<PORT>/v1
#
#   ./start.sh                      # A100 40GB, Q6_K_XL, 192K ctx
#   GPU=L4  ./start.sh              # L4 24GB, falls back to IQ3_XXS + q8_0 KV
#   GPU=H100 ./start.sh             # if your account has quota
#   CTX=131072 ./start.sh           # smaller context if VRAM is tight
#   PROFILE=my-model ./start.sh     # a saved profile from profiles/*.json
#
# Requires: python3, curl, and the Google Colab CLI (`colab`), signed in.
# ============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG_DIR="${HOME}/.config/colab-gguf-server"
CONFIG="${COLAB_GGUF_CONFIG:-$CONFIG_DIR/config.json}"

say() { printf "\033[1;36m[start]\033[0m %s\n" "$*"; }
# DSH (and similar clients) do NOT hot-reload provider config or credentials.
# If the app started before those files changed, the running instance still holds
# the old values: a provider it never loaded, or a stale API key. The symptom is a
# bare "Connection error" even though healthcheck reports every link OK, which
# sends people hunting through the relay and the tunnel for nothing.
warn_if_client_stale() {
  local pid
  pid=$(pgrep -f "MacOS/DeepSeek Harness" 2>/dev/null | head -1) || return 0
  [ -n "$pid" ] || return 0
  python3 - "$pid" \
      "$HOME/.dsh/profiles/desktop/cordis.patch.yml" \
      "$HOME/.dsh/.credentials.yaml" <<'PY'
import os, subprocess, sys, time
pid, *files = sys.argv[1:]
try:
    out = subprocess.run(['ps','-o','lstart=','-p',pid],
                         capture_output=True, text=True, timeout=10).stdout.strip()
    started = time.mktime(time.strptime(' '.join(out.split()), '%a %b %d %H:%M:%S %Y'))
except Exception:
    sys.exit(0)
stale = []
for f in files:
    if os.path.exists(f) and os.path.getmtime(f) > started:
        stale.append((os.path.basename(f),
                      time.strftime('%H:%M', time.localtime(os.path.getmtime(f)))))
if not stale:
    sys.exit(0)
print()
print("  \033[1;33m[!] 客户端需要重启\033[0m")
print(f"  DeepSeek Harness 启动于 {time.strftime('%H:%M', time.localtime(started))}，但之后有配置变更：")
for name, when in stale:
    print(f"    {name}  {when} 修改")
print("  DSH 不热加载 provider 和凭据 —— 现在重启它，否则请求会报 Connection error。")
PY
}


die() { printf "\033[1;31m[start] ERROR:\033[0m %s\n" "$*" >&2; exit 1; }

# ---------------------------------------------------------------- preflight
command -v colab >/dev/null 2>&1 || cat >&2 <<'EOF'
[start] ERROR: Google Colab CLI not found.

  Install it (pick one):
    uv tool install google-colab-cli
    pip install google-colab-cli

  Then sign in (opens a browser once):
    colab new -s smoke --gpu L4 && colab stop -s smoke

  Docs: https://github.com/googlecolab/colab-cli
EOF
command -v colab >/dev/null 2>&1 || exit 1
command -v python3 >/dev/null 2>&1 || die "python3 is required"
command -v curl >/dev/null 2>&1 || die "curl is required"

GPU="${GPU:-A100}"
SESSION="${SESSION:-colab-gguf-$GPU}"
# Two different ports, deliberately:
#   PORT     = local relay port the *client* talks to (stable, user-facing)
#   VM_PORT  = llama-server port *inside* the VM (8000; never 8080, Colab owns it)
PORT="${PORT:-8080}"
VM_PORT="${VM_PORT:-8000}"
# PARALLEL = concurrent request slots. -c is the TOTAL context, split evenly, so
# raising this SHRINKS the window each request can use. Keep 1 unless you have
# measured that you need concurrency: a long agent prompt overflows a 96K slot.
#   1 -> full 192K window for one request (default)
#   2 -> two slots of 96K each  (long prompts will 400 with exceed_context_size)
#   4 -> four slots of 48K each
PARALLEL="${PARALLEL:-1}"
BOOT="${BOOT:-$HERE/bootstrap.sh}"

# ------------------------------------------------- tier defaults per GPU
if [ -n "${PROFILE:-}" ]; then
  PF="$HERE/profiles/${PROFILE}.json"
  [ -f "$PF" ] || die "no such profile: $PF"
  say "using profile $PROFILE"
  eval "$(python3 - "$PF" <<'PY'
import json,sys,shlex
d=json.load(open(sys.argv[1]))
for k,v in d.items():
    if isinstance(v,(str,int)) and v!="":
        print(f"export {k.upper()}={shlex.quote(str(v))}")
PY
)"
fi

if [ -z "${MODEL_REPO:-}" ]; then
  case "$GPU" in
    A100|H100)
      # Quality-first default: Q6_K_XL. It costs ~4 tok/s and 9 GB of VRAM versus
      # IQ4_XS, and a 30-question set could not tell them apart — but 4-bit
      # quantisation is known to drift at long context, and this profile targets
      # 192K. Choose the leaner tier explicitly with QUANT=IQ4_XS when throughput
      # matters more than the tail risk. See pitfalls §18.
      case "${QUANT:-Q6_K_XL}" in
        IQ4_XS)
          MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"; MODEL_INCLUDE="UD-IQ4_XS/*,MTP/*"
          MODEL_SUBDIR="UD-IQ4_XS"; MODEL_STEM="Qwen4-35B-A3B-UD-IQ4_XS" ;;
        *)
          MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"; MODEL_INCLUDE="UD-Q6_K_XL/*,MTP/*"
          MODEL_SUBDIR="UD-Q6_K_XL"; MODEL_STEM="Qwen4-35B-A3B-UD-Q6_K_XL" ;;
      esac
      KV="${KV:-f16}"; CTX="${CTX:-376832}";;
    *)
      MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"; MODEL_INCLUDE="UD-IQ3_XXS/*,MTP/*"
      MODEL_SUBDIR="UD-IQ3_XXS"; MODEL_STEM="Qwen4-35B-A3B-UD-IQ3_XXS"
      KV="${KV:-q8_0}"; CTX="${CTX:-192000}";;
  esac
fi
export MODEL_REPO MODEL_INCLUDE MODEL_SUBDIR MODEL_STEM
export KV="${KV:-f16}" CTX="${CTX:-192000}"
# Default to the de-censored ("Heretic") LoRA for the Qwen4 profiles, because the
# whole point of this setup is running that tuned model. Set LORA_REPO="" to serve
# the stock model instead.
if [ -z "${LORA_REPO+x}" ]; then
  case "$MODEL_STEM" in
    Qwen4-*) LORA_REPO="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-GGUF"
             LORA_INCLUDE="lora/*"
             LORA_FILE="Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf" ;;
    *)       LORA_REPO="" ;;
  esac
fi
export LORA_REPO="${LORA_REPO:-}" LORA_INCLUDE="${LORA_INCLUDE:-}" LORA_FILE="${LORA_FILE:-}"
export ALIAS="${ALIAS:-qwen4-35b-heretic}"   # exact model id clients must send
export EXTRA_ARGS="${EXTRA_ARGS:---spec-type draft-mtp --spec-draft-n-max 3}"
export DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/colab-gguf-server}"          # relay

say "GPU=$GPU  model=$MODEL_SUBDIR  kv=$KV  ctx=$CTX"

# ------------------------------------------------------------- 1. session
# A dead session leaves relay/tunnel processes behind. They keep the local port
# bound and answer with Cloudflare 530 or an SSL EOF, which reads like a code bug.
# Clear them before creating anything so we always start from a known-good state.
if ! colab sessions 2>/dev/null | grep -q "$SESSION"; then
  if pgrep -f "colab-gguf-server/scripts/relay.py" >/dev/null 2>&1; then
    say "session '$SESSION' is gone; clearing stale relay so the port is free"
    pkill -f "colab-gguf-server/scripts/relay.py" 2>/dev/null || true
    sleep 1
  fi
fi

existing=$(colab sessions 2>/dev/null | grep -c "$SESSION" || true)
if [ "${existing:-0}" -gt 0 ]; then
  say "session '$SESSION' already exists, reusing"
else
  ok=0
  for attempt in 1 2 3 4 5; do
    say "creating '$SESSION' with GPU=$GPU (attempt $attempt)"
    out=$(colab new -s "$SESSION" --gpu "$GPU" 2>&1)
    if printf '%s' "$out" | grep -q "Session READY"; then ok=1; break; fi
    if printf '%s' "$out" | grep -q "rejected accelerator"; then
      die "your account has no quota for $GPU. Try: GPU=L4 ./start.sh"
    fi
    say "capacity unavailable (Colab 503), retry in $((attempt*20))s"
    sleep $((attempt*20))
  done
  [ "$ok" = "1" ] || die "could not get a $GPU session after 5 tries. Colab is busy; retry later or GPU=L4."
fi

say "waiting for runtime"
printf 'print("ping")\n' > /tmp/.cg_ping.py
colab exec -s "$SESSION" -f /tmp/.cg_ping.py >/dev/null 2>&1 || true
sleep 3

# --------------------------------------------------------------- 2. Drive
# Persisting the model on Drive makes restarts take minutes instead of a
# full re-download. Mount is best-effort: bootstrap falls back to HuggingFace.
if [ "${USE_DRIVE:-1}" = "1" ]; then
  say "mounting Google Drive (first time needs one browser approval)"
  timeout 240 colab drivemount -s "$SESSION" >/dev/null 2>&1 \
    && say "Drive mounted" \
    || say "Drive unavailable this run — bootstrap will fetch from HuggingFace"
fi

# ------------------------------------------------------------- 3. bootstrap
[ -f "$BOOT" ] || die "missing $BOOT"
say "uploading bootstrap"
colab upload -s "$SESSION" "$BOOT" /content/bootstrap.sh >/dev/null 2>&1 || true
# Do not trust upload's exit code: it has returned 0 while the file never landed,
# after which bootstrap ran a missing path and the run hung for 20 minutes.
printf 'import os;print("PRESENT" if os.path.exists("/content/bootstrap.sh") else "MISSING")\n' > /tmp/.cg_verify.py
uploaded=$(colab exec -s "$SESSION" --timeout 90 -f /tmp/.cg_verify.py 2>/dev/null | grep -oE "PRESENT|MISSING" | head -1)
[ "$uploaded" = "PRESENT" ] || die "bootstrap.sh did not land on the VM (upload reported success)"

# The bootstrap must fail loudly if the file is missing, not hang on a bare path.
printf 'import os,sys\nif not os.path.exists("/content/bootstrap.sh"):\n    print("bootstrap missing"); sys.exit(3)\n' > /tmp/.cg_pre.py

say "restoring model + starting server (first run downloads the model)"
ENVV=()
for v in MODEL_REPO MODEL_INCLUDE MODEL_SUBDIR MODEL_STEM LORA_REPO LORA_INCLUDE \
         LORA_FILE ALIAS CTX KV EXTRA_ARGS DRIVE_DIR VM_PORT PARALLEL; do
  ENVV+=(--env "$v=${!v}")
done

cat > /tmp/.cg_run.py <<'PY'
import subprocess
r = subprocess.run(["bash", "/content/bootstrap.sh"], capture_output=True, text=True, timeout=5400)
print(r.stdout[-12000:])
print(r.stderr[-4000:])
PY
OUT=$(timeout 5600 colab exec -s "$SESSION" --timeout 5400 -f /tmp/.cg_run.py "${ENVV[@]}" 2>&1)

URL=$(printf '%s' "$OUT" | grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" | head -1)
if [ -z "$URL" ]; then
  printf '%s\n' "$OUT" | tail -30
  if printf '%s' "$OUT" | grep -q "SERVER_READY_TUNNEL_FAILED"; then
    cat >&2 <<EOF
[start] The model server IS running on the VM, but Cloudflare would not issue a
[start] quick tunnel (rate limit / no uptime guarantee).

[start] Your options:
[start]   1. Wait ~5 minutes, then re-run ./start.sh (it reuses a live tunnel if present)
[start]   2. Use a named tunnel (stable, requires a free Cloudflare account):
[start]        colab exec -s $SESSION -- bash -lc 'cloudflared tunnel login'
[start]        cloudflared tunnel create colab-gguf
[start]        cloudflared tunnel run --url http://127.0.0.1:$VM_PORT colab-gguf
[start]   3. Skip the tunnel entirely and point a client at the VM URL Colab exposes
EOF
    exit 2
  fi
  die "bootstrap did not return a tunnel URL"
fi
say "tunnel: $URL"

KEY=$(printf '%s' "$OUT" | grep -oE 'API_KEY=sk-[A-Za-z0-9_-]+' | head -1 | cut -d= -f2)
if [ -z "$KEY" ]; then
  # fall back to reading the file straight from the VM
  cat > /tmp/.cg_key.py <<'PY'
try:
    print("K:" + open('/content/.api_key').read().strip())
except Exception:
    print("K:")
PY
  raw=$(colab exec -s "$SESSION" --timeout 90 -f /tmp/.cg_key.py 2>/dev/null)
  KEY=$(printf '%s\n' "$raw" | grep -oE '^K:sk-[A-Za-z0-9_-]+' | head -1 | cut -d: -f2)
fi
[ -n "$KEY" ] || die "could not obtain the API key from the VM"

# ------------------------------------------------------- 4. config + relay
mkdir -p "$CONFIG_DIR"
python3 - "$CONFIG" "$URL" "$KEY" "$PORT" "$ALIAS" <<'PY'
import json, sys, datetime
path, url, key, port, stem = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
json.dump({
    "base_url": url,
    "api_key": key,
    "port": int(port),
    "model": stem,
    "updated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
}, open(path, "w"), indent=2)
PY
say "wrote $CONFIG"

# Make the relay serve the new tunnel. Two supported setups:
#   (a) a permanent relay (install-local.sh: launchd/systemd) already holds the
#       port — it re-reads config.json per request, so nothing to restart;
#   (b) none is running — start one with nohup as a fallback.
# Tell them apart by which process owns the port, not by trying to bind blindly.
relay_owner=$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null | head -1 || true)
if [ -n "$relay_owner" ]; then
  say "port $PORT already served by pid $relay_owner (permanent relay) — reusing"
  # if it belongs to an OLD copy of relay.py, restart it so it picks up config now
  if ps -p "$relay_owner" -o command= 2>/dev/null | grep -q "relay.py"; then
    say "relay re-reads config.json per request; upstream is now $URL"
  else
    die "port $PORT is held by a non-relay process (pid $relay_owner). Set PORT=8081 or free it."
  fi
else
  # Prefer a supervised relay. `nohup ... &` dies with the invoking shell, which
  # left the port unbound while the client kept using a config that pointed at it
  # (surfaced as "Connection error" with no obvious cause). launchd/systemd keep
  # it alive across logins; fall back to nohup only if registration fails.
  say "installing relay as a supervised service (launchd/systemd)"
  if "$HERE/install-local.sh" >/dev/null 2>&1 \
     && lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    say "relay supervised on $PORT (survives shell exit and reboot)"
  else
    say "service registration unavailable; falling back to nohup"
    nohup python3 "$HERE/relay.py" > "$CONFIG_DIR/relay.log" 2>&1 &
    RELAY_PID=$!
    for _ in $(seq 1 10); do
      curl -s -o /dev/null --max-time 2 "http://127.0.0.1:${PORT}/v1/models" \
        -H "Authorization: Bearer $KEY" 2>/dev/null && break
      sleep 1
    done
    kill -0 "$RELAY_PID" 2>/dev/null || die "relay failed to start (see $CONFIG_DIR/relay.log)"
    say "relay pid $RELAY_PID -> $URL (not supervised; it dies with this shell)"
  fi
fi

# ------------------------------------------------------------ 5. verify e2e
say "verifying http://127.0.0.1:${PORT}/v1"
RESP=$(curl -s --max-time 300 "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d "{\"model\":\"$ALIAS\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ok\"}],\"max_tokens\":64}" 2>&1)

if printf '%s' "$RESP" | grep -q '"choices"'; then
  printf '%s' "$RESP" | python3 -c "
import sys,json
d=json.load(sys.stdin)
m=d['choices'][0]['message']
txt=(m.get('content') or m.get('reasoning_content') or '').strip().replace(chr(10),' ')
print('  reply:', txt[:80])
t=d.get('timings') or {}
if t.get('predicted_per_second'):
    print('  speed:', round(t['predicted_per_second'],1),'tok/s')
" 2>/dev/null
  say "running full chain health check"
  python3 "$HERE/healthcheck.py" || true
  warn_if_client_stale

  cat <<EOF

  READY

  OpenAI-compatible endpoint:
    base URL : http://127.0.0.1:${PORT}/v1
    api key  : ${KEY}
    model    : ${ALIAS}
    parallel : ${PARALLEL} slot(s) of $((CTX / PARALLEL)) tokens each

  Any OpenAI-compatible client can use these three values.
  Stop and release the GPU with:  ./stop.sh
EOF
else
  say "endpoint did not answer as expected:"
  printf '%s\n' "$RESP" | head -10
  exit 1
fi
