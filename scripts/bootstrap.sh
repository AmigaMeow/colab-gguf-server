#!/bin/bash
# ============================================================================
# Runs ON the Colab VM. Restores the model + binaries, starts llama-server,
# starts a cloudflared tunnel, prints TUNNEL_URL / API_KEY for the client.
#
# Driven by environment variables so the same file serves every GPU/tier:
#   MODEL_REPO      HF repo holding the GGUF           (default unsloth/Qwen4-35B-A3B-GGUF)
#   MODEL_INCLUDE   comma list of hf --include globs   (default UD-Q4_K_XL/*,MTP/*)
#   MODEL_SUBDIR    subdir of the repo on disk         (default UD-Q4_K_XL)
#   MODEL_STEM      gguf filename stem                 (default Qwen4-35B-A3B-UD-Q4_K_XL)
#   LORA_REPO       HF repo holding a LoRA (optional)
#   LORA_INCLUDE    comma list of hf globs for the LoRA
#   LORA_FILE       exact filename to pass to --lora   (optional)
#   CTX             context size                       (default 192000)
#   KV              KV cache type                      (default f16)
#   EXTRA_ARGS      extra llama-server flags           (default MTP block)
#   NGL             gpu layers                         (default 99)
#   PORT            llama-server port                  (default 8000)
#   DRIVE_DIR       persistence dir on mounted Drive   (default /content/drive/MyDrive/colab-gguf-server)
# ============================================================================
set -uo pipefail

DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/colab-gguf-server}"
LOCAL="/content"
PORT="${VM_PORT:-${PORT:-8000}}"
# Guard: Colab's own agent owns 8080 inside the VM. Binding it can never work
# and silently breaks the run, so refuse instead of failing obscurely later.
if [ "$PORT" = "8080" ]; then
  echo "[bootstrap] ERROR: port 8080 is owned by Colab's runtime agent inside the VM." >&2
  echo "[bootstrap]        Use VM_PORT=8000 (the client-facing port stays 8080 locally)." >&2
  exit 1
fi
CTX="${CTX:-192000}"
KV="${KV:-f16}"
NGL="${NGL:-99}"
# PARALLEL splits the context budget: -c is the TOTAL, divided across slots.
# Raising it SHRINKS each request's window, and a long agent prompt then fails
# with "request (N tokens) exceeds the available context size (N/slots tokens)".
#   parallel=1 -> one request gets the full window (default)
# Single-request speed is unaffected; concurrent requests each run slower but the
# total throughput improves (measured ~1.4x for 2, ~2.2x for 4).
PARALLEL="${PARALLEL:-1}"

MODEL_REPO="${MODEL_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
MODEL_INCLUDE="${MODEL_INCLUDE:-UD-Q4_K_XL/*,MTP/*}"
MODEL_SUBDIR="${MODEL_SUBDIR:-UD-Q4_K_XL}"
MODEL_STEM="${MODEL_STEM:-Qwen4-35B-A3B-UD-Q4_K_XL}"
MODEL_HOST_DIR="${MODEL_HOST_DIR:-$LOCAL/models/${MODEL_REPO#*/}}"

# The MTP draft head lives inside the main GGUF (blk.N.nextn.*), so
# --spec-type draft-mtp needs no -md. Verified on llama.cpp b13016+.
# n-max 2 measured ~12% faster than 3 (acceptance drops below 50% at 3).
EXTRA_ARGS="${EXTRA_ARGS:---spec-type draft-mtp --spec-draft-n-max 2}"

log() { echo "[bootstrap] $*"; }

# lazy mode helps only when RAM cannot hold the Engram table. On an 83GB Colab A100
# with a 21.8GB table it costs >60% throughput (GPU idles on page faults).
# Decide from actual RAM instead of hardcoding a value.
pick_lazy_mode() {
  local ram_gb table_gb
  ram_gb=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
  # Engram shard size, when present
  table_gb=$(find "$LOCAL/models" -name "*-00002-of-00002.gguf" -printf "%s\n" 2>/dev/null \
             | sort -rn | head -1 | awk '{printf "%d", $1/1073741824}')
  [ -z "$table_gb" ] && table_gb=12
  if [ "$ram_gb" -gt $((table_gb + 16)) ]; then echo "off"; else echo "on"; fi
}

# ---------------------------------------------------------------- 1. binaries
# CUDA binaries are compiled per compute capability and are NOT portable
# (L4=sm_89 vs A100=sm_80 -> hard crash in ggml_cuda_kernel_can_use_pdl).
gpu_cc() {
  local cc
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .')
  if [ -n "$cc" ]; then echo "$cc"; else echo "unknown"; fi
}

build_llama() {
  local cc="$1"
  log "building llama.cpp for sm_$cc (~10-15 min, one time per arch)"
  apt-get update -qq >/dev/null 2>&1
  apt-get install -y -qq build-essential cmake git curl libcurl4-openssl-dev >/dev/null 2>&1
  [ -d "$LOCAL/llama.cpp" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LOCAL/llama.cpp" >/dev/null 2>&1
  cd "$LOCAL/llama.cpp" || return 1
  cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$cc" >/dev/null 2>&1 || return 1
  cmake --build build --config Release -j"$(nproc)" \
    --target llama-server llama-cli >/dev/null 2>&1 || return 1
  mkdir -p "$LOCAL/bin"
  cp -f build/bin/llama-server build/bin/llama-cli "$LOCAL/bin/"
  chmod +x "$LOCAL/bin"/llama-*
}

restore_bins() {
  local cc; cc=$(gpu_cc)
  log "GPU compute capability: $cc ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"
  mkdir -p "$LOCAL/bin"

  if [ -x "$LOCAL/bin/llama-server" ] && [ -f "$LOCAL/bin/.arch" ] \
     && [ "$(cat "$LOCAL/bin/.arch")" = "$cc" ]; then
    log "binaries ready for sm_$cc"; return 0
  fi
  if [ -f "$DRIVE_DIR/bin/llama-server.sm$cc" ]; then
    log "restoring sm_$cc binaries from Drive"
    cp -f "$DRIVE_DIR/bin/llama-server.sm$cc" "$LOCAL/bin/llama-server"
    cp -f "$DRIVE_DIR/bin/llama-cli.sm$cc" "$LOCAL/bin/llama-cli" 2>/dev/null || true
    chmod +x "$LOCAL/bin"/llama-* 2>/dev/null
    echo "$cc" > "$LOCAL/bin/.arch"
    return 0
  fi
  if [ -x "$LOCAL/bin/llama-server" ] && "$LOCAL/bin/llama-server" --version >/dev/null 2>&1; then
    log "existing binary runs here, adopting"; echo "$cc" > "$LOCAL/bin/.arch"; return 0
  fi
  build_llama "$cc" || { log "ERROR: llama.cpp build failed"; return 1; }
  echo "$cc" > "$LOCAL/bin/.arch"
  mkdir -p "$DRIVE_DIR/bin"
  cp -f "$LOCAL/bin/llama-server" "$DRIVE_DIR/bin/llama-server.sm$cc" 2>/dev/null || true
  cp -f "$LOCAL/bin/llama-cli" "$DRIVE_DIR/bin/llama-cli.sm$cc" 2>/dev/null || true
  log "binaries built and cached for sm_$cc"
}

# ------------------------------------------------------------------ 2. models
main_gguf() { echo "$MODEL_HOST_DIR/$MODEL_SUBDIR/${MODEL_STEM}-00001-of-00002.gguf"; }

restore_models() {
  mkdir -p "$MODEL_HOST_DIR"
  local want; want=$(main_gguf)
  # Even when the model is cached, a requested LoRA may still be missing
  # (it is fetched separately and has changed versions before).
  if [ -f "$want" ]; then
    log "model already present"
    if [ -n "${LORA_REPO:-}" ] && [ -n "${LORA_FILE:-}" ] && ! find_lora >/dev/null; then
      log "LoRA missing, downloading from $LORA_REPO"
      pip install -q "huggingface_hub[cli]" 2>/dev/null
      local linc=(); IFS=',' read -ra lglobs <<< "${LORA_INCLUDE:-*}"
      for g in "${lglobs[@]}"; do linc+=(--include "$g"); done
      hf download "$LORA_REPO" "${linc[@]}" --local-dir "$LOCAL/models/$(basename "$LORA_REPO")" || \
        log "WARNING: LoRA download failed; serving the base model"
    fi
    return 0
  fi

  if [ -f "$DRIVE_DIR/models/$(basename "$MODEL_HOST_DIR")/$MODEL_SUBDIR/${MODEL_STEM}-00001-of-00002.gguf" ]; then
    log "restoring models from Drive"
    rsync -a "$DRIVE_DIR/models/" "$LOCAL/models/" && { log "Drive restore done"; return 0; }
    log "Drive restore failed; falling back to HuggingFace"
  fi

  log "downloading $MODEL_REPO ($MODEL_INCLUDE) from HuggingFace"
  pip install -q "huggingface_hub[cli]" 2>/dev/null
  local inc=(); IFS=',' read -ra globs <<< "$MODEL_INCLUDE"
  for g in "${globs[@]}"; do inc+=(--include "$g"); done
  hf download "$MODEL_REPO" "${inc[@]}" --local-dir "$MODEL_HOST_DIR" || return 1

  if [ -n "${LORA_REPO:-}" ]; then
    log "downloading LoRA from $LORA_REPO"
    local linc=(); IFS=',' read -ra lglobs <<< "${LORA_INCLUDE:-*}"
    for g in "${lglobs[@]}"; do linc+=(--include "$g"); done
    hf download "$LORA_REPO" "${linc[@]}" --local-dir "$LOCAL/models/$(basename "$LORA_REPO")" || true
  fi
  return 0
}

find_lora() {
  [ -z "${LORA_FILE:-}" ] && return 1
  local hit
  hit=$(find "$LOCAL/models" -name "$LORA_FILE" -print -quit 2>/dev/null)
  [ -n "$hit" ] && { echo "$hit"; return 0; }
  return 1
}

# -------------------------------------------------------------- 3. cloudflared
ensure_cloudflared() {
  command -v cloudflared >/dev/null 2>&1 && return 0
  if [ -f "$DRIVE_DIR/bin/cloudflared" ]; then
    cp -f "$DRIVE_DIR/bin/cloudflared" /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared; return 0
  fi
  curl -sL --max-time 180 -o /usr/local/bin/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /usr/local/bin/cloudflared
}

# ------------------------------------------------------------------ 4. server
ensure_api_key() {
  local KEY=""
  [ -f "$LOCAL/.api_key" ] && KEY=$(cat "$LOCAL/.api_key")
  if [ -z "$KEY" ] && [ -f "$DRIVE_DIR/.api_key" ]; then
    cp -f "$DRIVE_DIR/.api_key" "$LOCAL/.api_key"; KEY=$(cat "$LOCAL/.api_key")
  fi
  if [ -z "$KEY" ]; then
    KEY="sk-$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')"
    printf '%s' "$KEY" > "$LOCAL/.api_key"; chmod 600 "$LOCAL/.api_key"
    # Log to stderr: this function's stdout is captured as the key value, so any
    # log line written to stdout corrupts it (observed as --api-key "[bootstrap]...").
    log "generated new API key" >&2
  fi
  mkdir -p "$DRIVE_DIR" 2>/dev/null
  printf '%s' "$KEY" > "$DRIVE_DIR/.api_key" 2>/dev/null && chmod 600 "$DRIVE_DIR/.api_key" 2>/dev/null
  printf '%s' "$KEY"
}

start_server() {
  pkill -f llama-server 2>/dev/null; sleep 2
  # Colab's own agent listens on 8080 inside the VM, so never bind 8080 here.
  local BIN="$LOCAL/bin/llama-server"
  [ -x "$BIN" ] || { log "ERROR: no llama-server"; return 1; }
  local KEY; KEY=$(ensure_api_key)
  local M; M=$(main_gguf)
  local LORAARG=""
  if [ -n "${LORA_FILE:-}" ]; then
    local lf
    if lf=$(find_lora); then
      LORAARG="--lora $lf"; log "LoRA: $lf"
    else
      log "!!! WARNING: LORA_FILE=$LORA_FILE requested but not found."
      log "!!! Serving the BASE model (not de-censored). Check models dir."
    fi
  fi

  local LAZY="${LAZY_MODE:-$(pick_lazy_mode)}"
  log "lazy-mode=$LAZY (RAM $(awk '/MemTotal/{printf "%d GB",$2/1024/1024}' /proc/meminfo))"

  rm -f /content/server.log
  setsid "$BIN" \
    -m "$M" -c "$CTX" -ngl "$NGL" \
    -ctk "$KV" -ctv "$KV" \
    -ot per_layer_token_embd=CPU \
    --lazy-mode "$LAZY" --load-mode mmap \
    $EXTRA_ARGS $LORAARG \
    --api-key "$KEY" \
    -fa on --jinja \
    --host 127.0.0.1 --port "$PORT" \
    --alias "${ALIAS:-$MODEL_STEM}" --parallel "$PARALLEL" \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
    < /dev/null > /content/server.log 2>&1 &
  disown

  log "waiting for /health on :$PORT"
  for i in $(seq 1 120); do
    if curl -s --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
      log "server healthy (${i}x3s)"
      return 0
    fi
    sleep 3
  done
  log "ERROR: server never became healthy"
  tail -30 /content/server.log
  return 1
}

# ------------------------------------------------------------------ 5. tunnel
# trycloudflare rate-limits quick tunnels (HTTP 429 "Tunnelstore request failed")
# and these tunnels have no uptime guarantee. Never assume one attempt suffices.
reuse_live_tunnel() {
  local u
  u=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" /content/cf.log 2>/dev/null | head -1)
  [ -z "$u" ] && return 1
  # is that tunnel still up and pointing at our server?
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$u/health" 2>/dev/null)
  [ "$code" = "200" ] && { echo "$u"; return 0; }
  return 1
}

start_tunnel() {
  ensure_cloudflared || { log "ERROR: no cloudflared"; return 1; }

  # Reuse a still-healthy tunnel instead of asking Cloudflare for a new one.
  if u=$(reuse_live_tunnel); then
    log "reusing live tunnel"
    echo "TUNNEL_URL=$u"; return 0
  fi

  local attempt delay=15
  for attempt in 1 2 3 4 5; do
    pkill -f cloudflared 2>/dev/null; sleep 2
    rm -f /content/cf.log
    setsid cloudflared tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate \
      < /dev/null > /content/cf.log 2>&1 &
    disown

    local u=""
    for _ in $(seq 1 30); do
      u=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" /content/cf.log 2>/dev/null | head -1)
      [ -n "$u" ] && break
      grep -q "status 429" /content/cf.log 2>/dev/null && break
      sleep 2
    done

    if [ -n "$u" ]; then
      # make sure it actually routes to our server before declaring success
      for _ in $(seq 1 10); do
        [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$u/health" 2>/dev/null)" = "200" ] && break
        sleep 2
      done
      echo "TUNNEL_URL=$u"
      return 0
    fi

    if grep -q "status 429" /content/cf.log 2>/dev/null; then
      log "Cloudflare rate-limited quick tunnels (429); retry $attempt/5 in ${delay}s"
    else
      log "tunnel attempt $attempt failed; retry in ${delay}s"
    fi
    sleep "$delay"; delay=$((delay*2))
  done

  log "ERROR: could not provision a tunnel after 5 attempts."
  log "  trycloudflare is rate-limited and has no uptime guarantee."
  log "  Options: wait a few minutes and re-run, or use a named tunnel:"
  log "    cloudflared tunnel login && cloudflared tunnel create <name>"
  tail -12 /content/cf.log
  return 1
}

main() {
  restore_bins   || exit 1
  restore_models || exit 1
  ensure_cloudflared
  start_server   || exit 1

  # The server is healthy whether or not a tunnel can be created. Report them
  # separately so a Cloudflare limit does not look like a model failure.
  if start_tunnel; then
    echo "API_KEY=$(cat /content/.api_key)"
    echo "READY"
  else
    echo "API_KEY=$(cat /content/.api_key)"
    echo "SERVER_READY_TUNNEL_FAILED"
    exit 2
  fi
}

main
