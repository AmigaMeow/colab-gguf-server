---
name: colab-gguf-server
description: Run a large GGUF model (e.g. Qwen4-35B-A3B, 192K context, MoE + MTP speculative decoding) on a rented Google Colab GPU and expose a persistent OpenAI-compatible endpoint at http://127.0.0.1:8080/v1 for any AI client. Use when the user wants to self-host a big local/open model without owning a GPU, wants a private OpenAI-compatible base URL, or asks to reuse a Colab GPU for inference with models persisted on Google Drive.
license: MIT
---

# Colab GGUF Server

Turn a **rented Colab GPU** into a **persistent, OpenAI-compatible model endpoint**
on the user's own machine, with the model cached on Google Drive so restarts
don't re-download 25–40 GB.

This skill exists because the obvious approach fails in five specific ways. Every
non-obvious step below was learned by hitting the failure. Do not "simplify" them
away — see `references/pitfalls.md` for the evidence.

## What the user ends up with

```
http://127.0.0.1:8080/v1     <- fixed forever, never changes
Authorization: Bearer sk-...
model: Qwen4-35B-A3B-UD-Q4_K_XL
context: 192,000 tokens
```

Any OpenAI-compatible client (DeepSeek Harness, Cline, Continue, LangChain,
the `openai` SDK, plain curl) can use those three values. The upstream tunnel URL
changes on every run; a local relay hides that, which is why the base URL stays
fixed.

## Prerequisites — verify before doing anything

| Requirement | Check | If missing |
|---|---|---|
| Colab CLI installed | `command -v colab` | `uv tool install google-colab-cli` |
| Signed in to Google | `colab usage` prints a balance | run any `colab new`; it opens OAuth in the browser |
| Colab subscription with GPU | `colab new -s t --gpu L4` succeeds | Pro/Pro+ needed for L4/A100; free tier gets T4 |
| Compute units | `colab usage` — balance in units | `colab pay` opens the purchase page |
| `python3`, `curl` | `command -v python3 curl` | install from the OS package manager |

**Always run `colab usage` and report the balance and hourly rate to the user
before starting.** GPU time costs real money. On A100 this was measured at
~9.6 units/hr; L4 ~2 units/hr. Confirm the user is willing to spend before
creating a session, and tell them the `./stop.sh` command up front.

## Quick start

```bash
cd <this-skill>/scripts
./start.sh                # A100 40GB: Q4_K_XL, FP16 KV, 192K ctx
GPU=L4 ./start.sh         # L4 24GB: auto-switches to IQ3_XXS + q8_0 KV
./stop.sh --all           # release the GPU
```

`start.sh` is idempotent: it reuses an existing session, restores from Drive when
possible, and only downloads from HuggingFace on a cold start.

## Procedure (what the agent does, in order)

### 1. Preflight
Run the prerequisite checks above. Report balance + rate. Get consent to spend.

### 2. Choose the GPU tier
Ask the user, or pick by what their account allows. Availability is *not*
guaranteed — Colab returns `Service Unavailable` (503) when capacity is exhausted,
which is different from `rejected accelerator` (no quota).

| GPU | VRAM | RAM | Model tier that fits 192K | Relative cost |
|---|---|---|---|---|
| A100 40GB | 40 GB | 83 GB | `UD-Q4_K_XL` + FP16 KV | ~9.6 units/hr |
| L4 24GB | 22.5 GiB | 52 GB | `UD-IQ3_XXS` + q8_0 KV | ~2 units/hr |
| H100 | 80 GB | — | largest | high; often no quota |
| T4 | 15 GB | — | 4-bit, reduce `-c` | cheapest |

**`--high-mem` is silently ignored for L4** (single machine shape only). Don't
promise the user extra RAM on L4.

For a 503, retry with backoff — `start.sh` already does 5 attempts. If it keeps
failing, fall back to `GPU=L4`.

### 3. Start the session
```bash
colab new -s colab-gguf-A100 --gpu A100
```
If the user already has one, reuse it (`colab sessions`).

### 4. Persist on Google Drive (the whole point)
```bash
colab drivemount -s <session>          # first time: one browser approval
```
Store under `/content/drive/MyDrive/colab-gguf-server/`:

```
bin/llama-server.sm80, .sm89, cloudflared   # per-arch binaries
models/<repo>/<quant>/*.gguf                # the weights
.api_key
```

Drive measured **166 MB/s write, 1.9 GB/s read** — restoring a 29 GB model takes
minutes versus a full re-download. Drive is optional: if mount fails, bootstrap
falls back to HuggingFace automatically.

### 5. Build llama.cpp **for the right GPU architecture**
This is the single most expensive mistake. CUDA binaries are compiled per
compute capability and **are not portable**:

- L4 = `sm_89`, A100 = `sm_80`
- A binary built on L4 crashes on A100 with a segfault inside
  `ggml_cuda_kernel_can_use_pdl`

```bash
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --config Release -j$(nproc) \
  --target llama-server llama-cli
```

Get the number from `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`
and strip the dot (`8.0` → `80`). Takes ~10–15 min. `bootstrap.sh` caches binaries
as `llama-server.sm<cc>` on Drive so this is paid once per architecture.

### 6. Download the model
Prefer `hf download` with `--include` globs. Two files matter for Qwen4-style MoE
models:

- `*-00001-of-00002.gguf` — the backbone
- `*-00002-of-00002.gguf` — the **Engram n-gram embedding table** (20B params in a
  single `per_layer_token_embd.weight` tensor). It is *not* optional, and it is
  *not* a separate download you can skip — llama.cpp loads it by filename.

Sizes are listed in `references/models.md`.

### 7. Launch llama-server
```bash
llama-server -m ...00001-of-00002.gguf \
  -c 192000 -ngl 99 \
  -ctk f16 -ctv f16 \
  -ot per_layer_token_embd=CPU \
  --lazy-mode off --load-mode mmap \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --api-key "$KEY" -fa on --jinja \
  --host 127.0.0.1 --port 8000
```
Flag-by-flag rationale is in `references/flags.md`. Three rules that matter:

- **Never bind port 8080 on the VM** — Colab's own agent owns it. Use 8000.
  Keep the two ports distinct: `PORT` (local, client-facing, default 8080) and
  `VM_PORT` (inside the VM, default 8000). Exporting one value for both makes the
  server try to bind 8080 inside the VM and die.
- **MTP needs no `-md`** — the draft head (`blk.N.nextn.*`) is inside the main
  GGUF. `--spec-type draft-mtp` alone works. Passing `-md` pointing at a separate
  file needs another ~1.4 GB VRAM and often OOMs.
- **`-ot per_layer_token_embd=CPU` is required** to keep the 20B Engram table out
  of VRAM.
- **Pick `--lazy-mode` from actual RAM, never by copy-paste.** `on` pages the
  table from disk per lookup; on a machine whose RAM holds it this cost **63% of
  throughput** in testing (45 vs 75 tok/s) because the GPU idles on page faults.
  Use `off` when `RAM > table size + 16 GB`; `bootstrap.sh` computes this.
- **Prefer `--spec-draft-n-max 2`.** Draft acceptance falls with length (77% at 1,
  56% at 2, 41% at 3); n-max 3 measured 12% slower than 2. Tune from the
  `draft_n_accepted`/`draft_n` timings rather than assuming.

### 8. Expose it
```bash
cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate
```

**Treat tunnel creation as retryable, not as a step that succeeds once.**
Account-less `trycloudflare` tunnels are rate-limited (`429 Tunnelstore request
failed`) and have no uptime guarantee. `bootstrap.sh` reuses a tunnel that still
answers `/health`, and otherwise retries with exponential backoff (15 s → 240 s).
If every attempt fails, the model server is still fine — report that separately
(`SERVER_READY_TUNNEL_FAILED`) and offer a named Cloudflare tunnel as the stable
alternative. Do not let a tunnel limit look like a model failure.
Then run the **local** relay (`scripts/relay.py`) so the user's client keeps using
`http://127.0.0.1:8080/v1`. For a permanent relay that survives reboots, run
`scripts/install-local.sh` (launchd on macOS, systemd --user on Linux). The relay re-reads the tunnel URL from
`~/.config/colab-gguf-server/config.json` on every request, so a new tunnel needs
no client reconfiguration.

Set an API key. A `trycloudflare` tunnel is **publicly reachable**; without a key
you are serving an uncensored model to the internet.

### 9. Verify end to end, then report
Do not declare success on a `/health` 200 alone. Send a real chat completion
through the local relay and show the user the reply text and tok/s:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"...","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```

Note: these models emit `reasoning_content` before `content`. A tiny
`max_tokens` can be consumed entirely by reasoning and leave `content` empty —
that is not a failure. Ask for ≥200 tokens or disable thinking.

### 10. Sustaining vs stopping
Colab sessions idle out. The user must decide:

- **Keep it warm**: send periodic activity (any request to the endpoint keeps the
  kernel busy). Cost accrues the whole time.
- **Stop and resume later** (recommended for occasional use): `./stop.sh --all`.
  Re-running `./start.sh` restores from Drive in minutes.

**Never leave a session running unattended without telling the user what it
costs.** Also check `colab sessions` for leftovers — an abandoned second session
bills in parallel.

## Connect a client

Give the user these three values:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | from `~/.config/colab-gguf-server/config.json` |
| Model | e.g. `Qwen4-35B-A3B-UD-Q4_K_XL` |

**Set `maxTokens` to at least 16384 for thinking-mode models.** A thinking model
spends the budget on reasoning before writing any answer, so a small cap truncates
the visible reply and makes a good model look weak. Measured on Qwen4 with a
Heretic LoRA: reasoning alone reached 9359 characters, and at `maxTokens: 8192`
two of three runs ended with `finish_reason: "length"` and a half answer.

DeepSeek Harness (`~/.dsh/profiles/<profile>/cordis.patch.yml`):

```yaml
- id: llm-pi-ai
  config:
    providers:
      colab-gpu:
        apiKeyEnv: COLAB_GGUF_API_KEY        # add to ~/.dsh/.credentials.yaml refs
        displayName: Colab GPU
        api: openai-completions
        baseURL: http://127.0.0.1:8080/v1
        models:
          - id: Qwen4-35B-A3B-UD-Q4_K_XL
            contextWindow: 192000
            maxTokens: 16384        # NOT 8192: thinking needs room before content
            input: [text]
```

Generic OpenAI SDK:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-...")
print(c.chat.completions.create(
    model="Qwen4-35B-A3B-UD-Q4_K_XL",
    messages=[{"role": "user", "content": "hello"}],
).choices[0].message.content)
```

## Adapting to other models

Everything model-specific is an environment variable, so no script edits are
needed:

```bash
MODEL_REPO=bartowski/Some-Model-GGUF \
MODEL_INCLUDE="*Q4_K_M.gguf" \
MODEL_SUBDIR="" \
MODEL_STEM="Some-Model-Q4_K_M" \
CTX=32768 KV=f16 EXTRA_ARGS="" \
./start.sh
```

Drop `EXTRA_ARGS=""` when the model has no MTP head (most don't). Use
`profiles/` for saved configurations.

## Failure playbook

| Symptom | Cause | Fix |
|---|---|---|
| `rejected accelerator 'X'` | No quota for that GPU | Use a GPU your account has; `GPU=L4` |
| `Service Unavailable` (503) | Colab capacity exhausted | Retry with backoff, or fall back to L4 |
| Segfault in `ggml_cuda_kernel_can_use_pdl` | Binary built for another arch | Rebuild with `-DCMAKE_CUDA_ARCHITECTURES=<cc>` |
| `couldn't bind HTTP server socket ... 8080` | Colab agent owns 8080 | Use `PORT=8000` on the VM |
| `cudaMalloc failed: out of memory` | Model + KV + MTP exceed VRAM | Lower `CTX`, use `KV=q8_0`, or drop MTP |
| `colab ssh` returns 403 | Token authorizes only port forwarding | Use `colab exec`, not ssh |
| Background process dies right after `exec` | Colab reaps the process group | `setsid ... < /dev/null > log 2>&1 & disown` |
| `colab exec` hangs forever | A background child inherited stdout; Jupyter waits for EOF | Redirect child stdout to a file, never the cell's pipe |
| Tunnel 404 | Nothing listening on the VM port | Check `PORT` matches the `cloudflared --url` target |
| Client gets 401 | Key mismatch between config and server | Re-read `/content/.api_key` |
| `429 Tunnelstore request failed` | trycloudflare rate limit | Wait minutes, retry, or use a named tunnel |
| Server binds 8080 inside the VM | `PORT` exported instead of `VM_PORT` | Keep the two ports separate |
| `Address already in use` on 8080 locally | Permanent relay already running | Reuse it; restart only if it is not `relay.py` |
| launchd: `Operation not permitted` | TCC blocks `~/Downloads` | Run `install-local.sh` (installs under `~/.local/share`) |
| Answers look shallow / cut off | `max_tokens` eaten by thinking | Raise to >=16384, or `reasoning_effort: low`, or disable thinking |
| Slower after enabling a LoRA | Adapter evaluated every forward pass | Expected: ~30% on MoE; drop the LoRA if you do not need the tuning |
| Model feels weak though specs look fine | Large quant left VRAM idle | Fill the card: A100 40GB should run Q6_K_XL, not Q4_K_XL |

## Files

```
scripts/start.sh      local: session + Drive + bootstrap + relay + verify
scripts/stop.sh       local: release the GPU (use --all)
scripts/bootstrap.sh  VM: binaries + model + llama-server + tunnel
scripts/relay.py      local: 127.0.0.1:8080 -> current tunnel
references/pitfalls.md  the seventeen failures, with evidence
BENCHMARKS.md           measured throughput, accuracy, and rejected configs
references/flags.md     every llama-server flag explained
references/models.md    Qwen4 GGUF repos, sizes, archetypes
profiles/             saved configs (env-var JSON), e.g. qwen4-a100.json
```

## Safety

- Prefer an API key always; a public tunnel exposes the endpoint to the internet.
- Some GGUF variants are deliberately de-censored ("Heretic"/"abliterated").
  Note this to the user; don't silently serve them to third parties.
- Report real cost: `colab usage` before and after.
- Do not leave a paid GPU running when the user believes it is stopped.
