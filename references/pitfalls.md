# Pitfalls — the five failures that justify every odd-looking step

All of these were hit and diagnosed on a real run: Colab L4 then A100,
llama.cpp b13016+, Qwen4-35B-A3B UD-Q4_K_XL, December 2026.
Each entry states the symptom, the wrong assumption, and the actual cause.

---

## 1. Port 8080 is already taken on the Colab VM

**Symptom**

```
E srv start: couldn't bind HTTP server socket, hostname: 0.0.0.0, port: 8080
E srv server_run_i: exiting due to HTTP server error
```

**Wrong assumption:** 8080 is a free port, and the Colab session URL
(`https://8080-<vm>.colab.dev`) is merely *derived* from it.

**Actual cause:** the inverse. A node process inside the VM already listens on
8080 — it is Colab's own runtime agent, and the session URL is its proxy. Binding
8080 can never work.

```console
$ ss -ltn | grep 8080
LISTEN 0 511 *:8080 *:* users:(("node",pid=7,fd=22))
```

**Fix:** bind `127.0.0.1:8000` on the VM; expose 8080 only on the *local* machine
via the relay. That is also why the relay exists beyond hiding the tunnel URL: the
client-facing port and the VM-side port are different ports.

---

## 2. `colab ssh` returns 403 and cannot be fixed

**Symptom**

```
[colab] Forbidden (HTTP 403): the server refused this request; the runtime-proxy
token may lack permission for this action. (A runtime without SSH enabled returns
404, not 403.)
```

The message is precise: 404 would mean "no SSH", 403 means "token says no".

**Diagnosis:** the session token is a JWT. Decoding its payload shows what it is
allowed to do:

```json
{"aud": "<vm-id>", "exp": 1796491240, "port": 8080}
```

There is a `port` claim and no SSH scope. The token authorizes proxying to one
port, nothing else.

**Fix:** don't use SSH. Use `colab exec` for commands and a tunnel
(cloudflared) for HTTP exposure. `colab ssh --proxy-mode` is a WebSocket stdio
bridge for OpenSSH, not a way to add a scope you lack.

---

## 3. Background processes are killed when `colab exec` returns

**Symptom:** a build or server started with `nohup ... &` is gone on the next
call; the log file was never created.

**Wrong assumption:** `nohup` detaches enough.

**Actual cause:** `colab exec` runs the cell inside the Jupyter kernel. When the
cell finishes, the kernel tears down the process group. `nohup` only ignores
SIGHUP; it does not change process-group ownership.

**Fix:** start a new session and detach the whole group, with all three stdio
streams redirected away from the kernel:

```bash
setsid bash -c '...' < /dev/null > /content/build.log 2>&1 &
disown
```

The `< /dev/null` and explicit file redirect are load-bearing — see the next item.

**Verify it worked** by writing a heartbeat to a file and checking it from a
*separate* `colab exec` call. A process that survives one call but not two means
the detaching is still wrong.

---

## 4. `colab exec` hangs forever on a background child holding stdout

**Symptom:** one `colab exec` never returns. Every later `colab exec` against the
same session also blocks, for minutes, until manually killed. The kernel looks
dead but `colab status` still reports `IDLE`.

**Actual cause:** if a backgrounded child inherits the cell's stdout pipe, the
Jupyter protocol keeps waiting for EOF on that pipe. The cell cannot complete
because a descendant still holds the write end open.

**Fix:** never let a background child inherit the cell's stdio —
`< /dev/null > own.log 2>&1`. If already stuck, kill the *local* exec process and
retry; the remote side usually recovers. `colab restart-kernel` is the sledgehammer
that also works but loses variables (which is fine here, since everything lives on
disk).

**Corollary:** do not run two `colab exec` calls concurrently against one session.
The kernel services one request at a time; the second queues behind the first and
both appear to hang.

---

## 5. CUDA binaries are not portable across GPU generations

**Symptom:** the binary starts, begins loading the model, then dies:

```
E current device: 0, in function ggml_cuda_kernel_can_use_pdl at ggml-cuda.cu:977
E cudaFuncGetAttributes(&attr, kernel)
# ... segfault backtrace ...
```

A binary built the previous day on an L4 crashed immediately on an A100.

**Wrong assumption:** "llama.cpp is a binary, the VM has CUDA, so it will run."

**Actual cause:** CUDA device code is compiled per compute capability.
`llama.cpp`'s CMake defaults may target the build-time GPU only.

| GPU | Compute capability |
|---|---|
| A100 | 8.0 → `sm_80` |
| L4 | 8.9 → `sm_89` |
| H100 | 9.0 → `sm_90` |
| T4 | 7.5 → `sm_75` |

The failing function is a Programmatic Dependent Launch kernel probe, which asks
the driver for attributes of a kernel that does not exist in this binary's SASS
for that architecture.

**Fix:** set the architecture explicitly at configure time.

```bash
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')"
```

`bootstrap.sh` names cached binaries `llama-server.sm<cc>` on Drive and records the
arch in `/content/bin/.arch`, so mixed local caches cannot silently reuse the wrong
one. Rebuilding costs ~10–15 min, once per architecture.

---

## Bonus: `colab exec` output is not clean stdout

The CLI prints an update banner on stderr *and* a version notice that can land in
captured output:

```
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
```

Parsing a value out of `colab exec` output by naive `tr -d '[:space:]'` produced a
key like `[colab]Anewversion...sk-FNnh...` — a corrupted API key that surfaced later
as a 401.

Two defenses, both applied in `start.sh`:

1. Silence the banner: set `"enable_update_check": false` in
   `~/.config/colab-cli/settings.json`.
2. Parse with a delimiter and validate the shape:
   `grep -oE 'API_KEY=sk-[A-Za-z0-9_-]+'` rather than taking the whole output.

---

## Bonus: `--high-mem` does nothing for L4

Documented in the CLI itself: *"Ignored for accelerators that only offer a single
shape (L4, v5e1, v6e1)."* An L4 runtime is 52 GB RAM regardless. Don't plan a
workload around a high-memory L4.

## Bonus: VRAM math for hybrid MoE architectures

Naive KV math assumes every layer is a normal attention layer and badly
overestimates. Qwen4-35B-A3B is a hybrid: 40 layers, but only **10** are sparse
attention (the other 30 are Gated DeltaNet linear attention with a constant-size
recurrent state, not a growing KV cache).

```
KV bytes/token = n_attention_layers * 2 (K,V) * n_kv_heads * head_dim * bytes
               = 10 * 2 * 2 * 256 * 2 = 20.0 KB/token at FP16
```

At 192K that is 3.93 GB FP16 (2.09 GB at q8_0), versus ~15.7 GB if you wrongly
multiply by all 40 layers. Read the architecture config before concluding a
context size is impossible: for this model, 192K fits on a 24 GB card as long as
the Engram table is offloaded.

---

## 6. trycloudflare quick tunnels are rate-limited and ephemeral

**Symptom**

```
INF Requesting new quick Tunnel on trycloudflare.com...
quick tunnel provisioning failed with status 429: [10000] Tunnelstore request failed
```

Repeated start/stop cycles in a short window exhaust the quick-tunnel quota.
Cloudflare only provisions an account-less tunnel after confirming this is
experimental use, and the tunnel has no uptime guarantee.

**Fix:** do not treat tunnel creation as a single-shot step.

1. **Reuse a live tunnel** — if an existing `*.trycloudflare.com` host answers
   `/health` with 200, keep it instead of requesting another.
2. **Retry with exponential backoff** — 15 s, 30 s, 60 s, 120 s, 240 s across five
   attempts. Rate limits clear on the order of minutes.
3. **Never fail the whole run for it** — the model server is fine; only exposure
   failed. Report `SERVER_READY_TUNNEL_FAILED` and give the user the choice of
   waiting, or creating a named tunnel (needs a free Cloudflare account):
   `cloudflared tunnel login && cloudflared tunnel create <name>`.

**Also note:** deleting a process does not revoke a tunnel instantly, so rapid
restarts pile up tunnels rather than replacing them.

---

## 7. Two different ports, and confusing them breaks the server

Local relay port and in-VM server port serve opposite ends of the same path:

```
client -> 127.0.0.1:8080 (local) -> tunnel -> 127.0.0.1:<VM_PORT> (in the VM)
```

A single `PORT` variable exported to the VM makes llama-server bind the *client*
port inside the VM, which is 8080 — already owned by Colab's agent. The observed
failure:

```
E srv start: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080
```

Keep them as two variables (`PORT` local, `VM_PORT` in-VM; default 8000) and add a
hard guard in `bootstrap.sh` that refuses `PORT=8080`.

---

## 8. A permanent relay and a one-shot relay can collide

With a launchd/systemd relay already serving `127.0.0.1:8080`, `start.sh` blindly
starting another one gets `Address already in use` — which looks like a failure but
is actually the desired state.

`start.sh` now inspects the port owner first:

- a live `relay.py` process → reuse it; it re-reads `config.json` per request, so it
  immediately serves the new tunnel;
- some other process → fail clearly and suggest `PORT=8081`.

**macOS extra:** launchd cannot read scripts under `~/Downloads`, `~/Desktop`, or
`~/Documents` (TCC protection) — it reports `Operation not permitted`. Install the
relay copy into `~/.local/share/colab-gguf-server/`, which is what
`install-local.sh` does.

---

## 9. Truncated answers look exactly like a weak model

**Symptom:** the assistant's replies feel shallow, cut off mid-sentence, or stop
after a header. Users reasonably conclude the quantisation or the model is bad.

**Actual cause:** thinking-mode models spend `max_tokens` on reasoning FIRST.
Qwen4 defaults to `reasoning_effort="high"`, and a de-censored (LoRA) build
reasons notably longer than the base model. Measured on one identical prompt:

| Build | reasoning length | content length | finish |
|---|---|---|---|
| base Q4_K_XL | 2648–4732 chars | 2750–3411 chars | `stop` |
| + Heretic LoRA | **3060–9359 chars** | 1981–3805 chars | **`length` 2/3 runs** |

With `maxTokens: 8192` the reasoning consumed the whole budget and the visible
answer was cut in half. The API even says so — `finish_reason: "length"` — but a
UI that only renders the text makes it look like a capability problem.

**Fix:** budget for reasoning explicitly.

- Set client `maxTokens` to **16384 or more** for thinking mode. 8192 is not
  enough for a long explanation on a LoRA build.
- Or lower the effort: `reasoning_effort: "low"` cut reasoning from ~4300 to
  ~2400 chars in testing, with the answer still complete.
- Or disable thinking entirely for latency-sensitive use (see the Qwen card's
  non-thinking sampling values; they differ from the thinking-mode ones).

**Diagnostic:** always read `finish_reason` and the `reasoning_content` length,
not just the answer text. `finish_reason == "length"` means truncation, and no
amount of quantisation tuning will fix it.

---

## 10. LoRA adapters cost ~30% throughput on MoE models

**Symptom:** after enabling a LoRA the model feels slower, with no obvious cause;
GPU clocks and VRAM look healthy.

**Measured** (A100, Q4_K_XL, identical prompt, same server flags):

| | generation speed |
|---|---|
| base, no LoRA | 100–111 tok/s |
| + Heretic v2 LoRA | 70–74 tok/s |

The adapter matrices are evaluated on every forward pass, and llama.cpp's LoRA
path for this MoE architecture is not free. This is a **speed** cost, not an
accuracy cost — an objective 5-question benchmark (arithmetic, percentage,
Python semantics, exponentiation, binary conversion) scored **5/5 for both** the
base and the LoRA build.

**Implication:** choose deliberately. A LoRA buys behaviour changes, not
capability. If you do not need the tuning, the base model is ~40% faster with the
same measured accuracy.

---

## 11. Leaving VRAM unused is a silent quality loss

The A100 40GB has 40,960 MiB. The Q4_K_XL profile used 30.1 GB, leaving ~10 GB
idle — enough to have run **Q6_K_XL (30.45 GB weights + 3.93 GB KV + buffer =
35.9 GB)** instead.

Pick the quantisation that fills your card, not the one that felt safe:

| Card | Usable | Sensible default |
|---|---|---|
| L4 24GB | 22.5 GiB | UD-IQ3_XXS + q8_0 KV |
| A100 40GB | 40 GiB | **UD-Q6_K_XL + f16 KV** |
| H100 80GB | ~79 GiB | UD-Q8_K_XL |

Measured on the A100, Qwen4 + Heretic LoRA, 192K context:

| Quant | shard1 | VRAM used | Gen speed | Quality |
|---|---|---|---|---|
| UD-Q4_K_XL | 24.72 GB | 30.1 / 40.4 GB | 70–74 tok/s | 5/5 easy |
| **UD-Q6_K_XL** | **30.45 GB** | **35.3 / 40.4 GB** | **50–52 tok/s** | **5/5 easy, 7/7 hard** |

Q6 costs ~30% throughput versus Q4 and buys measurably better reasoning on
multi-step problems (the "5 machines make 5 parts in 5 minutes" trap, anagram
reversal, log/summation). Fill the card if quality matters; stay on Q4 if
latency does.

Note the Q6 Engram shard is **21.76 GB**, not the 11.52 GB used by the
IQ3/IQ4 tiers — the n-gram table is stored at the same Q6 precision. Budget for
it on disk, though `-ot per_layer_token_embd=CPU` keeps it out of VRAM.

Verify with `nvidia-smi` before and after launch; the compute buffer and CUDA
context take ~1.5–2 GB beyond the weight file sizes.

---

## 12. `--lazy-mode on` is the single biggest performance mistake here

**This one cost 63% of throughput and looked like a slow GPU.**

`--lazy-mode on` makes llama.cpp page huge tensors (the Engram n-gram table) in
from the mmapped file per lookup instead of keeping them resident. It is the right
call when RAM cannot hold the table. On a Colab A100 with **83 GB RAM and a
21.76 GB table, it is pure loss.**

Measured, identical model and prompt, 192K context, Q6_K_XL + LoRA:

| lazy-mode | speed |
|---|---|
| `on` | **44.9 – 46.5 tok/s** |
| `off` | **75.2 – 75.7 tok/s** |

Evidence it was IO, not compute:

- GPU utilization sampled during generation was **0% most of the time**, spiking
  to 44–61% only occasionally
- CPU showed **20–29% `wa` (IO wait)**
- raw direct disk read of the Engram shard: **272 MB/s**

The GPU was idle waiting for pages.

**Rule:** enable lazy mode only when `RAM < tensor size`. The Engram table for
Qwen4 is 11.5 GB (IQ3/IQ4 tiers) or 21.8 GB (Q6 tier). Check with `free -g`
before deciding. Pre-warming the file into page cache (`cat file > /dev/null`)
helps mmap, but `--lazy-mode off` is what actually removes the stalls.

`--load-mode none` (load fully into RAM instead of mmap) measured *slower*
(81.9–80.0 vs 83.9–79.2 tok/s) and took **174 s to start** versus 13 s. Not worth
it when mmap plus page cache already gives the same effect.

---

## 13. MTP draft length: more is not better

`--spec-draft-n-max` controls how many tokens the MTP head proposes per step.
Acceptance rate falls as the draft gets longer, so the optimum is lower than
intuition suggests. Measured with lazy mode off, Q6_K_XL + LoRA:

| `--spec-draft-n-max` | speed | draft acceptance |
|---|---|---|
| 1 | 78.5 / 77.6 tok/s | 77% |
| **2** | **83.7 / 81.7 tok/s** | **56%** |
| 3 | 74.0 / 73.3 tok/s | 41% |
| 5 | 63.9 / 66.1 tok/s | 25% |

**n-max 2 is the sweet spot** for this model. The earlier default of 3 was 12%
slower. Acceptance rate is the signal: once it drops below ~50%, extra draft
tokens are wasted work.

Use the `draft_n` / `draft_n_accepted` fields in the response `timings` to tune
this per model rather than copying a number.

---

## 14. Final configuration, and what each change was worth

Same A100 40GB, Qwen4-35B-A3B Q6_K_XL + Heretic v2 LoRA, 192K context:

| Step | tok/s | Gain |
|---|---|---|
| initial (`lazy on`, n-max 3) | 45 | — |
| `--lazy-mode off` | 75 | +67% |
| + `--spec-draft-n-max 2` | **83** | +11% |
| p50 observed across a 15-prompt run | **80–105** | — |
| (reference) no LoRA, same flags | 107 | +29% more |

So a de-censored build costs ~22% versus the base model once everything else is
tuned — much less than the 30% seen before fixing lazy mode, because the LoRA
penalty and the IO penalty were being conflated.

**Order of tuning:** lazy mode (biggest) -> MTP draft length -> quantisation ->
LoRA on/off -> context size. Do not touch quantisation first; it was never the
bottleneck.

---

## 15. Switching models fails with `no adapter registered for provider "<old>"`

**Symptom** — the model switch itself is rejected:

```
Cannot switch to qwen4-l4/qwen4-35b-heretic: context compaction failed:
no adapter registered for provider "open". The previous request model is
preserved; retry or select a model with a larger context window.
```

Note the two names disagree: the switch targets `qwen4-l4`, but the error names
`open`. That is the clue.

**Cause.** On a model switch, the compaction engine first shrinks the history so it
fits the new window. The summarizer picks its model in this order
(`dsh-compaction-basic`):

```js
const target = configured ?? latest ?? agentTarget;
```

`configured` is only set when the plugin's own `summarizationProvider` /
`summarizationModel` are configured. Otherwise it falls back to `latest` — the
provider recorded in the session's *previous* request header. If that provider was
removed from the profile (here: a retired tunnel named `open`), its adapter is no
longer registered and the switch aborts. The model is fine; compaction is what
failed.

**Fix that does NOT work here.** Adding a top-level `compaction-basic` entry with
`summarizationProvider`/`summarizationModel` looks right and is silently ignored:

- `dsh-base` declares `compaction-basic` with no config,
- `dsh-web-app` **disables** it (`- id: compaction-basic` / `disabled: true`),
- the agent **preset** re-mounts its own copy inside an isolated `compaction`
  group — and that copy is the one that runs.

A profile patch cannot reach inside a preset group, and the preset files live in
`app.asar`. `cordis_inspect` confirms it: the row stays `status: "inactive"`.

**This is a two-stage fix; missing the second stage just changes the error.**

Stage 1 — the provider name must exist. `NO_ADAPTER` comes from
`ctx.llm.registration(provider)`:

```js
registration(provider) {
  const registration = this.adapters.get(provider);
  if (!registration) throw new LlmError(`no adapter registered for provider "${provider}"`, "NO_ADAPTER");
```

Stage 2 — the *model id* recorded in history must also be served upstream.
Re-declaring the provider against a hosted gateway that no longer offers the
retired id replaces the first error with the second:

```
503 model_not_found: 分组 cn 下模型 qwen3.8-flash-next-uncensored-q4 无可用渠道
```

So a hosted endpoint cannot host a compatibility route for a model that was
withdrawn. Point it at something that does not validate the model field.

**Fix that works: route the legacy provider at llama-server.** It ignores `model`
entirely and serves whatever is loaded, so any historical id resolves:

```yaml
open:
  apiKeyEnv: QWEN4_L4_API_KEY
  api: openai-completions
  baseURL: http://127.0.0.1:8080/v1   # local llama-server
  models:
    - id: qwen3.8-flash-next-uncensored-q4   # retired upstream, fine here
      contextWindow: 131072
      maxTokens: 8192
    - id: qwen4-35b-heretic
```

Verified: posting `model: qwen3.8-flash-next-uncensored-q4` to the local endpoint
returns a normal completion whose `model` field reads back `qwen4-35b-heretic`.

Trade-off: this route only works while the local server is up. If it is down,
compaction of those old sessions fails again — acceptable, because the alternative
is editing the preset inside `app.asar`.

Verify the host is reachable before relying on it — a dead summarizer turns every
model switch into a hard failure:

```bash
curl -s -o /dev/null -w '%{http_code}\n' https://api.tokavia.com/v1/models \
  -H "Authorization: Bearer $TOKAVIA_API_KEY"
```

**Where the row lives.** `compaction-basic` is declared by the `@deepseek-ai/dsh-base`
bundle with no config; adding an entry with the same `id` in the profile's
`cordis.patch.yml` overrides it. Restart the app for the patch to take effect.

---

## 16. Q8 buys no accuracy over Q6 — measure before paying for it

Tempting assumption: higher quantisation = higher accuracy, so buy the biggest one
that fits. On a 40 GB card Q8_K_XL (40.53 GB shard1) does not fit whole, but it
*can* be run by pushing some MoE expert layers to system RAM with `--n-cpu-moe`.

Measured, same 21-question benchmark that Q6 scored 21/21 on:

| Config | Score (thinking on) | Speed |
|---|---|---|
| Q6_K_XL, all on GPU | **21/21** | **80–105 tok/s** |
| Q8_K_XL, `--n-cpu-moe 8` | **21/21** | 53.8–54.9 tok/s |
| Q8_K_XL, `--n-cpu-moe 12` | not run | 44.3–44.9 tok/s |
| Q8_K_XL, `--n-cpu-moe 16` | not run | 39.0–41.3 tok/s |

**No accuracy gain, half the speed.** Q6 is already at the saturation point for
this model on this benchmark: the remaining errors are reasoning slips (a
ball-doubling puzzle answered 2 instead of 1), not quantisation noise.

Also note the startup cost: `--n-cpu-moe 8` took **186 s** to load versus 13–14 s
at 12/16, because 8 leaves too little slack and pages thrash during init.

**Rule:** quantisation is the *last* thing to raise, not the first. Fix cheap
things first (lazy mode, MTP draft length, context size), then measure whether
accuracy is actually quantisation-limited before spending VRAM and throughput on
a bigger file. Here it was not.

---

## 17. A complex tool schema breaks every request — including compaction

**Symptom** — 500 from llama-server, and the model switch aborts:

```
context compaction failed: 500: {"code":500,
"message":"JSON schema error at #/properties/adds/items/properties/mask/anyOf/0/
anyOf/0/properties/nodes/items/oneOf/7/properties/parameters/properties/points/
items/properties/in/items: false schema is not supported","type":"server_error"}
```

Nothing about provider routes or model ids — this is llama.cpp refusing a **tool
definition**.

**Cause.** llama.cpp compiles the request's tool schemas into a grammar. It does
not support the `false` schema (the JSON Schema convention for "this array must be
empty"), and it rejects `anyOf`-nested constructs it cannot lower. Here the
offending node came from ChatCut's `edit_item` mask parameter.

DSH's own supported subset is narrower still:

```
type / oneOf / properties / required / additionalProperties / items / enum / const
+ annotations (description, title, ...)
```

`anyOf` is not in `CONSTRAINT_KEYWORDS` at all. **But DSH validates only output
schemas** (`assertSupportedJsonSchema` is called for tool *output*), so an
oversized incoming MCP *parameter* schema passes straight through to the model
server.

**Why it appears late.** Simple prompts carry no tools and work fine. Compaction
sends the full tool list, so it trips first — which makes it look like a
compaction bug.

**Fixes, in order of preference:**

1. **Disable the offending MCP server.** One broken tool schema poisons every
   request that carries the tool list. In the profile patch:

   ```yaml
   - id: chatcut-desktop-mcp
     name: "@deepseek-ai/dsh-mcp-client"
     disabled: true
     config: { ... }
   ```

2. **Use a hosted model for sessions that need those tools**, and keep the local
   GGUF for plain chat. A hosted API does not build a grammar, so it tolerates the
   schema.

3. **Fix the tool schema** upstream — replace `items: false` with
   `maxItems: 0`, and replace `anyOf` with `oneOf` plus a discriminant.

**Reproduction** for confirming the cause without the real tool:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"x","messages":[{"role":"user","content":"hi"}],"max_tokens":20,
       "tools":[{"type":"function","function":{"name":"bad","description":"t",
       "parameters":{"type":"object","properties":{"p":{"anyOf":[{"type":"object",
       "properties":{"pts":{"type":"array","items":{"type":"object","properties":
       {"in":{"type":"array","items":false}}}}}}]}}}}}]}'
```

Returns the same `false schema is not supported` 500.

**Diagnostic tip:** when llama-server 500s, grep its log for the schema path —
it names the exact property, which identifies the responsible tool:

```bash
colab exec -s SESSION <<< "import subprocess;print(subprocess.open('/content/server.log').read())" | grep -i schema
```

---

## 18. Bigger quantisation is slower here, and `--parallel 2` is a trap

After the tuning in §12–§13 the remaining question was where to spend the
40 GB of VRAM. Three options were measured on the same A100, same prompt,
same flags otherwise.

### Q6_K_XL vs IQ4_XS

| Weights | VRAM used | Speed |
|---|---|---|
| UD-Q6_K_XL (30.45 GB) | 35.3 / 40.4 GB | 78.9–81.7 tok/s |
| **UD-IQ4_XS (20.52 GB)** | **26.0 / 40.4 GB** | **83.1–86.5 tok/s** |

IQ4_XS is **faster** and frees 9.3 GB. Accuracy was indistinguishable on two
separate 15-question sets — both scored 15/15 on each, including the classic traps
(bat-and-ball, lily pad, snail in a well, 5 machines). A 30-question sample is not
enough to resolve a sub-1-point quantisation difference, but it is enough to say
the perceived quality gap does not justify the VRAM.

**Q6 wastes memory here**: its Engram table is 21.76 GB versus 11.52 GB for the
IQ4 tier, so `-ot per_layer_token_embd=CPU` has to move twice as much data.

### Full-GPU placement does not help

With IQ4_XS the whole model *fits* in VRAM (20.52 + 11.52 + KV + buffer ≈ 37 GB),
so the `-ot ... =CPU` offload can be dropped. Measured:

| Placement | Startup | Speed |
|---|---|---|
| PLE to CPU | 99 s (cold) | 83.1–86.5 tok/s |
| PLE on GPU | 9 s (warm) | 81.4–84.8 tok/s |

No gain. The Engram lookup is not the bottleneck once `--lazy-mode` is off; moving
it into VRAM only competes for the same bandwidth.

### Very long context is not free either

Attempting 512K context with `-ctk q8_0` (≈10.5 GB of cache) exceeded the load
timeout — the KV cache allocation makes startup minutes long, not seconds. 192K
loads in 9 s. Do not size context from arithmetic alone; measure the load.

### `--parallel 2` destroys single-user throughput

| Config | Single request | Notes |
|---|---|---|
| `--parallel 1`, 192K | **5.3 s, 83 tok/s** | |
| `--parallel 2`, 96K per slot | **44.3 s, 9 tok/s** | 8× worse |

Splitting the context into slots makes each request thrash a smaller KV region.
Only use `--parallel > 1` for many short concurrent requests, and expect to cut
`-c` accordingly.

### Which one to pick

The measurements above say IQ4_XS wins on throughput and VRAM, and that a
30-question set cannot separate the two on accuracy. **That is not the same as
saying they are equal.** 4-bit quantisation is known to drift more at long
context, and these profiles target 192K, where errors accumulate over the window.

- **Quality-first (default here): Q6_K_XL.** Costs ~4 tok/s and 9 GB of VRAM.
- **Throughput-first: `QUANT=IQ4_XS ./start.sh`.** 26 GB, 83–86 tok/s, fine for
  short and medium prompts.

Be honest about the resolution limit when reporting this: 30 questions can rule
out a large gap, not a sub-point one.

### Reference configuration (IQ4_XS, throughput tier)

```
-m UD-IQ4_XS-00001-of-00002.gguf
-c 192000 -ngl 99 -ctk f16 -ctv f16
-ot per_layer_token_embd=CPU
--lazy-mode off --load-mode mmap
--spec-type draft-mtp --spec-draft-n-max 2
--parallel 1
```

26 GB of 40 GB used, 82–86 tok/s, 9 s warm start. The 14 GB left over is headroom
for long-context KV growth, not waste.

---

## 19. Cloudflare 524 on long thinking responses — stream, do not shorten

**Symptom**

```
524 origin_response_timeout
The origin web server did not return a complete response within the
120-second Proxy Read Timeout window.
```

The origin (llama-server) is healthy: `/health` returns `ok` and the GPU is busy.
The request simply takes longer than Cloudflare's proxy will wait.

**Cause.** A `trycloudflare` quick tunnel caps *time without a complete response*
at 120 s (`Proxy Read Timeout`, not configurable on the free tier). A thinking
model generating a long answer easily exceeds it — one measured run produced
12,334 characters of reasoning with the visible answer not yet started.

**Wrong fix:** lowering `maxTokens`. It shortens the request but then truncates
the answer, trading a timeout for a half reply.

**Right fix: stream.** A streamed response sends SSE frames continuously, so the
"no complete response" timer never fires. Measured on the same tunnel:

| Request | Duration | Result |
|---|---|---|
| non-streamed, long reasoning | > 120 s | **524** |
| **streamed**, same workload | **206 s** | **success** — 15,908 SSE events, clean `[DONE]` |

So keep `maxTokens` generous (16384 here) and make sure the client streams.

**If 524 still appears**, the client is buffering instead of streaming. Check in
this order:

1. the request carries `"stream": true`;
2. any local relay forwards chunked/SSE incrementally rather than reading the
   whole upstream body first (see the streaming section in `scripts/relay.py` —
   a buffering relay reintroduces the problem even when the model streams);
3. the tunnel is a quick tunnel — a named Cloudflare tunnel has a longer proxy
   timeout and is the stable option for long generations.

**Corollary for long generations generally:** any proxy in the path
(Cloudflare, a load balancer, a relay) has an idle timeout. Streaming is the
portable defence; shortening the answer is not.

---

## 20. Persistence is not "weights on Drive" — the session dies under you

Caching the weights on Drive solves the slow part (re-downloading 30–60 GB) but
not the failure people actually hit: **the GPU session disappears while your local
processes keep running.** Observed twice in one evening with 29 compute units still
on the balance — Colab reclaimed an idle A100 roughly 20 minutes after the last
request. Nothing was exhausted; the session was simply gone.

What that looked like from the client, in order:

| Client saw | Real state |
|---|---|
| `530` from Cloudflare | tunnel up, origin gone |
| `Connection error` | same |
| SSL `EOF occurred in violation of protocol` | relay still bound, upstream dead |
| `502 relay upstream failed` | relay's honest opinion, but with no hint |

None of these say "your session ended", and a leftover relay makes it worse by
holding the local port, so a restart of the client keeps failing against a stale
config.

**Three guards, all now in the scripts:**

1. **`healthcheck.py`** probes the relay *and* the tunnel and prints a
   plain-language diagnosis: dead session vs rejected key vs 524. Run it before
   trusting the endpoint, and `start.sh` runs it at the end.
2. **`start.sh` clears stale state first.** If the session name is absent from
   `colab sessions` but a relay process is still bound, it kills the relay before
   doing anything else. Otherwise the new tunnel URL gets written while the old
   relay still serves a dead upstream.
3. **`relay.py` explains a dead upstream** instead of returning a bare 502: SSL
   EOF / refused / timeout now append "the Colab session is probably gone …
   re-run scripts/start.sh".

**What persistence actually buys you:** `start.sh` on a cold GPU is ~10–12 minutes
(create session, restore 30 GB from Drive, load weights); warm, a few seconds. That
is the real win — not "it stays up", because it does not.

**Practical rule:** treat the endpoint as ephemeral. Expect the session to vanish
when idle, and re-run `start.sh` rather than debugging the client. If you need
genuinely always-on serving, a rented GPU that bills continuously is the honest
answer; a Colab session is a batch resource.

**Also check `/health` cost:** the idle timeout counts *Colab-side* activity, so a
periodic request from the client keeps it alive. If you want the session to last,
send something every few minutes; if you want to stop paying, `./stop.sh --all` and
stop hoping.

---

## 21. `colab upload` can report success while the file never lands

**Symptom:** `start.sh` printed "uploading bootstrap" and then hung for twenty
minutes. The VM's `/content` was empty, `/content/bootstrap.sh` did not exist, and
`bash /content/bootstrap.sh` was running against a missing path — which exits
immediately, but the wrapper's `subprocess.run(..., timeout=5400)` kept waiting.

**Cause:** the upload step was written as

```bash
colab upload -s "$SESSION" "$BOOT" /content/bootstrap.sh >/dev/null 2>&1 \
  || die "upload failed"
```

`colab upload` returned exit code 0 even though the file was absent, so `die` never
ran. Suppressing output with `>/dev/null 2>&1` also hid whatever went wrong.

**Fix:** verify the effect, not the exit code.

```bash
colab upload -s "$SESSION" "$BOOT" /content/bootstrap.sh >/dev/null 2>&1 || true
uploaded=$(colab exec -s "$SESSION" --timeout 90 -f /tmp/.vcg_verify.py \
  | grep -oE "PRESENT|MISSING" | head -1)
[ "$uploaded" = "PRESENT" ] || die "bootstrap.sh did not land on the VM"
```

where the verify snippet just prints `PRESENT`/`MISSING` from
`os.path.exists("/content/bootstrap.sh")`.

**Generalisable rule:** for any step whose failure mode is a *long hang*, check the
observable result rather than the tool's status. A silent upload turns into an
invisible 20-minute stall because the downstream command runs against nothing.

**Also note:** this is where Drive being unavailable becomes a *fallback* rather
than a failure. With no mount, bootstrap downloaded the full 52 GB from
HuggingFace in **2.5 minutes** on the Colab network (≈30 MB/s), so a cold start
without Drive is acceptable — plan for 15–20 minutes end to end, not the "9
seconds" a warm cache suggests.

---

## 22. `nohup` is not supervision — the relay dies with its shell

**Symptom:** the client reports `Connection error` with nothing in between. The
tunnel is fine, the GPU is fine, `config.json` is correct — but nothing listens on
the local port. Starting the relay by hand fixes it, until the next time.

**Cause:** `start.sh` launched the relay as

```bash
nohup python3 relay.py > relay.log 2>&1 &
```

`nohup` only ignores SIGHUP. When the invoking shell/session goes away the process
is still reaped, and nothing restarts it. Because `config.json` keeps pointing at
`127.0.0.1:8080`, the failure presents as a client-side connection error rather
than "a required local process is missing".

**Fix: make it supervised.** `start.sh` now prefers `install-local.sh`, which
registers the relay with launchd (macOS) or `systemd --user` (Linux), and falls
back to `nohup` only if registration fails — printing a warning that it is
unreliable in that case.

Verified by killing the relay process outright:

```
before: PID 96004
kill -9 96004
after:  PID 96414   <- launchd restarted it, port still served
```

**Rule:** anything the client depends on at a *stable address* must be
supervised, not merely backgrounded. A tunnel and a server can be transient — the
local endpoint cannot, or every transient failure upstream looks like a broken
client configuration.

**Corollary:** `healthcheck.py` checks the relay before the tunnel for exactly
this reason. A closed local port is the cheapest thing to rule out and the least
likely to be guessed from the client's error message.

---

## 23. Concurrency is real, but it trades context, not speed

Earlier (§18) `--parallel 2` looked catastrophic — a single request dropped to
9 tok/s. That measurement was taken **cold**, before the weights were warm; a
warm re-test shows normal single-request speed. The lesson is to re-measure before
condemning a flag, and to warm the server first.

Warm numbers, Q6_K_XL, same 300-character prompt, thinking off:

| Config | Single request | 2 concurrent | 4 concurrent |
|---|---|---|---|
| `--parallel 1` | 3.9 s (73 tok/s) | second waits ~3.9 s | serial |
| `--parallel 2` | **3.9 s (75 tok/s)** | **5.5 s total** (5.1 s each) | — |
| `--parallel 4` | 4.2 s (74 tok/s) | — | **7.3 s total** (6.8 s each) |

So:

- **Single-request latency is unaffected** by raising `--parallel`.
- Concurrency helps throughput but **sub-linearly**: 2 requests finish in 5.5 s
  where serial would take 7.8 s (~1.4x); 4 finish in 7.3 s where serial would
  take ~16 s (~2.2x). Efficiency lands around 55–70% because the GPU is shared.
- **Each concurrent request runs slower** (75 → 53–59 tok/s at 2, ~40 at 4).

**The real cost is context, and it is not obvious.** `-c` is the *total* budget,
divided evenly across slots:

| `--parallel` | `-c 196608` gives |
|---|---|
| 1 | 196,608 tokens for one request |
| 2 | **98,304 per slot** |
| 4 | **49,152 per slot** |

Verified from the server log: `n_slots = 2`, `n_ctx_slot = 98304`.

**You cannot have both.** 192K of f16 KV already costs ~3.9 GB; doubling the
cache to keep 192K *per slot* does not fit in the remaining VRAM.

**What going too far looks like.** With `--parallel 2` a real agent prompt failed
outright:

```
400 request (78849 tokens) exceeds the available context size (49152 tokens)
    n_prompt_tokens=78849, n_ctx=49152
```

`n_ctx=49152` is `196608 / 4` — the context had been further split by a
`parallel=4` experiment. The agent's own prompt (a long tool-laden conversation)
needed 78,849 tokens, more than a quarter-slot allows. An agent client is
therefore a poor fit for concurrency: its prompts are large by construction.

**Default stays 1.** `PARALLEL` is opt-in precisely because the failure mode is a
hard 400 on the first long prompt, not a gradual slowdown.

**Choosing:**

| Need | Setting |
|---|---|
| One user, long documents | `PARALLEL=1` (default), full 192K |
| 2–3 users, or a client that fans out | `PARALLEL=2`, 96K each, ~1.4x throughput |
| Many short Q&A, no long context | `PARALLEL=4`, 48K each, ~2.2x throughput |

`PARALLEL` is now a knob in `start.sh`/`bootstrap.sh`:

```bash
PARALLEL=2 ./start.sh        # two slots of 96K
CTX=196608 PARALLEL=2 ./start.sh   # explicit total; slots get 98304
```

`start.sh` prints the per-slot size in its summary so the trade-off is visible
before you rely on it.

---

## 24. Multiple Google accounts: the token lives in one Keychain slot

`google-colab-cli` keeps exactly **one** live credential, in the macOS Keychain:

```bash
security find-generic-password -s "google-colab-cli" -a "oauth_token" -w
# -> {"token":..., "refresh_token":..., "expiry":...}
```

There is no `colab account` subcommand and no `--account` flag, so switching means
replacing that Keychain entry. Two consequences worth knowing:

- **`--config PATH` does not switch accounts.** It relocates `sessions.json`, not
  the credential. Every profile shares the same Keychain slot.
- `~/.config/colab-cli/accounts/<name>/token.json` is a **legacy layout** written by
  an older colab-cli. The current CLI ignores it, but it is a convenient place to
  keep per-account refresh tokens — which is what `scripts/switch-account.sh` uses.

`switch-account.sh` snapshots the live token, refreshes the chosen account's
`refresh_token`, writes the result into the Keychain, and prints the new balance:

```bash
./switch-account.sh --list              # saved accounts + which is active
./switch-account.sh 主号                 # switch (Chinese names work)
./switch-account.sh --save-current work  # adopt the account you just logged into
```

Every switch also drops a timestamped copy into `~/.colab-cli-backup/`, so a wrong
switch is recoverable.

**Measuring more than one account** — the numbers differ a lot, so check before
committing a long job:

| Account | Compute units | GPU access |
|---|---|---|
| one account | 16.44 | yes (A100/L4 verified) |
| another account | **54.01** | yes (L4 verified) |

The per-slot token expiry is short (about 1 hour); `switch-account.sh` refreshes on
every switch, so a stale `token.json` is not a problem as long as its
`refresh_token` is still valid.

---

## 25. Drive is bound to the compute account — you cannot mount someone else's

Colab's `drive.mount()` authorises the Drive of **the account that owns the
running VM**. There is no flag to mount a different account's Drive, and the API
token the CLI holds has no Drive scope either, so you cannot even query quota
before mounting:

```
Your application is authenticating by using local Application Default Credentials.
The drive.googleapis.com scope is missing.
```

So "run on account A's compute, store on account B's Drive" is not directly
possible. Three workarounds, cheapest first:

**1. Skip Drive entirely (recommended here).** Measured on this project: fetching
the full 52 GB GGUF set straight from HuggingFace took **2.5 minutes** on the
Colab network (~30 MB/s). Drive caching buys a few minutes on a warm restart and
nothing on a cold one. If one account's Drive is full, just don't use Drive.

**2. Share a folder across accounts.** From the storage account, share the folder
with the compute account, then in the compute account's Drive use *Add shortcut to
Drive*. Quota is charged to the folder's owner; the mount path is
`/content/drive/MyDrive/<shortcut name>`. Works, but the extra account plumbing is
fragile and has to be redone if either account changes.

**3. `rclone mount` the storage account's Drive inside the VM.** Fully independent
of the Colab account, since rclone carries its own OAuth token:

```bash
rclone config                # "drive" remote, authorise as the storage account
rclone mount gdrive: /content/gdrive --vfs-cache-mode writes &
```

Most robust, but needs rclone installed and an interactive OAuth step on every new
VM unless you ship the rclone config into the image or a Drive-independent secret
store.

**Practical guidance:** pick the account that has both compute and enough Drive,
and if no single account has both, drop Drive rather than building cross-account
plumbing. The cache is a convenience, not a requirement.

---

## 26. Strata: a real engine that does not fit this workload (yet)

Strata (`Niko1221/Strata`, ~59k stars, C++, MIT) is a GGUF inference engine that
claims 3–4x decode speed over llama.cpp on consumer cards via MoE expert caching
and DFlash2 speculative decoding. It is not vapourware — it was checked, not taken
on faith:

| Question | Answer |
|---|---|
| Does it support Qwen4? | Yes, `qwen4exp` architecture is handled, and `UD-Q6_K_XL` is in `GGUF_BUILDS` |
| Does it run on an A100? | **Yes.** `qwen4_cuda_arch_ok` allows CUDA `sm_75+` and names Ampere explicitly; A100 is sm_80 |
| Is there a headless CLI? | Yes: `strata-control-0.1.77-linux-x86_64.tar.gz`, `strata serve --port N` |
| Does it support LoRA? | **No.** No `--lora` flag, no adapter loading in the source |

### Why it still does not fit here

**1. No LoRA.** This project's value depends on a Heretic LoRA applied at runtime.
Strata cannot load one, so adopting it means either losing the de-censored
behaviour or dropping to a pre-merged Q4 build.

**2. The GGUF set is not recognised.** Import is gated on a fingerprint catalog:

```python
# strata_control/models.py
fingerprint_file = ROOT / "data" / "gguf_fingerprints.json"
names = {item.name for item in shards}
if names == {Path(name).name for name in expected}:   # exact filename set
```

That catalog ships entries for **Qwen3.8-Flash-Next only** — no Qwen4-35B-A3B rows.
Renaming the second shard to the PLE filename Strata expects
(`Qwen4-35B-A3B-PLE-Q8_0.gguf`, byte-identical size 21,760,423,792) still fails:

```
observed_expert_types: ["Q6_K", "Q8_0"]
issues: unrecognized_or_unsupported_model_variant
```

Both `_candidate_by_header` and `_candidate_by_layout` return nothing, so the
import is rejected. `strata install` cannot be used instead: it shells out to a
`setup.sh` that the CLI tarball does not contain.

**3. The headline numbers come from a much smaller model file.** The 282 tok/s
report is a **Strata Compact 11.49 GB** pack on a 12 GB card — the whole model
fits in VRAM. Compare:

| | Their run | This project |
|---|---|---|
| Weights | 11.49 GB (Compact) | 52.21 GB (Q6_K_XL) |
| VRAM | 12 GB — **fully resident** | 40 GB — **must offload** |
| Result | 282 tok/s | — |

Strata's own `Ultra` pack for this model is 28.08 GB (trunk) + 21.76 GB (PLE-Q8_0)
= **49.84 GB**, which still exceeds 40 GB, so experts would be offloaded and the
advantage would shrink. Speed claims from a fully-resident small file do not
transfer to a partially-offloaded large one.

### Verdict

Keep llama.cpp for this workload: same quantisation, LoRA support, 76–87 tok/s
at 192K. Revisit Strata when it (a) loads LoRA adapters, or (b) ships fingerprint
rows for Qwen4 custom builds, or (c) the target card can hold ~50 GB resident.

**Lesson worth keeping:** a viral benchmark is worth one hour of verification.
Two of the three facts here (real project, A100 works) were true; the third
(the speed number) was measured on a different problem.

---

## 27. The A100's unused VRAM is worth ~2x the context, nearly free

Earlier gains came from fixing waste (`--lazy-mode`, MTP length). This one is
different: after the Q6_K_XL profile stabilised at 35.3 / 40.4 GB, ~5 GB sat idle.
Measured what that buys by raising `-c` until the card refused:

| Context | Speed | VRAM used | Headroom |
|---|---|---|---|
| 192K | 91.4 tok/s | 34.96 GB | 5.48 GB |
| 256K | 90.0 tok/s | 36.79 GB | 3.65 GB |
| 312K | 89.2 tok/s | 38.62 GB | 1.82 GB |
| **368K** | **89.9 tok/s** | **40.24 GB** | **198 MB** |
| 375K | 87.7 tok/s | 40.38 GB | 58 MB |
| 437K | **fails** (`failed to create_context`) | — | — |

**Context nearly doubles (192K -> 368K) for ~1.6% throughput.** KV cache is cheap
next to the weights on this hybrid architecture (only 10 of 40 layers keep one), so
the marginal cost of the window is much lower than on a dense model.

Two practical notes:

- **Leave headroom.** 375K started with 58 MB free and dropped to 87.7 tok/s;
  368K keeps 198 MB and runs 89.9. The last 7K of context cost more than the
  previous 56K. Treat the failing point as a boundary, not a target.
- **Fragmentation appears before OOM.** 437K does not return "out of memory" -
  it fails in `create_context`, so grep the log for that rather than for
  `cudaMalloc`.

Setting: `CTX=376832 ./start.sh`. The same 21-question set still scores 21/21, so
the extra window costs nothing in quality.

---

## 28. The client does not hot-reload providers or credentials

**Symptom:** every link checks out — `healthcheck.py` says relay OK and tunnel OK, a
direct `curl` completes in seconds — yet the app reports a bare **`Connection error`**.

**Cause:** the desktop app loaded its profile at startup. Two files it reads are:

- `~/.dsh/profiles/<p>/cordis.patch.yml` — the provider list
- `~/.dsh/.credentials.yaml` — the API keys referenced by `apiKeyEnv`

Neither is watched. If the app started *before* either file changed, the running
instance keeps the old values: it never learned about the new provider, or it sends
a stale key. Measured on a real case:

```
DSH started      19:06
provider added   20:55   (4 h later — app never saw it)
key rotated      22:26
```

From the outside this is indistinguishable from a broken relay, which is exactly
where an hour gets wasted: the relay, the tunnel and the model are all healthy, and
only the client is holding old state.

**Diagnosis in one command** — compare the app's start time with the files:

```bash
ps -o lstart= -p $(pgrep -f "MacOS/DeepSeek Harness" | head -1)
stat -f "%Sm %N" -t "%H:%M" ~/.dsh/profiles/desktop/cordis.patch.yml \
                                 ~/.dsh/.credentials.yaml
```

**`start.sh` now warns automatically.** `warn_if_client_stale` compares the app's
start time against both files and prints:

```
[!] 客户端需要重启
DeepSeek Harness 启动于 19:06，但之后有配置变更：
  .credentials.yaml  22:26 修改
DSH 不热加载 provider 和凭据 —— 现在重启它，否则请求会报 Connection error。
```

**Caveat when scripting this check:** the obvious `pgrep -f "MacOS/DeepSeek
Harness$"` never matches, because the process command line contains the app path
with spaces and the `$` anchor fails. Use the unanchored pattern and take the first
match (`Helper` processes also match, but any of them shares the parent's start
time).

**Rule:** whenever a config or credential changes, restart the client. A server-side
`healthcheck` cannot prove the client is current.

---

## 29. A health check inside the VM does not keep the session alive

Colab's liveness rule, from the CLI's own README: *"Sessions stay alive as long as
the kernel is active."* The kernel, not the service.

That distinction cost two sessions. A keepalive loop was started **inside** the VM:

```bash
while true; do curl -s http://127.0.0.1:8000/health; sleep 180; done
```

`llama-server` kept answering `{"status":"ok"}` and the loop never missed a beat —
and the session was still reclaimed, because the Jupyter kernel was idle. Serving
HTTP traffic is invisible to Colab's liveness check; only the kernel executing
something counts.

**Fix: touch the kernel from outside.** A launchd job runs a trivial `colab exec`
every four minutes:

```bash
while true; do
  echo 'print("ping")' | colab exec -s "$SESSION" --timeout 60 >/dev/null 2>&1 \
    || echo "$(date '+%H:%M:%S') exec failed" >> keepalive.log
  sleep 240
done
```

registered as `com.colab-gguf-server.keepalive`, alongside the relay's own launchd
job. Two supervised local agents, one remote session.

**How to tell it is working:** `keepalive.log` stays empty. Failures there mean the
session is already gone — the log is a session-liveness indicator, not a health
monitor for the model.

**Timing note:** a long `colab exec` (a compile, say) also keeps the kernel busy, so
the keepalive prompt queues behind it. That is fine, and it means the first few
minutes after starting a build need no separate activity.

---

## 30. Truncating a generated URL by one character costs a debugging cycle

The tunnel URL was copied out of tool output by eye:

```
negotiation-feedback-eng-consig.trycloudflare.com     # what was used
negotiation-feedback-eng-consist.trycloudflare.com    # what it actually was
```

One missing letter. The symptom was indistinguishable from a dead session:

```
relay upstream failed: URLError: <urlopen error EOF occurred in violation of protocol>
 -- the Colab session is probably gone (idle reclamation or stopped)
```

So the diagnosis went to Colab, the session was checked, the server health was
checked — all fine — while the actual config held a hostname that does not exist.
The relay's SSL error was telling the truth about *a* failure, just not the cause.

**Rule:** never retype or hand-copy a hostname. Read it back from the source of
truth on the machine that owns it:

```bash
colab exec -s "$SESSION" <<< "print(open('/content/cf.log').read().split('https://')[-1].split()[0])"
```

then write that value into `config.json` programmatically, and let
`healthcheck.py` confirm both links. A 32-character random subdomain has no
redundancy to help a human spot an error.

**Related:** when the relay reports SSL EOF, distinguish "hostname wrong" from
"session dead" by checking whether the Croissant resolves *and* whether
`colab sessions` lists the VM. Two cheap checks before believing the hint text.
