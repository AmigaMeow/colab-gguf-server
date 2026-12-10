# colab-gguf-server

Run a **large open model** on a **rented Google Colab GPU** and use it from any
OpenAI-compatible client at a stable `http://127.0.0.1:8080/v1`.

No GPU of your own. No API vendor. Weights cached on your Google Drive, so a
restart takes minutes instead of re-downloading 25–40 GB.

```
your app  ->  http://127.0.0.1:8080/v1  ->  local relay  ->  cloudflared tunnel
                                                              ->  Colab GPU
                                                                  llama-server
```

## Why this repo exists

Getting a model server running on Colab is not the hard part. The hard part is
that five specific things fail, none of them obvious, and each one wastes an hour
of paid GPU time:

1. **Port 8080 is already taken** inside the Colab VM — Colab's own agent owns it.
2. **`colab ssh` returns 403** — the session token authorizes port forwarding, not SSH.
3. **Background processes die** when `colab exec` returns — `nohup` is not enough.
4. **`colab exec` hangs forever** if a background child holds the cell's stdout.
5. **CUDA binaries are not portable** — built on an L4, crashes on an A100.

Plus a sixth that costs money quietly: a leftover session bills in parallel, and
an abandoned GPU can run for hours unnoticed.

This repo encodes the working configuration, the reasoning behind each odd flag,
and the guards that catch all six. Details and evidence:
[`references/pitfalls.md`](references/pitfalls.md).

## Requirements

- Google account signed in to the [Colab CLI](https://github.com/googlecolab/colab-cli)
- Colab **Pro or Pro+** for L4 / A100 (free tier gives T4)
- Enough compute units — A100 measured at ~9.6 units/hr, L4 ~2 units/hr
- `python3`, `curl`

```bash
uv tool install google-colab-cli     # or: pip install google-colab-cli
colab usage                          # confirms you are signed in + shows balance
```

## Use

```bash
git clone <this-repo> && cd colab-gguf-server/scripts

./start.sh                 # A100 40GB: Q4_K_XL, FP16 KV, 192K context
GPU=L4 ./start.sh          # L4 24GB: auto-falls back to IQ3_XXS + q8_0 KV
PROFILE=qwen4-a100 ./start.sh
./stop.sh --all            # release the GPU

PARALLEL=2 ./start.sh      # 2 concurrent slots of 96K instead of 1 x 192K
./switch-account.sh --list # multiple Google accounts: list and switch
```

First run: approves Drive in the browser once, builds llama.cpp for your GPU
(~10–15 min), downloads the weights, then starts serving. Later runs reuse the
Drive cache.

`start.sh` ends by printing exactly what to paste into any client:

```
base URL : http://127.0.0.1:8080/v1
api key  : sk-...
model    : Qwen4-35B-A3B-UD-Q4_K_XL
```

## The numbers

A 35B model at **80 tok/s** with **192K context** on a rented Colab GPU,
scoring **21/21** on a mixed reasoning check.

```
GPU      NVIDIA A100 40GB (rented, ~9.6 compute units/hour)
Weights  Qwen4-35B-A3B UD-Q6_K_XL + Heretic v2 LoRA
VRAM     35.3 / 40.4 GB
Context  192,000 tokens
Speed    79–82 tok/s   (MTP speculative decoding)
Prefill  9.5K-token prompt in 4.9 s
Storage  weights cached on Google Drive, restarts in minutes
```

Q6_K_XL is the quality-first default. A leaner IQ4_XS tier also exists
(`QUANT=IQ4_XS ./start.sh`: 26 GB, 83–86 tok/s); a 30-question set could not
separate the two on accuracy, but 4-bit drifts more at long context. See
[`references/pitfalls.md`](references/pitfalls.md) §18.

Full measurements including rejected configurations:
[`BENCHMARKS.md`](BENCHMARKS.md).

## Measured on real runs

| | A100 40GB | L4 24GB |
|---|---|---|
| Model | **UD-Q6_K_XL (30.5 GB)** | UD-IQ3_XXS (17.2 GB) |
| Context | 192,000 | 192,000 |
| KV type | f16 | q8_0 |
| VRAM used | 35.3 / 40.4 GB | 20.8 / 22.5 GB |
| Speed (MTP on) | **81–85 tok/s** | 49–70 tok/s |
| Quality check | 5/5 easy, 7/7 hard | — |
| Cost | ~9.6 units/hr | ~2 units/hr |

**Tuning order matters more than the model choice.** The same Q6 setup measured
44.9 tok/s with `--lazy-mode on` and 83 tok/s with it off — the GPU was idling on
page faults while the Engram table was read from disk (CPU showed 20–29% IO wait,
GPU utilization was 0% between bursts). On this 83 GB-RAM machine the 21.8 GB table
fits in memory, so lazy mode was pure loss. `bootstrap.sh` now decides from actual
RAM instead of hardcoding it.

`--spec-draft-n-max 2` is worth another 11% over 3 (draft acceptance falls from
56% to 41%). Both are auto-selected.

Q4_K_XL is also documented: 30.1 GB VRAM, and after the same tuning it reaches
~107 tok/s without a LoRA. The LoRA costs ~22% once IO stalls are removed.

**Q8_K_XL was tested and rejected.** It does not fit a 40 GB card whole, and
running it with `--n-cpu-moe 8` scored the *same* 21/21 while dropping to
54 tok/s. Q6 is the saturation point here — quantisation was never the accuracy
limit. See `references/pitfalls.md` §16.

**Model choice matters more than you'd guess:** with thinking enabled, a
`max_tokens` of 8192 gets consumed by reasoning and truncates the visible answer
(`finish_reason: "length"`). Use **16384+**. This alone makes a good model look
weak.

MTP speculative decoding roughly doubles throughput (49 → 70 tok/s) at no VRAM
cost, because the draft head lives inside the main GGUF.

## What the flags mean

The launch line looks strange because a 20B-parameter lookup table has to be
pushed out of VRAM for long context to fit:

- `-ot per_layer_token_embd=CPU` — keeps the Engram n-gram table out of VRAM,
  saving ~10 GB. `--lazy-mode` is chosen from actual RAM: `off` when the table
  fits in memory (much faster), `on` only on small-RAM machines.
- `--spec-type draft-mtp` — built-in MTP speculative decoding. No `-md` needed.
- `--host 127.0.0.1 --port 8000` — never 8080, never `0.0.0.0`.

Full rationale for every flag: [`references/flags.md`](references/flags.md).
Model sizes and how to size a different model:
[`references/models.md`](references/models.md).

## Any model, not just this one

Everything model-specific is an environment variable:

```bash
MODEL_REPO=org/repo-GGUF \
MODEL_INCLUDE="*Q4_K_M.gguf" \
MODEL_SUBDIR="" \
MODEL_STEM="MyModel-Q4_K_M" \
CTX=32768 EXTRA_ARGS="" \
./start.sh
```

`EXTRA_ARGS=""` drops the MTP flags for models without an MTP head (most). Save
combinations in `profiles/*.json`.

## Layout

```
SKILL.md              agent-facing instructions (works in any AI client)
scripts/start.sh      session + Drive + bootstrap + relay + verify
scripts/stop.sh       release the GPU
scripts/bootstrap.sh  runs on the VM: binaries, model, server, tunnel
scripts/relay.py      stable local port -> current tunnel URL
references/           pitfalls, flags, models
profiles/             saved configurations
```

## As an agent skill

`SKILL.md` is written for AI agents (Claude, ChatGPT, DeepSeek, Cursor, local
models). Drop the directory into your client's skills folder, or paste `SKILL.md`
into the conversation. The agent will check prerequisites, warn about cost,
build, serve, verify end to end, and tell you the three values to configure.

## Security

- The tunnel is **publicly reachable**. `start.sh` always sets an API key; do not
  remove it.
- Some GGUF variants are deliberately de-censored. That is a choice you make for
  yourself — do not expose such an endpoint to third parties without telling them.
- `./stop.sh --all` before you walk away. A running GPU bills whether or not you
  are using it.

## License

MIT for this repo's scripts and docs. Model weights carry their own licenses —
check each HuggingFace repo.
