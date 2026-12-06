# llama-server flags used here, and why each one is present

The launch line looks unusual. Every flag below earns its place; removing one
either breaks the run or costs VRAM, speed, or safety.

```bash
llama-server \
  -m  <backbone>-00001-of-00002.gguf \
  -c  192000 \
  -ngl 99 \
  -ctk f16 -ctv f16 \
  -ot per_layer_token_embd=CPU \
  --lazy-mode off --load-mode mmap \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --lora <heretic-lora>.gguf \
  --api-key <key> \
  -fa on --jinja \
  --host 127.0.0.1 --port 8000 \
  --alias <name> --parallel 1 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

## Model selection

| Flag | Meaning | Notes |
|---|---|---|
| `-m <shard1>` | model path | Pass **only** `-00001-of-00002`. llama.cpp derives the sibling shard names and loads them automatically. |
| `--lora <file>` | apply a LoRA | Lets you take an unmodified quantised model and apply a behaviour edit. Costs almost no VRAM (the adapter is small) and no rebuild. Prefer this over hunting for a pre-merged variant. |
| `--alias <name>` | model id in `/v1/models` | Becomes the `model` field clients must send. Use a stable, descriptive value. |

## Memory

| Flag | Meaning | Notes |
|---|---|---|
| `-ngl 99` | offload all layers to GPU | "All"; llama.cpp clamps to what exists. |
| `-c 192000` | context window | Allocated up front. Dominates VRAM after the weights. |
| `-ctk` / `-ctv` | KV cache type | `f16` when VRAM allows; `q8_0` saves ~55 % of KV at ~2 % quality cost; `q4_0` only as a last resort. |
| `-ot per_layer_token_embd=CPU` | keep one tensor on CPU | **Required for Qwen4-class models.** The Engram n-gram table is a single 20B-parameter tensor in the *second* shard. Left on the GPU it does not fit anywhere. |
| `--lazy-mode` | read rows of huge tensors on demand | **Speed-critical.** `on` pages Engram rows from disk per lookup; correct only when RAM cannot hold the table. On a Colab A100 (83 GB RAM, 21.8 GB table) `on` measured 45 tok/s vs **75 tok/s with `off`** — the GPU idles on page faults. Decide from `free -g`, not by copying. Needs `--load-mode mmap`. |
| `--load-mode mmap` | memory-map the weights | Fast start, shares page cache, and is a prerequisite for lazy mode. |

**Why offloading the Engram table is cheap:** it is a lookup table, not weights
touched by every matrix multiply. Tokens touch a handful of rows. Paging those from
disk costs microseconds and saves ~10–11 GB of VRAM, which is exactly what makes
192K context possible on a 24 GB card.

## Speed: MTP speculative decoding

| Flag | Meaning | Notes |
|---|---|---|
| `--spec-type draft-mtp` | use the built-in Multi-Token Prediction head | The head is stored inside the main GGUF as `blk.<n>.nextn.*`. |
| `--spec-draft-n-max 2` | draft up to 2 tokens per step | **Measured optimum.** Acceptance falls with length: 77% at 1, 56% at 2, 41% at 3, 25% at 5. Throughput: 78 / **83** / 74 / 64 tok/s. n-max 3 was 12% slower than 2. Tune from `draft_n_accepted`/`draft_n` in the response timings. |

**No `-md` is needed.** `-md/--spec-draft-model` is for a *separate* draft model.
For MTP the draft context is created against the target model itself; the log
confirms it:

```
common_speculative_init_result: creating MTP draft context against the target model '...'
```

Passing `-md` pointing at a standalone `mtp-*.gguf` additionally allocates a
second model (~1.4 GB at Q8_0) and frequently OOMs a 24 GB card. Only use `-md`
if you are certain the MTP weights are *not* in the main file.

Measured effect (A100 40GB, Q4_K_XL, 192K): **~49 tok/s → ~70 tok/s**, draft
acceptance 45–65 %. On L4 the gain was similar in ratio.

## Correctness

| Flag | Meaning | Notes |
|---|---|---|
| `-fa on` | FlashAttention | Faster and reduces attention memory. Must match the KV type in use; if it fails, try `-fa auto`. |
| `--jinja` | use the model's embedded Jinja chat template | Without it the server uses a generic template and the model behaves noticeably worse, especially around tool calls. |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0` | sampling defaults | Qwen's recommended non-thinking values. A de-censored model's own card may recommend `temp 0.7 / top_p 0.8 / presence_penalty 1.5` for thinking-off mode; either is defensible, so follow the model card when it gives one. |
| `--parallel 1` | one request at a time | Each extra slot multiplies the KV cache. Keep 1 for long-context single-user work; raise only for many short requests, reducing `-c` accordingly. |

## Serving / safety

| Flag | Meaning | Notes |
|---|---|---|
| `--host 127.0.0.1` | bind loopback **on the VM** | Do not bind `0.0.0.0` on Colab. Exposure happens through the tunnel, and the VM is not a trusted network. |
| `--port 8000` | VM-side port | **Never 8080** — Colab's own agent owns it. |
| `--api-key <key>` | require `Authorization: Bearer` | A `trycloudflare` URL is publicly reachable. Without a key you have published an unauthenticated OpenAI endpoint. |

## Deliberately absent

- `--embedding` / `--reranking`: this endpoint serves generation.
- `--cont-batching` tweaks: `--parallel 1` already serialises.
- `--no-mmap`: disables lazy mode.
- `-md`: see above.
- `--cache-type-k q8_0` on models using MLA or sliding-window attention without
  checking `-fa` compatibility — verify with the startup log rather than assuming.

## Checking what your build supports

Flag names move between llama.cpp releases. Verify before trusting this list:

```bash
llama-server --help | grep -E "spec-type|spec-draft|load-mode|lazy-mode|override-tensor|jinja"
```

If `--spec-type` has no `draft-mtp` option, the build predates MTP support — pull a
newer `master` (Qwen4 support itself landed recently; see `models.md`).
