# Model archetypes, repos, and sizing

Sizes below are from the HuggingFace API at the time of writing and are **exact
file sizes**, not estimates. Re-check before quoting them as current.

## The reference model: Qwen4-35B-A3B

A hybrid MoE that is unusually cheap to serve at long context. Useful as a worked
example because almost every "big model" assumption breaks on it.

| Property | Value |
|---|---|
| Total / active params | 35B total, ~3B active (MoE) |
| Engram n-gram embedding | 20B params, one tensor, in the *second* GGUF shard |
| MTP head | 2B params, inside the first shard (`blk.N.nextn.*`) |
| Layers | 40, of which only **10** use sparse attention |
| Attention | 16 Q heads, **2** KV heads, head_dim 256 |
| Native context | 1,048,576 |

Because only 10 of 40 layers keep a KV cache, KV cost is
`10 × 2 × 2 × 256 × 2 = 20 KB/token` at FP16 → **3.93 GB at 192K**, not the
~15.7 GB a naive 40-layer calculation suggests. This is what makes 192K viable on
a 24 GB card once the Engram table is offloaded.

Verify the real numbers yourself before sizing a different model:

```bash
curl -s https://huggingface.co/<repo>/raw/main/config.json | \
  python3 -c "import json,sys;d=json.load(sys.stdin);print(json.dumps(d,indent=1))"
```

Look for `num_hidden_layers`, `num_key_value_heads`, `head_dim`, and any
`linear_attention`/`hybrid` keys.

## Qwen4-35B-A3B GGUF repos

### `unsloth/Qwen4-35B-A3B-GGUF` — the base quant set (recommended)

Two-shard convention: `-00001` is the backbone, `-00002` is the Engram table
(always ~11.52 GB, shared across quant levels).

| Quant | Shard 1 (backbone) | Total | Fits |
|---|---|---|---|
| `UD-IQ2_XXS` | 11.88 GB | 23.4 GB | CPU / small GPU |
| `UD-IQ3_XXS` | 17.21 GB | 28.7 GB | **L4 24GB @192K** (with q8_0 KV) |
| `UD-IQ4_XS` | 20.52 GB | 32.0 GB | L4 only at reduced context |
| `UD-Q4_K_M` | 23.66 GB | 35.2 GB | **A100 40GB @192K** |
| `UD-Q4_K_XL` | 24.72 GB | 36.2 GB | **A100 40GB @192K** (best quality/size) |
| `UD-Q5_K_M` | 27.02 GB | 42.5 GB | A100, tight with 192K |
| `UD-Q8_K_XL` | 40.53 GB | 62.3 GB | H100 only |

Also present: `MTP/mtp-*.gguf` (separate draft head, usually unnecessary — see
`flags.md`), `engram/*.gguf_file` (standalone Engram tables for mixing), `mmproj-*`
(vision projector; not needed for text-only serving).

### `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-GGUF` — behaviour-edited

Ships a single merged `UD-Q4_K_XL` (24.72 + 11.52 GB) plus a **LoRA** that applies
the same edit to any base quant.

Prefer the **LoRA** (`--lora`) applied to the base repo's quant of your choice:
the merged repo only offers Q4_K_XL, which does not fit a 24 GB card. The LoRA also
has a v2 with a larger edit. Confirm both file names and sizes from the repo API:

```bash
curl -s "https://huggingface.co/api/models/<repo>?blobs=true" | python3 -c "
import json,sys
for s in json.load(sys.stdin)['siblings']:
    if s.get('size',0) > 1e8: print(f\"{s['size']/1e9:7.2f} GB  {s['rfilename']}\")"
```

### `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF` — one-file-per-quant variants

Convenience: single-file GGUFs across many quant levels (IQ1 through Q8), plus
`mtp-*.gguf` and `imatrix-*.gguf`. Single-file means no separate Engram shard —
handier for scripts, but the Engram weights are then merged in, so the file is
larger and `-ot per_layer_token_embd=CPU` matters even more.

**Licensing / conduct:** derivative and de-censored ("Heretic", "abliterated")
variants inherit Apache-2.0 typically, but their behaviour differs materially from
the base model. Disclose that to anyone you serve.

## Sizing a model for a GPU

Rough budget, in GB:

```
need ≈ weights + KV(ctx) + compute_buffer(1.5–2) [+ draft model if -md used]
```

Keep ~1.5 GB headroom; Colab's free VRAM is slightly under the advertised total
(an "L4 24GB" reports 23034 MiB usable, an "A100 40GB" reports 40960 MiB).

KV per token (bytes) for ordinary multi-head attention:

```
n_layers * 2 * n_kv_heads * head_dim * bytes_per_element
```

For hybrid/linear-attention architectures, use only the layers that keep a real KV
cache. For MLA-based models the formula differs again — read the config.

## Other models on the same harness

Anything llama.cpp supports works; only these variables change:

- `MODEL_REPO`, `MODEL_INCLUDE`, `MODEL_SUBDIR`, `MODEL_STEM`
- `CTX`, `KV`
- `EXTRA_ARGS` — set to `""` when the model has no MTP head

Prefer GGUF repos whose filenames include the quant level (e.g.
`*-Q4_K_M.gguf`) so `MODEL_STEM` is unambiguous. Avoid repos with a single
bare filename inside a deeply nested directory; set `MODEL_SUBDIR` to match the
actual path under `--local-dir`.

## Verifying a download

The two-shard set is only usable as a pair. Check both exist with the exact names
the loader derives:

```bash
ls -la /content/models/*/<quant>/          # expect ...-00001-of-00002.gguf and -00002-of-00002.gguf
```

A missing `-00002` fails at load with a split-number error, not a friendly
"file not found" message about the Engram table.
