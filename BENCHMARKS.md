# Measured results

Hardware: Google Colab, one session at a time. Model: Qwen4-35B-A3B (35B MoE,
~3B active) with the Uncensored-Heretic v2 LoRA, 192K context, single user.

## Final configuration — A100 40GB

| | |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB (sm_80), 40960 MiB |
| Host RAM | 83 GB |
| Weights | UD-Q6_K_XL, 30.45 GB backbone + 21.76 GB Engram table |
| Behaviour edit | Heretic v2 LoRA (0.21 GB) applied at runtime |
| Context | **376,832 tokens (368K)**, f16 KV cache |
| VRAM in use | **40.24 / 40.4 GB** (198 MB headroom) |
| Generation speed | **89.9 tok/s** (MTP speculative decoding on) |
| Prefill | 9,474-token agent payload in **4.9 s** |
| Rent | ~9.6 Colab compute units / hour |

## Accuracy

21-question set (arithmetic, percentages, Python semantics, exponents, binary
conversion, classic reasoning traps: bat-and-ball, 5-machines-5-minutes, lily pad,
snail-in-well, handshake counting, anagram reversal).

| Mode | Score | Wall time |
|---|---|---|
| Thinking on, `max_tokens` 16384 | **21/21 (100%)** | 21 s total, 1.0 s avg |
| Thinking off | 19/21 (90%) | 9 s total, 0.4 s avg |

The two thinking-off failures are both multi-step traps. Thinking costs ~0.6 s
per question and buys 10 points; it is on by default here.

## What the tuning was worth

| Change | tok/s | Gain |
|---|---|---|
| Initial (`--lazy-mode on`, `--spec-draft-n-max 3`) | 45 | — |
| `--lazy-mode off` | 75 | **+67%** |
| `+ --spec-draft-n-max 2` | **83** | +11% |

The first row is the important one: the GPU was idling at 0% utilization between
bursts while the CPU reported 20–29% IO wait. `--lazy-mode on` was paging a
21.76 GB n-gram table from disk on a machine with 83 GB of RAM.

## Configurations tested and rejected

| Config | Result |
|---|---|
| **UD-Q6_K_XL** | **Selected (quality-first).** 35.3 GB VRAM, 79–82 tok/s. |
| UD-IQ4_XS | 26.0 GB VRAM, 83–86 tok/s. Measured faster and leaner; 30-question sets could not separate it from Q6 on accuracy, but 4-bit drifts more at long context. Available via `QUANT=IQ4_XS`. |
| IQ4_XS with Engram on GPU | 81–85 tok/s — no gain over offloading it. |
| `--parallel 2` (96K per slot) | Single request drops to 9 tok/s. 8× worse. |
| 512K context (q8_0 KV) | Load timeout; KV allocation makes startup take minutes. |
| Q8_K_XL + `--n-cpu-moe 8` | 21/21 accuracy — identical — at 54 tok/s. Half the speed for no gain. |
| Q8_K_XL + `--n-cpu-moe 12` | 44 tok/s |
| Q8_K_XL + `--n-cpu-moe 16` | 39 tok/s |
| `--load-mode none` (full RAM load) | 174 s startup, 82 tok/s vs 13 s and 84 tok/s with mmap |
| UD-Q4_K_XL | 30.1 GB VRAM, 70–74 tok/s, but leaves 10 GB idle |
| L4 24GB + UD-IQ3_XXS | 20.8 / 22.5 GB VRAM, 49–70 tok/s |

## L4 24GB (the budget tier)

| | |
|---|---|
| Weights | UD-IQ3_XXS, 17.21 GB + 11.52 GB Engram |
| Context | 192,000, q8_0 KV cache |
| VRAM | 20.8 / 22.5 GiB |
| Speed | 49–70 tok/s |
| Rent | ~2 compute units / hour |

L4 has 52 GB RAM. `--high-mem` is ignored for L4 — Colab offers a single shape.

## Latency

| Workload | Time |
|---|---|
| Short answer, thinking off | 0.2–0.5 s |
| Typical question, thinking on | 0.4–2.4 s |
| Long explanation | 13–70 s (reasoning length varies; see pitfalls §9, §17) |

Cold start: ~13 s to first token with a warm page cache; ~50–100 s when the
weights must be read from Drive.

## Honest caveats

- One user, `--parallel 1`. No concurrency numbers.
- Accuracy is a 21-question set, not MMLU. It is a regression check, not a
  benchmark.
- Speeds vary ±10% between runs and between Colab machines of the same nominal
  type.

## Context scaling — what the unused VRAM buys

`speed vs -c`, everything else fixed:

| Context | Speed | VRAM | Headroom |
|---|---|---|---|
| 192K | 91.4 tok/s | 34.96 GB | 5.48 GB |
| 256K | 90.0 tok/s | 36.79 GB | 3.65 GB |
| 312K | 89.2 tok/s | 38.62 GB | 1.82 GB |
| 368K | 89.9 tok/s | 40.24 GB | 198 MB |
| 375K | 87.7 tok/s | 40.38 GB | 58 MB |
| 437K | fails to create context | — | — |

Doubling the window costs ~1.6% throughput. KV here is small because only 10 of 40
layers are sparse attention (the rest are Gated DeltaNet with a constant-state
cache), so context is cheap and weights dominate VRAM.
