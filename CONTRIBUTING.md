# Contributing / how this was validated

This repo exists because the naive approach fails in eight documented ways. The
value is in the corrections, so changes that "simplify away" a guard are
regressions.

## Ground rules

1. **Every guard must keep a reason.** If you remove `setsid`, `VM_PORT`, the
   `-ot per_layer_token_embd=CPU` flag, or the binary arch cache, cite a run where
   its absence was fine. Otherwise leave it.
2. **No hardcoded paths, keys, or hostnames.** Config lives in
   `~/.config/colab-gguf-server/config.json`; secrets never enter the repo.
3. **Measure, don't assume.** Numbers in the docs are labelled as measured or
   estimated. Keep it that way, and say which GPU and date.
4. **Fail loudly and separately.** A tunnel failure is not a model failure. Report
   them as distinct outcomes.

## What has been verified end to end

Reference environment: macOS 27.2 (arm64), Colab CLI 0.8.0, December 2026.

| Step | Verified | Evidence |
|---|---|---|
| Colab CLI sign-in + balance | yes | `colab usage` returns units |
| L4 session creation | yes | 23034 MiB VRAM, 52 GB RAM, `sm_89` |
| A100 session creation | yes (after 503 retries) | 40960 MiB, 83 GB RAM, `sm_80` |
| H100 quota | no (account) | `rejected accelerator 'H100'` |
| Google Drive mount + persistence | yes | 166 MB/s write, 1.9 GB/s read |
| llama.cpp CUDA build per arch | yes | sm_80 and sm_89, ~10–15 min each |
| Cross-arch binary failure | yes (reproduced) | segfault in `ggml_cuda_kernel_can_use_pdl` |
| Qwen4 UD-Q4_K_XL + MTP + 192K on A100 | yes | 30.1 GB VRAM, 49–73 tok/s |
| Qwen4 UD-IQ3_XXS + MTP + 192K on L4 | yes | 20.8 GB VRAM, 49–70 tok/s |
| Engram CPU offload (`-ot`) | yes | 20B tensor kept out of VRAM |
| MTP without `-md` | yes | log: "creating MTP draft context against the target model" |
| cloudflared tunnel + local relay | yes | 127.0.0.1:8080 answered a real completion |
| trycloudflare 429 handling | yes (reproduced) | retry + reuse path |
| Permanent relay via launchd | yes | `com.colab-gguf-server.relay` |

## Not verified — be careful here

- **Linux systemd path** of `install-local.sh` is written from the documented
  behaviour but was not exercised on a Linux host.
- **Non-Qwen4 models.** The variable plumbing is generic, but only the Qwen4
  family was run. `EXTRA_ARGS=""` for models without MTP is untested in anger.
- **Concurrency.** `--parallel 1` was used throughout; multi-slot behaviour and
  the KV-cache multiplication are reasoned, not measured.
- **Named Cloudflare tunnels.** Documented as the stable alternative; only the
  account-less quick tunnel was used.
- **Other clients** (Cline, Continue, LangChain) were not wired up; the endpoint is
  OpenAI-compatible and was exercised with curl and DeepSeek Harness.

## Reproducing a full validation

```bash
colab usage                                    # know the cost first
./scripts/start.sh                             # A100 path
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(python3 -c "import json;print(json.load(open('$HOME/.config/colab-gguf-server/config.json'))['api_key'])")" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-UD-Q4_K_XL","messages":[{"role":"user","content":"hi"}],"max_tokens":200}'
./scripts/stop.sh --all
colab usage                                    # confirm the burn stopped
```

The last step matters: a forgotten session bills whether or not it is used.
