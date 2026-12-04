# Qwen3.5-35B-A3B — 6 GB VRAM, 128K context

The original recipe in this repository: a 21.2 GiB Q4_K_XL MoE served inside a hard
6 GB VRAM budget without quantizing the weights or the KV cache further than q8_0.

| | |
|---|---|
| Recipe | [`6gb-128k.json`](6gb-128k.json) |
| Model | Qwen3.5-35B-A3B, UD-Q4_K_XL, 21.2 GiB, MTP head |
| Hardware | RTX 5060 Ti 16 GB capped at 6 GB, Ryzen 5 5500, 32 GB DDR4 |
| Context | 131,072 |
| Peak VRAM | 5,562 MiB (582 MiB free under the 6 GB cap) |
| Decode | 43.8 tok/s code, 39.6 tok/s prose, 29.6 tok/s at 131K |
| Prefill | 676 / 717 / 707 tok/s at 2K / 8K / 32K, 616 tok/s at 130K |

## Get the model

```bash
hf download unsloth/Qwen3.5-35B-A3B-GGUF --include "Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf" \
  --local-dir models/qwen3.5-35b-a3b
```

That puts the 22 GB file where the recipe looks. No `hf` CLI: `pip install huggingface_hub`,
or download it from the repository page.

## Run it

```bash
python3 scripts/run.py recipes/qwen3.5-35b-a3b/6gb-128k.json
```

`--model /path/to/file.gguf` serves the same recipe from anywhere.

## Why it fits

1. **Hybrid attention.** Only 11 of the 41 blocks are full attention; the other 30 are
   linear-attention/SSM. At 128K the q8_0 KV cache is 1,496 MiB, not the 12+ GiB a
   41-layer full-attention model would need.
2. **Sparse MoE.** 256 experts, top-8. Each token reads roughly 3% of the expert weights,
   so 40 of the 41 expert layers can live in host RAM and cost about 1 GiB of reads per
   verify step.
3. **Built-in MTP.** The model has an MTP head (`nextn_predict_layers=1`). Draft depth 1
   yields about 1.9 tokens per verify step; depth 2 does not pay for itself because the
   union of experts grows almost linearly with the number of rows.

| Item | MiB |
|---|---:|
| GPU model buffer (dense + head + shared experts + MTP layer) | 2,410 |
| KV q8_0 @ 128K | 1,496 |
| Compute buffers, recurrent state, CUDA context, draft context | ~1,656 |
| **Peak** | **5,562** |

`-ot token_embd=CPU` moves the token embedding (515 MiB) to the CPU. It is a one-row
lookup per token, so the cost is negligible, and it buys enough headroom to keep the
last expert layer on GPU.

## Tuning knobs

| Flag | Meaning | How to adapt |
|---|---|---|
| `--n-cpu-moe 40` | expert layers kept on CPU | total blocks − 1 keeps the MTP block on GPU; lower it until the card rejects the load |
| `-ot token_embd=CPU` | embedding on CPU | keep; frees ~0.5 GiB on most models |
| `--spec-type draft-mtp` | use the MTP head | only if the GGUF has one |
| `--spec-draft-n-max 1` | draft depth | 1 when experts are on CPU; 2–4 when they are on GPU |
| `--ctx-size 131072` | context length | KV scales linearly with it |
| `--cache-type-k/v q8_0` | KV quantization | q8_0 is the sweet spot; f16 if VRAM allows |
| `--load-mode none` | read weights into RAM | `mmap` avoids a second copy but was 8% slower in prefill here |
| `--threads 4` | CPU expert threads | physical cores − 2, leaving room for the main thread |

`n-cpu-moe 39` was faster (48 tok/s) but used 6,048 MiB and left less than 500 MiB of
headroom; `n-cpu-moe 41` used 5,220 MiB but lost 10–17% of throughput. `40` is the best
fit under a hard 6 GB budget with 500 MiB of headroom.

## Reproduce

```bash
python3 bench/bench.py --config recipes/qwen3.5-35b-a3b/6gb-128k.json --full
python3 bench/gate.py --config recipes/qwen3.5-35b-a3b/6gb-128k.json --coding
```

The rejected variants, per-prompt medians and measurement method are in
[RESULTS.md](RESULTS.md). The short version: depth 0 lost 42%, depth 2 used more VRAM
for no prose gain, `mmap` lost 8% prefill, and `poll 50` lost 15%.

## Caveats

- These numbers are from one machine and one model. Different RAM bandwidth, PCIe width
  or CPU will move the decode/prefill numbers; the VRAM budget is the portable part.
- The quality gate (needle retrieval at 65K/127K plus a coding suite) was interrupted in
  the original run. The 131K fill was verified end-to-end, but retrieval accuracy at full
  context was not certified. Run `bench/gate.py` before relying on 128K for critical work.
- Moving experts between CPU and GPU changes numerics slightly (different GEMM paths), so
  greedy output is not bit-identical to an all-GPU run.
