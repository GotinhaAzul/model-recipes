# Qwen4-35B-A3B — 16 GB VRAM, 192K context

Qwen4-35B-A3B is the December 2026 35B-class MoE from Alibaba: 35B main parameters,
about 3B active per token, a 20.5B-parameter n-gram table, a 2B MTP head, and a native
1,048,576-token context. The full UD-IQ4_XS GGUF is about 29.8 GiB, so the interesting
question is not whether it fits on one 16 GB card (it does not) but which parts to keep
on the card and which parts to leave in 32 GB of host RAM.

This recipe serves it at **196,608 tokens** on an RTX 5060 Ti 16 GB and a Ryzen 5 5500
with 32 GB of DDR4, using llama.cpp's per-layer MoE placement.

| | |
|---|---|
| Recipe | [`16gb-192k.json`](16gb-192k.json) |
| Model | Qwen4-35B-A3B, UD-IQ4_XS, 29.8 GiB, MTP head |
| Hardware | RTX 5060 Ti 16 GB, Ryzen 5 5500, 32 GB DDR4-3200 |
| Context | 196,608 (native 1,048,576) |
| Peak VRAM | 14,224 MiB (1,296 MiB free) |
| Decode | 59.2 tok/s code, 48.6 tok/s prose, 50.7 tok/s at 32K, 36.9 tok/s at 196K |
| Prefill | 1,074 / 1,227 / 1,197 tok/s at 2K / 8K / 32K, 1,100 tok/s at 196K |
| Load | 20.1 s from a cold page cache with `mmap` |
| Host RAM | 22.6 GiB peak RSS, no swap |

## Get the model

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models/qwen4-35b-a3b
```

That fetches the two shards into `models/qwen4-35b-a3b/`, which is where the recipe looks.
No `hf` CLI: `pip install huggingface_hub`, or download the same two files from the repository
page. Pass the `-00001-of-00002` shard to llama.cpp; it finds the second through the split
metadata. Keep both files together.

## Run it

```bash
python3 scripts/run.py recipes/qwen4-35b-a3b/16gb-192k.json
```

`--model /path/to/file.gguf` serves the same recipe from anywhere.

## The launch command

```bash
llama-server \
  -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx-size 196608 \
  --gpu-layers 99 \
  --n-cpu-moe 26 \
  -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 64 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --threads 4 --threads-batch 8 \
  --batch-size 2048 --ubatch-size 2048 \
  --flash-attn on --parallel 1 --fit off \
  --load-mode mmap --cache-ram 2048 --ctx-checkpoints 4 \
  --jinja --no-context-shift \
  --reasoning-format deepseek --reasoning on
```

The JSON also carries the low-priority/no-poll flags used on this shared desktop
(`--prio -1 --poll 0 --poll-batch 0`). Drop them if the machine is dedicated to the
model; they do not change placement.

## Why it fits

Qwen4 keeps the same three levers as the older 35B-A3B recipe, plus one new one:

1. **Hybrid attention.** The 40 main blocks are 30 Gated DeltaNet blocks and 10 Qwen
   Sparse Attention (QSA) blocks. Only the QSA blocks keep a token-by-token KV cache, so
   the cache grows ten times more slowly than a 40-layer full-attention model.
2. **QSA reads a bounded window.** The indexer groups tokens in fours and lets each query
   attend to at most 2,048 tokens (512 groups), so attention does not get dramatically
   more expensive as the context grows.
3. **Sparse MoE.** 256 routed experts, top-8, plus one shared expert. Each token touches
   eight small expert networks, so 26 of the 40 expert layers can live in host RAM while
   the other 14 stay on the GPU.
4. **The n-gram table is the new lever.** The 20.5B-parameter per-layer n-gram table is
   a lookup, not a per-token matrix multiply. `-ot per_layer_token_embd=CPU` moves it to
   host RAM and frees roughly 11 GiB of VRAM. Without that override the GGUF does not fit
   on a 16 GB card at any useful context.

| Item | Approx. placement |
|---|---|
| GPU | 14 expert layers, attention, shared experts, MTP head, KV cache, compute buffers |
| CPU | 26 expert layers and the 20.5B n-gram table |
| Peak VRAM | 14,224 MiB |
| Peak RSS | 22.6 GiB |

`mmap` is intentional. `--load-mode none` would copy the full 29.8 GiB into anonymous
memory before the KV cache and compute buffers, which does not leave enough room on a
32 GiB machine. llama.cpp prints a warning about tensor overrides with `mmap`; that
warning is expected here and is not an error.

## Results

Measured on 2026-12-04 with `llama-b12977-cuda`, one server at a time, six coding prompts
and three prose prompts, 512 generated tokens, greedy unless noted.

| Metric | Value |
|---|---:|
| Decode, code (median of 6) | 59.2 tok/s |
| Decode, prose (median of 3) | 48.6 tok/s |
| Decode, sampled (temp 1.0, 8 samples) | 55.6 tok/s |
| Decode at 32K depth | 50.7 tok/s |
| Decode at 196K depth | 36.9 tok/s |
| Prefill 2K / 8K / 32K | 1,074 / 1,227 / 1,197 tok/s |
| Prefill at 195,920 tokens | 1,100 tok/s |
| MTP acceptance | 67.4%, 2.39 tokens per verify step |
| Peak process VRAM | 14,224 MiB |
| Peak RSS / swap | 22.6 GiB / 0 MiB |

Long-context retrieval passed at **98K and 190K**: three random codes hidden in a
document were read back exactly at both depths. The 10-task coding gate was not run.

The benchmark medians are lower than the live gateway's prefill numbers (about
1,450–1,550 tok/s at 32K) because the benchmark runs on a shared desktop and starts from
a cold page cache. Treat the ratios as the portable part, not the absolute tok/s.

## Tuning knobs

| Flag | Meaning | How to adapt |
|---|---|---|
| `--n-cpu-moe 26` | expert layers kept on CPU | lower one step at a time to move an expert layer to the GPU and gain speed; raise it if you need headroom. Re-run `scripts/autofit.py` after every change |
| `-ot per_layer_token_embd=CPU` | n-gram table on CPU | keep; removing it adds about 11 GiB to the GPU and will not fit on 16 GB |
| `--spec-type draft-mtp` | use the built-in MTP head | only if the GGUF has one |
| `--spec-draft-n-max 2` | MTP draft depth | 2 was best here; try 1 if CPU-bound, 3–4 only with more GPU headroom |
| `--ctx-size 196608` | context length | lower it to 131072 to free KV and possibly move another expert layer to the GPU; 1M is not practical on 32 GiB RAM |
| `--cache-type-k/v q8_0` | KV quantization | q8_0 is the default; f16 needs more VRAM than this card has at 192K |
| `--load-mode mmap` | map weights from disk | keep on a 32 GiB machine; `none` needs the full 30 GiB resident |
| `--threads 4 --threads-batch 8` | CPU expert and prefill threads | 6 physical cores: 4 generation threads, 8 prompt threads. Scale to your CPU |
| `--batch-size 2048 --ubatch-size 2048` | prefill batches | wide batches amortize CPU→GPU expert uploads; lower them if VRAM is tight |
| `--fit off` | disable automatic placement | keep; the recipe is an explicit placement, not a guess |

The safe way to change placement is:

```bash
python3 scripts/autofit.py recipes/qwen4-35b-a3b/16gb-192k.json \
  --candidates 24,25,26,27 --max-proc 15000
```

It starts one server per candidate, waits for `/health`, samples the process VRAM, and
stops it. It does not write to the recipe; copy the winning `--n-cpu-moe` value back
after confirming a full-context run.

## Caveats

- One machine, one quant, one llama.cpp build. Different RAM bandwidth, PCIe width or
  CPU will move decode and prefill; the 14.2 GiB placement is the portable part.
- The model was released on 2026-12-04. Early llama.cpp support needs a recent build with
  `--n-cpu-moe`, `-ot`, `--spec-type draft-mtp` and `--load-mode`; the recipe was measured
  with `llama-b12977-cuda`.
- Moving experts between CPU and GPU changes numerics slightly (different GEMM paths), so
  greedy output is not bit-identical to an all-GPU run.
- The 10-task coding gate was not run. Run `python3 bench/gate.py --config ... --coding`
  before relying on this recipe for a coding agent.
