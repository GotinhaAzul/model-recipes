# Adding a recipe

A recipe answers one question: **how do I run this model on this hardware, at this
context size, with a known VRAM budget?** If any of those three changes enough to need a
different placement, make a new recipe instead of adding conditionals to an old one.

## 1. Pick the target

Use the file name to make the target obvious:

```
recipes/<model-family>/<vram>gb-<context>k.json
```

Examples: `16gb-192k.json`, `8gb-32k.json`, `24gb-128k-q5.json`. The context suffix is
the *served* context, not the model's native maximum. Add a suffix only when two recipes
share the same VRAM and context (different quant, different KV type, MTP on/off).

One folder per model family:

```
recipes/qwen4-35b-a3b/
  README.md
  16gb-192k.json
  24gb-128k.json
```

## 2. Copy the template

```bash
cp recipes/_template.json recipes/my-model/12gb-64k.json
```

Keep `schema_version: 1`. The fields are:

| Field | What it means |
|---|---|
| `name` | Unique slug; lowercase letters, digits, `.`, `_`, `-`. Use the file name without `.json`. |
| `title` | Human sentence shown in indexes. |
| `model` | GGUF path, relative to the repository root, or absolute. Use the first shard of a split GGUF. |
| `model_info` | Family, quant, file size in GiB, native context, license, source URL, architecture notes. |
| `hardware` | GPU, VRAM in MiB, RAM in GiB, CPU, and anything that changes the numbers (PCIe width, RAM speed). |
| `server` | `llama-server`, or an absolute path if the reader must use a specific build. |
| `port` | Port for the recipe's server. The benchmark refuses to start if it is busy. |
| `context` | Served context, in tokens. |
| `system` | Default system prompt used by the benchmark's chat requests. |
| `temperature`, `top_p`, `top_k` | Sampling profile. |
| `min_free_mib` | The benchmark aborts if free VRAM drops below this. 400–600 is a good desktop default. |
| `max_proc_mib` | The benchmark aborts if the server process exceeds this. It must satisfy `max_proc_mib + min_free_mib <= hardware.vram_mib`. |
| `args` | Exact `llama-server` flags. Do not repeat `-m`, `--alias`, `--host`, `--port` or `--ctx-size`; the runner adds them. |
| `results` | Measured numbers, or `null` where you have not measured. Never fill from a model card. |
| `notes` | What you tried, why the placement works, and what you rejected. |

## 3. Choose the placement

The goal is to keep the GPU busy with the parts that benefit most, and leave the parts
that are cheap to stream in host RAM.

### MoE models (the common case here)

1. Count the blocks. `block_count` in the GGUF metadata includes the MTP block. A file
   with 41 blocks and `nextn_predict_layers=1` has 40 main blocks plus one MTP block.
2. Start with all expert layers on the CPU:

   ```text
   --n-cpu-moe <block_count - 1>
   ```

   The last expert block and the MTP head stay on the GPU.
3. Lower `--n-cpu-moe` one step at a time. Each step moves one expert layer to the GPU,
   adds roughly 400–800 MiB of VRAM at 4-bit, and usually raises decode speed.
4. Stop when the process no longer fits the budget, then go back one step. Use
   `scripts/autofit.py` to do this mechanically.
5. Move cheap tensors to the CPU with `-ot` if you need a little more headroom:
   `token_embd=CPU` for a normal token embedding, `per_layer_token_embd=CPU` for
   Qwen4's 20.5B n-gram table. These are lookups; the GPU does not need them.

### Dense models

There is no `--n-cpu-moe`. Use partial offload instead:

```text
--gpu-layers <N>
```

Start with `N = 0`, then raise it until VRAM is nearly full. `--fit off` keeps llama.cpp
from changing your placement behind your back.

### Context and KV cache

The KV cache grows linearly with `--ctx-size`. As a rough q8_0 estimate for a
full-attention model:

```text
KV MiB ≈ full_attention_layers × context × kv_heads × (key_dim + value_dim) × 1.06 / 2^20
```

For example, Qwen3.5-35B-A3B has 11 full-attention blocks, 2 KV heads, 256-dim keys and
values, so 131,072 tokens costs about 1,496 MiB. Hybrid models (Gated DeltaNet, SSM,
sliding-window blocks) keep only a fraction of that; run with `-lv 5` once and read the
`KV self size` line if you need the exact number.

If context does not fit:

- lower `--ctx-size` first (128K → 96K → 64K);
- keep `--cache-type-k/v q8_0` (f16 doubles the cache);
- raise `--n-cpu-moe` by one;
- use a smaller quant.

### MTP / speculative decoding

If the GGUF has an MTP head (`nextn_predict_layers > 0`), enable it:

```text
--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 64
```

- `--spec-draft-n-max 1` when experts are on the CPU: the union of experts grows with
  every draft row, so depth 2 often costs more than it saves.
- `2–4` when most experts are on the GPU and you have headroom.
- Measure acceptance; if it is below ~40%, try depth 1.

### `mmap` vs `none`

- `--load-mode mmap` maps the GGUF and lets the kernel evict pages. It is the right
  default when the file is close to the size of RAM.
- `--load-mode none` reads the whole file into anonymous memory. It can be faster at
  prefill, but it needs the full file size *plus* KV and compute buffers resident. On a
  32 GiB machine with a 30 GiB model, that swaps.

The server prints a warning when `-ot` is combined with `mmap`. That warning is expected;
it is telling you the override cannot avoid the mapping, not that the run is invalid.

## 4. Measure

Stop every other model first; the benchmark refuses to run on a busy GPU.

```bash
python3 scripts/validate.py recipes/my-model/12gb-64k.json
python3 bench/bench.py --config recipes/my-model/12gb-64k.json --full
python3 bench/gate.py  --config recipes/my-model/12gb-64k.json --coding
```

`bench.py` writes a JSON result and a log to `runs/`, and appends a summary line to
`ledger.jsonl`. Read the result file, not just the last line. If the run aborted, the
`abort` field says why (thermal limit, free VRAM floor, or process VRAM ceiling).

Set the budget from the measured peak, not from the model size:

- leave at least 500 MiB free for the desktop/compositor;
- `max_proc_mib` should be the measured peak plus 500–800 MiB;
- keep `max_proc_mib + min_free_mib` below `hardware.vram_mib`.

Then fill `results` from the benchmark JSON. Use medians. Record `tested_on`, the
llama.cpp build, peak VRAM, peak RSS, swap, decode and prefill. If you did not run the
quality gate, say so instead of inventing a pass.

## 5. Publish

1. `python3 scripts/validate.py` — fix all errors; warnings about empty results are
   acceptable only for a draft recipe.
2. `python3 scripts/list.py` — paste the table into the top-level README.
   Add a plain-language link under **Start here** and put the download, run
   instructions, and hardware limits together in a shareable guide. If another
   recipe already lives in the same model folder, use a dedicated page or anchor.
3. Add a `README.md` next to the recipe if the model needs an explanation longer than
   the `notes` array: why it fits, the placement table, knobs, caveats.
4. Commit the recipe and its results together. A recipe without results is a draft.

## Review checklist

- [ ] `name` is unique and matches the file name.
- [ ] `args` does not repeat `-m`, `--alias`, `--host`, `--port` or `--ctx-size`.
- [ ] `context` is not larger than `model_info.native_context`.
- [ ] `max_proc_mib + min_free_mib <= hardware.vram_mib`.
- [ ] `results.tested_on` is set and every published number has a matching run.
- [ ] `notes` explains any non-obvious flag, especially `-ot`, `--load-mode` and MTP depth.
- [ ] The top-level table was regenerated with `scripts/list.py`.

## When to make a new recipe instead of editing one

- Different GPU or VRAM budget.
- Different context size that changes the placement or the KV budget.
- Different quant that changes the file size by more than a few percent.
- Different llama.cpp build with a materially different `--n-cpu-moe` behaviour.
- Same hardware but a different goal: maximum speed vs minimum VRAM vs maximum context.

Editing an existing recipe is fine for corrections (a typo, a wrong path, a re-measured
number). It is not fine to silently change the target and keep the old results.
