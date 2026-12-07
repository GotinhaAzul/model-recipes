# Technical reference

[Back to Start here](../README.md#start-here). Run commands from the repository root.

## Check that the server answers

After starting the server, use the recipe's name as the model ID. This example uses
the measured Qwen4 recipe for **32 GB RAM and 16 GB VRAM**:

Any OpenAI-compatible client works:

```bash
curl http://127.0.0.1:18100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-16gb-192k","messages":[{"role":"user","content":"hi"}]}'
```

## What works on which machine

| | Serve a recipe | tok/s benchmark | VRAM / temperature checks |
|---|---|---|---|
| Linux + NVIDIA | yes | yes | yes (`nvidia-smi`, `sensors`) |
| Linux + AMD / Intel | yes | yes | no — the VRAM fields stay `null` |
| macOS (Metal) | yes | yes | no; RSS comes from `ps` |
| Windows (WSL2) | yes | yes | as the Linux row |

The measurement layer degrades instead of crashing: no `nvidia-smi` disables the VRAM budgets,
no `sensors` disables the thermal abort, and the run still reports tokens per second.
`scripts/doctor.py` prints exactly what is available before you start.

## Anatomy of a recipe

```jsonc
{
  "schema_version": 1,
  "name": "qwen4-35b-a3b-16gb-192k",        // unique; becomes the server --alias
  "title": "Qwen4-35B-A3B at 192K on a 16 GB GPU",
  "model": "models/qwen4-35b-a3b/....gguf", // repo-relative; --model overrides it
  "model_info": {
    "family": "Qwen4-35B-A3B", "quant": "UD-IQ4_XS",
    "size_gib": 29.8, "native_context": 1048576,
    "license": "Apache-2.0",
    "source": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"
  },
  "hardware": { "gpu": "RTX 5060 Ti 16 GB", "vram_mib": 16311, "ram_gib": 32, "cpu": "Ryzen 5 5500" },
  "context": 196608,
  "args": ["--gpu-layers", "99", "--n-cpu-moe", "26", "..."],  // the measured flags
  "min_free_mib": 500,     // VRAM floor the benchmark enforces
  "max_proc_mib": 15000,   // VRAM ceiling for the server process
  "results": { "peak_proc_mib": 14224, "decode": { "code_tok_s": 59.2 } }
}
```

- `args` must not contain `-m`, `--port`, `--host`, `--alias` or `--ctx-size`; the runner adds
  those so the same JSON both serves and benchmarks.
- `results: null` means **not measured yet**, not "fast" — `scripts/validate.py` warns about it.
- `hardware` documents the box the numbers came from. It is not a requirement: a different card
  needs a different `--n-cpu-moe`, which makes it a new recipe.

## Tuning the placement for your card

The flag that decides whether a model fits is `--n-cpu-moe N`: the first `N` layers keep their
routed experts in host RAM, the rest stay on the GPU. Higher `N` means less VRAM and slower
decode. On Qwen4 each expert layer is roughly 450 MiB — one layer is the difference between
"loads with 1.3 GiB free" and "fails to allocate the compute buffers".

Practical loop:

1. Serve once with the recipe unchanged.
2. If loading fails with `cudaMalloc failed` or `failed to allocate compute pp buffers`,
   raise `--n-cpu-moe` by 2 and retry.
3. If it loads with more than ~1.5 GiB free, lower `--n-cpu-moe` by 1 until VRAM gets tight.
4. Keep the value that leaves about 1 GiB free; that headroom protects the desktop.

On NVIDIA, `scripts/autofit.py` runs that loop for you and prints the lowest value that fits
the recipe budget:

```bash
python3 scripts/autofit.py recipes/qwen4-35b-a3b/16gb-192k.json --candidates 24,25,26
```

## Benchmarking

```bash
python3 bench/bench.py --config recipes/qwen4-35b-a3b/16gb-192k.json --quick   # about 5 min
python3 bench/bench.py --config recipes/qwen4-35b-a3b/16gb-192k.json --full    # plus a full-context fill
python3 bench/gate.py  --config recipes/qwen4-35b-a3b/16gb-192k.json --coding  # quality gate
```

`bench.py` starts its own server, measures prefill at 2K/8K/32K, decode on six coding and three
prose prompts, decode at 32K, optionally a full-context fill, and tracks peak process VRAM, RSS
and swap. It aborts a run that crosses the recipe budget or 75 °C. Every run lands in `runs/`
and `ledger.jsonl`, both gitignored.

`gate.py` hides three random codes at 50% and 97% of the context and checks they come back
exactly; `--coding` adds ten small Python tasks executed against asserts, inside `bwrap` when
it is available.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `llama-server not found` | Build llama.cpp or pass `--server /path/to/llama-server`; `doctor.py` confirms. |
| `model not found: ...` | The GGUF is not where the recipe expects. Use the download command above or pass `--model`. |
| `port 18100 busy` | Another server is running: add `--port 18101`. |
| `cudaMalloc failed` / `failed to allocate compute pp buffers` | Placement does not fit: raise `--n-cpu-moe` by 2. |
| Loads, then ~0 tok/s | The GPU fell back to CPU. Check that `llama-server` was built with your backend: `llama-server --list-devices`. |
| `tensor overrides to CPU are used with mmap enabled` | Expected with `-ot ...=CPU` plus `--load-mode mmap`. Not an error. |
| First token takes minutes | Cold page cache: the expert weights and the Engram table are read from disk on first use. The second request is fast. |
| VRAM fields are `null` in a run | This host has no `nvidia-smi`; the throughput numbers are still valid. |
| Garbled chat output | Use `/v1/chat/completions`. The recipes pass `--jinja` so the model's own template applies. |

## Repository layout

```
recipes/
  _template.json              # copy this for a new configuration
  <model>/
    <vram>gb-<context>k.json  # the recipe
    README.md                 # why it fits, alternatives, caveats
    RESULTS.md                # the raw measurements, where they exist
scripts/
  doctor.py                   # what this machine can do
  run.py                      # serve a recipe
  autofit.py                  # find a fitting --n-cpu-moe (NVIDIA)
  validate.py                 # check every recipe
  list.py                     # print / verify the index table
  sysprobe.py                 # optional probes that degrade instead of crashing
bench/
  bench.py                    # throughput and memory benchmark
  gate.py                     # long-context needles + coding gate
  tasks.py                    # the ten coding tasks
docs/
  ADDING-A-RECIPE.md          # field reference and tuning guide
```

## Design rules

- **One recipe, one target.** A model plus a VRAM/RAM target plus a context size. If the
  hardware changes enough to need a different `--n-cpu-moe`, it is a new recipe.
- **Measured or empty.** Never fill `results` from a model card or a guess. Leave it `null`
  until the benchmark has run.
- **Placement lives in the JSON.** Every flag that changes what runs where belongs in `args`.
  A thin `run.py` should be enough to reproduce the recipe.
- **Budget before speed.** The recipe states its VRAM ceiling before it states the speed. A
  configuration that leaves 100 MiB free is not a recipe for a desktop.

## Adding a recipe

```bash
cp recipes/_template.json recipes/<model>/<vram>gb-<context>k.json
# fill in model, model_info, hardware, context, args
python3 scripts/validate.py
python3 bench/bench.py --config recipes/<model>/<vram>gb-<context>k.json --quick
python3 scripts/list.py        # paste the table into README.md
```

Field-by-field rules and the placement math: [docs/ADDING-A-RECIPE.md](ADDING-A-RECIPE.md).
