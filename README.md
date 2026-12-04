# Model Recipes

Measured llama.cpp configurations for running local models on hardware you actually
have. A recipe is one JSON file: the model, the GPU/RAM target, the context size, the
exact serving flags, the VRAM budget and the numbers that configuration produced.

No wrapper framework. No model downloads. Copy the JSON, point it at your GGUF, run it.

## Recipes

| Recipe | Model | Hardware | Context | Peak VRAM | Decode | Prefill |
|---|---|---|---:|---:|---:|---:|
| [qwen4-35b-a3b-16gb-192k](recipes/qwen4-35b-a3b/16gb-192k.json) | Qwen4-35B-A3B UD-IQ4_XS | RTX 5060 Ti 16 GB | 196,608 | 14,224 MiB | 59.2 tok/s | 1,197 tok/s |
| [qwen3.5-35b-a3b-6gb-128k](recipes/qwen3.5-35b-a3b/6gb-128k.json) | Qwen3.5-35B-A3B UD-Q4_K_XL | 6 GB VRAM slice | 131,072 | 5,562 MiB | 43.8 tok/s | 707 tok/s |

Decode is the median coding-prompt result; prefill is 32K. Full results, variants and
caveats are in each recipe's folder.

## Quick start

```bash
git clone https://github.com/GotinhaAzul/model-recipes
cd model-recipes

# 1. See what is available
python3 scripts/list.py

# 2. Put the GGUF under models/ (or keep it anywhere)
#    recipes/qwen4-35b-a3b/16gb-192k.json expects:
#    models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# 3. Serve it
python3 scripts/run.py recipes/qwen4-35b-a3b/16gb-192k.json \
  --model /data/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Not sure? Print the command without starting anything.
python3 scripts/run.py recipes/qwen4-35b-a3b/16gb-192k.json --dry-run
```

If `llama-server` is not on `PATH`, add `--server /path/to/llama-server`. The runner
only overrides the model, server, host, port and context; everything else comes from the
recipe so the measured placement stays intact.

Requirements: a recent llama.cpp build (the Qwen4 recipe was measured with
`llama-b12977-cuda`), Python 3.9+, `nvidia-smi` for the VRAM checks, and Linux for the
`/proc` memory sampling in the benchmark. The server itself can use any llama.cpp
backend; the launch command is portable.

## What is in a recipe

```jsonc
{
  "name": "qwen4-35b-a3b-16gb-192k",
  "title": "Qwen4-35B-A3B at 192K on a 16 GB GPU",
  "model": "models/qwen4-35b-a3b/....gguf",
  "model_info": { "quant": "UD-IQ4_XS", "size_gib": 29.8, "native_context": 1048576 },
  "hardware": { "gpu": "RTX 5060 Ti 16 GB", "vram_mib": 16311, "ram_gib": 32 },
  "context": 196608,
  "args": ["--gpu-layers", "99", "--n-cpu-moe", "26", "..."],
  "min_free_mib": 500,
  "max_proc_mib": 15000,
  "results": { "peak_proc_mib": 14224, "decode": { "code_tok_s": 59.2 } }
}
```

- `model` is relative to the repository root, so recipes stay portable. `--model`
  overrides it.
- `args` is the exact `llama-server` argument list. It must not repeat `-m`, `--port`,
  `--host`, `--alias` or `--ctx-size`; the runner adds those.
- `min_free_mib` and `max_proc_mib` are guard rails for the benchmark and autofit tools.
  They are not enforced by llama.cpp.
- `results` is what the configuration actually measured. `null` means "not benchmarked
  yet", not "fast".

## Adding a recipe

1. Copy the template and name it for the model and target:

   ```bash
   cp recipes/_template.json recipes/my-model/12gb-64k.json
   ```

2. Fill in `model`, `model_info`, `hardware`, `context` and `args`. Start from an
   existing recipe with a similar architecture; the placement rules are in
   [docs/ADDING-A-RECIPE.md](docs/ADDING-A-RECIPE.md).

3. Check the JSON:

   ```bash
   python3 scripts/validate.py
   ```

4. Measure it and paste the numbers into `results`:

   ```bash
   python3 bench/bench.py --config recipes/my-model/12gb-64k.json --full
   python3 bench/gate.py  --config recipes/my-model/12gb-64k.json --coding
   ```

5. Update the table at the top with `python3 scripts/list.py`.

If the card is too small, `scripts/autofit.py` tries successively safer
`--n-cpu-moe` values and reports the fastest one that loads under the recipe's budget:

```bash
python3 scripts/autofit.py recipes/my-model/12gb-64k.json --candidates 20,21,22
```

## Repository layout

```
recipes/
  _template.json              # copy this for a new configuration
  qwen3.5-35b-a3b/            # one folder per model
    6gb-128k.json
    README.md
    RESULTS.md                # detailed variants and method
  qwen4-35b-a3b/
    16gb-192k.json
    README.md
scripts/
  run.py                      # serve a recipe
  autofit.py                  # find a fitting --n-cpu-moe
  validate.py                 # check every recipe
  list.py                     # print the index table
bench/
  bench.py                    # throughput and VRAM benchmark
  gate.py                     # long-context needles + coding tests
  tasks.py                    # coding suite
docs/
  ADDING-A-RECIPE.md          # field reference and tuning guide
```

## The benchmark

`bench/bench.py` starts its own server on the recipe's port, measures prefill at
2K/8K/32K, decode on six coding and three prose prompts at greedy and profile sampling,
decode at 32K, an optional full-context fill, and tracks peak process VRAM, RSS and swap.
`--max-proc` aborts a variant that does not fit. Every run is written to `runs/` and
appended to `ledger.jsonl` (both gitignored).

`bench/gate.py` checks long-context retrieval with three random codes hidden at 50% and
97% of the configured context, then optionally runs ten small Python tasks in a sandbox.
Generated code is untrusted; use a container if `bwrap` is not enough.

## Design rules

- **One recipe, one target.** A model plus a VRAM/RAM target plus a context size. If the
  hardware changes enough to need a different `--n-cpu-moe`, it is a new recipe.
- **Measured or empty.** Do not fill `results` from a model card or a guess. Leave it
  `null` until the benchmark has run.
- **Placement in the JSON.** Every flag that changes what runs where belongs in `args`.
  A thin `run.py` should be enough to reproduce the recipe.
- **Budget first.** The recipe states the VRAM ceiling before it states the speed.
  A fast config that leaves 100 MiB free is not a recipe for a desktop.

## License

MIT for the code and documentation. Model weights are not included; each model keeps its
own license (the Qwen recipes target Apache-2.0 models). See [LICENSE](LICENSE).

This repository started as `llama-moe-6gb`, a single 35B-A3B-at-6-GB recipe. That recipe
is preserved as [`qwen3.5-35b-a3b/6gb-128k.json`](recipes/qwen3.5-35b-a3b/6gb-128k.json);
the layout now scales to any model and hardware target.
