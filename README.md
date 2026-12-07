# Model Recipes

Run a local AI model with settings tested on real hardware. A recipe tells you
**what to download, what command to run, and what happened on the test machine**.
No model weights are included here.

## Start here

**Pick a recipe by both RAM and VRAM.** RAM is your computer's memory; VRAM is
your graphics card's memory. A match on VRAM alone doesn't mean the model will fit.

- **32 GB RAM + 6 GB VRAM budget:** [Qwen3.5-35B-A3B, 128K context](recipes/qwen3.5-35b-a3b/README.md).
  Measured with a 6 GB cap on a 16 GB RTX 5060 Ti, not on a physical 6 GB card.
- **32 GB RAM + 16 GB VRAM:** [Qwen4-35B-A3B, 192K context](recipes/qwen4-35b-a3b/README.md).
  Measured on an RTX 5060 Ti.

These are measurements on specific machines, not a promise of the same speed on
another GPU. The number after “context” is how much text the setup can work with
at once, measured in tokens.

### Get your first reply

1. Install [llama.cpp](https://github.com/ggml-org/llama.cpp) for your system
   and Python 3.9 or newer. Make sure you can run `llama-server --version`.
   The Qwen4 guide lists the build tested.
2. In a terminal, copy this repository and check the setup:

   ```bash
   git clone https://github.com/GotinhaAzul/model-recipes
   cd model-recipes
   python3 scripts/doctor.py
   ```

3. Open the matching guide above. Follow **Get the model** to download the exact
   model files, then **Run it** to start the server. If files are split, keep
   all parts together.
4. Point an OpenAI-compatible chat client at `http://127.0.0.1:18100/v1` and use
   the value of `name` at the top of the recipe JSON as the model ID. Send a short prompt. For a terminal example, see
   [Check that the server answers](docs/REFERENCE.md#check-that-the-server-answers).

Share the **guide link**, not the raw JSON: it has the hardware, download and
run instructions together.

## Community reports

- **16 GB RAM + 12 GB VRAM:** [Qwen4-35B-A3B, up to 1M context](recipes/qwen4-35b-a3b/rtx-3060-12gb-16gb-ram.md).
  Reported by Doğukan on an RTX 3060; not reproduced by this repository. This is
  not a 6 GB VRAM setup.

## Recipes

<details>
<summary>Compare measured throughput and peak VRAM</summary>

| Recipe | Model | Hardware | Context | Peak VRAM | Decode | Prefill |
|---|---|---|---:|---:|---:|---:|
| [qwen3.5-35b-a3b-6gb-128k](recipes/qwen3.5-35b-a3b/6gb-128k.json) | Qwen3.5-35B-A3B UD-Q4_K_XL | RTX 5060 Ti 16 GB, capped at 6 GB | 131,072 | 5,562 MiB | 43.8 tok/s | 707 tok/s |
| [qwen4-35b-a3b-16gb-192k](recipes/qwen4-35b-a3b/16gb-192k.json) | Qwen4-35B-A3B UD-IQ4_XS | RTX 5060 Ti 16 GB | 196,608 | 14,224 MiB | 59.2 tok/s | 1,197 tok/s |

Decode is generation speed on the coding prompts; prefill is how fast the model
reads a 32K-token input. `python3 scripts/list.py` regenerates this table.

</details>

## Go deeper

- [Troubleshooting](docs/REFERENCE.md#troubleshooting)
- [Supported systems, placement and benchmarks](docs/REFERENCE.md)
- [Add a recipe](docs/ADDING-A-RECIPE.md)

## License

MIT for the code and documentation; see [LICENSE](LICENSE). Model weights are not included and
keep their own licenses (both recipes here target Apache-2.0 Qwen models).

This repository started as `llama-moe-6gb`, a single 35B-A3B-at-6-GB recipe. That recipe is
preserved as [`qwen3.5-35b-a3b/6gb-128k.json`](recipes/qwen3.5-35b-a3b/6gb-128k.json); the layout
now scales to any model and hardware target.
