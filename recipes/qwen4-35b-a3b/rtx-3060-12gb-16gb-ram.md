# Qwen4-35B-A3B on an RTX 3060 with 12 GB VRAM and 16 GB RAM

**Community report, not independently reproduced.**
[Doğukan (@DogukanUrker) shared the original run and command](https://x.com/DogukanUrker/status/2129542368403845427).
His setup used **12 GB of VRAM**, not 6 GB. It is separate from
[the 16 GB VRAM recipe measured by this repo](README.md).

## What he reported

| Configured context | Generation | Prompt processing |
|---:|---:|---:|
| 262,144 tokens | ~47 tok/s | ~1,075 tok/s |
| 524,288 tokens | ~39 tok/s | ~850 tok/s |
| 1,048,576 tokens | ~33 tok/s | ~130 tok/s |

Generation is the rate of new tokens; prompt processing is the rate of reading
input. The post does not give the prompt lengths used for these rates, peak
memory usage, or swap. The table reports the configured context, not a
verified full-context retrieval test.

## What to download

1. A [llama.cpp](https://github.com/ggml-org/llama.cpp) build with Qwen4
   support. The author's follow-up specifies **b12974 or newer**.
2. Both **IQ3_XXS** GGUF parts from
   [ISTA-DASLab's GSQ-RCO release](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/main),
   and the separate [BF16 n-gram table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf).
3. The [F16 vision projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-F16.gguf),
   which the author's command loads on the CPU.

## Try the same setup

Put both weight parts in the same folder. Run the matching context settings
from [the original post](https://x.com/DogukanUrker/status/2129542368403845427),
using the first weight part for `-m`, the BF16 n-gram file for `--ple`, and the
projector for `--mmproj`. If you saved the files in separate folders, use their
full paths. Start with the published 262K variant if you're trying this for
the first time; use all three replacements in the post, not just the context
flag. Once the server starts, send a short prompt through its local web UI
to check that it responds.

[Back to recipes](../../README.md#start-here)
