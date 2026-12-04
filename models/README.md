# Model weights

The recipes expect their GGUF files here, under `models/<model-folder>/`. This directory is
gitignored: the weights never enter the repository, only the recipe that describes how to serve
them.

```
models/
  qwen4-35b-a3b/
    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
  qwen3.5-35b-a3b/
    Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf
```

The download command for each recipe is in the top-level README and in the recipe's own
README. Any other location works too — pass `--model /path/to/file.gguf` to
`scripts/run.py`.

Split models are several files: pass the first shard (`-00001-of-000NN`) and keep the rest in
the same directory, because llama.cpp resolves them through the split metadata inside the file.
