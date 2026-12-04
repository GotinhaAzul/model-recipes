#!/usr/bin/env python3
"""Start llama-server from a recipe.

    python3 scripts/run.py recipes/qwen4-35b-a3b/16gb-192k.json
    python3 scripts/run.py recipes/qwen4-35b-a3b/16gb-192k.json --model /data/model.gguf
    python3 scripts/run.py recipes/qwen4-35b-a3b/16gb-192k.json --dry-run

Overrides are deliberately limited to the things that change per machine: the model
path, the llama-server binary, the port, the host and the context size. Everything
else comes from the recipe, so the measured configuration stays intact.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys

import recipe_lib


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("recipe", help="path to a recipe JSON file")
    p.add_argument("--model", help="override the model path from the recipe")
    p.add_argument("--server", help="override the llama-server binary")
    p.add_argument("--port", type=int)
    p.add_argument("--host")
    p.add_argument("--context", type=int)
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    o = p.parse_args()

    path = pathlib.Path(o.recipe)
    if not path.exists():
        print(f"recipe not found: {path}", file=sys.stderr)
        return 1

    conf = recipe_lib.load(path)
    errors, warnings = recipe_lib.validate(conf, path)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1

    if o.host:
        conf["host"] = o.host
    argv = recipe_lib.server_argv(
        conf, model=o.model, server=o.server, port=o.port, context=o.context
    )

    model_path = argv[argv.index("-m") + 1]
    if o.dry_run:
        print(recipe_lib.command_line(argv))
        return 0
    if not pathlib.Path(model_path).is_file():
        print(f"model not found: {model_path}", file=sys.stderr)
        print("Place the GGUF there or pass --model /path/to/model.gguf", file=sys.stderr)
        print("The recipe's model_info.source is the HF repository it comes from.", file=sys.stderr)
        return 1

    server = argv[0]
    if not (shutil.which(server) or pathlib.Path(server).is_file()):
        print(f"llama-server not found: {server}", file=sys.stderr)
        print("Build it from https://github.com/ggml-org/llama.cpp or pass", file=sys.stderr)
        print("--server /path/to/llama-server. `python3 scripts/doctor.py` prints what", file=sys.stderr)
        print("this machine is missing.", file=sys.stderr)
        return 1

    print(recipe_lib.command_line(argv), file=sys.stderr, flush=True)
    os.execvp(argv[0], argv)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
