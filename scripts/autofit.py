#!/usr/bin/env python3
"""Find the lowest --n-cpu-moe that still fits the recipe's VRAM budget.

    python3 scripts/autofit.py recipes/qwen4-35b-a3b/16gb-192k.json
    python3 scripts/autofit.py recipes/qwen4-35b-a3b/16gb-192k.json --candidates 26,27,28

Lower values keep more experts on the GPU and are faster, but use more VRAM. The
script starts one server per candidate, waits for /health, samples the process VRAM
from nvidia-smi, then stops it. Nothing is written back to the recipe; copy the
winning value into the JSON after checking the output.
"""

from __future__ import annotations

import argparse
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

import recipe_lib

RUNS = recipe_lib.ROOT / "runs"


def gpu_used() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    return int(out)


def gpu_free() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    return int(out)


def proc_gpu(pid: int) -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            text=True,
        )
    except subprocess.CalledProcessError:
        return None
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            return int(parts[1])
    return None


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return b'"ok"' in r.read()
    except Exception:
        return False


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def try_one(argv: list[str], port: int, timeout: int, log_path: pathlib.Path) -> tuple[int | None, int | None, int | None, str | None]:
    RUNS.mkdir(exist_ok=True)
    log = open(log_path, "w")
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    started = time.monotonic()
    try:
        while time.monotonic() - started < timeout:
            if proc.poll() is not None:
                log.close()
                tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-5:])
                return None, None, None, f"exited: {tail}"
            if healthy(port):
                time.sleep(1.0)
                used = proc_gpu(proc.pid)
                free = gpu_free()
                log.close()
                return used, free, int(time.monotonic() - started), None
            time.sleep(0.5)
        log.close()
        return None, None, None, f"no /health after {timeout}s"
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("recipe")
    p.add_argument("--model")
    p.add_argument("--server")
    p.add_argument("--port", type=int)
    p.add_argument("--context", type=int)
    p.add_argument("--max-proc", type=int, help="process VRAM limit in MiB (default: recipe max_proc_mib)")
    p.add_argument("--min-free", type=int, help="free VRAM floor in MiB (default: recipe min_free_mib)")
    p.add_argument("--candidates", help="comma-separated --n-cpu-moe values (default: current..current+4)")
    p.add_argument("--timeout", type=int, default=600)
    o = p.parse_args()

    path = pathlib.Path(o.recipe)
    conf = recipe_lib.load(path)
    errors, warnings = recipe_lib.validate(conf, path)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1

    port = o.port or conf.get("port", 18100)
    if port_busy(port):
        print(f"error: port {port} is already serving; pass --port", file=sys.stderr)
        return 1

    used = gpu_used()
    if used > 800:
        print(f"error: GPU has {used} MiB in use; stop the other model first", file=sys.stderr)
        return 1

    max_proc = o.max_proc if o.max_proc is not None else conf["max_proc_mib"]
    min_free = o.min_free if o.min_free is not None else conf["min_free_mib"]
    args = conf.get("args", [])
    current = recipe_lib.arg_value(args, "--n-cpu-moe")
    if o.candidates:
        candidates = [int(x) for x in o.candidates.replace(" ", ",").split(",") if x]
    elif current is not None:
        start = int(current)
        candidates = list(range(start, start + 5))
    else:
        print("error: recipe has no --n-cpu-moe; pass --candidates", file=sys.stderr)
        return 1

    print(f"budget: process <= {max_proc} MiB, free >= {min_free} MiB", file=sys.stderr)
    winner = None
    for n in candidates:
        trial = recipe_lib.set_arg(args, "--n-cpu-moe", str(n))
        trial_conf = dict(conf, args=trial)
        argv = recipe_lib.server_argv(
            trial_conf, model=o.model, server=o.server, port=port, context=o.context
        )
        log_path = RUNS / f"autofit-{conf['name']}-{n}.log"
        print(f"== --n-cpu-moe {n} ==", file=sys.stderr, flush=True)
        vram, free, load_s, error = try_one(argv, port, o.timeout, log_path)
        if error:
            print(f"   failed: {error}", file=sys.stderr)
            continue
        print(f"   loaded in {load_s}s, process {vram} MiB, free {free} MiB", file=sys.stderr)
        if vram and vram <= max_proc and free is not None and free >= min_free:
            winner = n
            break
        print("   over budget; trying a safer placement", file=sys.stderr)

    if winner is None:
        print("\nNo candidate fit. Lower the context, quantize the KV cache, or use a smaller quant.", file=sys.stderr)
        return 1

    final = dict(conf, args=recipe_lib.set_arg(args, "--n-cpu-moe", str(winner)))
    argv = recipe_lib.server_argv(
        final, model=o.model, server=o.server, port=port, context=o.context
    )
    print(f"\nwinner: --n-cpu-moe {winner}", file=sys.stderr)
    print(recipe_lib.command_line(argv), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
