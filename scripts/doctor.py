#!/usr/bin/env python3
"""Check that this machine can run the recipes.

    python3 scripts/doctor.py
    python3 scripts/doctor.py --server /opt/llama.cpp/llama-server

Prints what was found and what will be unavailable, then exits 0 when a recipe
can be served. Nothing here is required to *read* the repository.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import recipe_lib
import sysprobe


def server_version(server: str) -> str | None:
    path = shutil.which(server) or (server if pathlib.Path(server).is_file() else None)
    if not path:
        return None
    for flag in ("--version", "-v"):
        try:
            out = subprocess.run([path, flag], capture_output=True, text=True,
                                 timeout=15).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if out:
            return out.splitlines()[0][:120]
    return "found (version not reported)"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="llama-server",
                        help="llama-server binary or path (default: llama-server)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    recipes = recipe_lib.all_recipe_paths()
    version = server_version(args.server)
    gpu = sysprobe.gpu_stats()
    report = {
        "python": sys.version.split()[0],
        "python_ok": sys.version_info >= (3, 9),
        "server": args.server,
        "server_version": version,
        "server_found": version is not None,
        "gpu": None if not gpu else {"used_mib": gpu[0], "free_mib": gpu[1], "temp_c": gpu[2]},
        "procfs": pathlib.Path("/proc").is_dir(),
        "lm_sensors": sysprobe.have("sensors"),
        "bwrap": sysprobe.have("bwrap"),
        "recipes": len(recipes),
        "probe": sysprobe.describe(),
    }
    report["ready_to_serve"] = bool(report["python_ok"] and report["server_found"])

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        mark = lambda ok: "ok  " if ok else "MISS"
        print(f"{mark(report['python_ok'])} python {report['python']} (needs 3.9+)")
        print(f"{mark(report['server_found'])} llama-server: {version or 'not on PATH — pass --server /path/to/llama-server'}")
        print(f"{'ok  ' if gpu else 'note'} GPU memory: "
              f"{'%.0f MiB free, %.0f C' % (gpu[1], gpu[2]) if gpu else 'no NVIDIA readings (benchmarks still measure tok/s)'}")
        print(f"     CPU temperature: {'lm-sensors present' if report['lm_sensors'] else 'unavailable (thermal abort disabled)'}")
        print(f"     sandbox for the coding gate: {'bwrap' if report['bwrap'] else 'none (fallback: temp dir)'}")
        print(f"     recipes: {report['recipes']}")
        print(f"     {report['probe']}")
        print()
        print("ready to serve" if report["ready_to_serve"]
              else "not ready: install llama.cpp or pass --server")
    return 0 if report["ready_to_serve"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
