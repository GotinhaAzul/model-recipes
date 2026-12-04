"""Shared helpers for reading and running recipe JSON files."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECIPES = ROOT / "recipes"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
FORBIDDEN_ARGS = {"-m", "--model", "--alias", "--host", "--port", "--ctx-size", "--ctx-length"}


def load(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_model(conf: dict, override: str | None = None) -> str:
    """Return the model path to pass to llama-server.

    Relative paths in a recipe are relative to the repository root, so recipes can
    be moved around without rewriting the path. An explicit override is used as-is.
    """
    if override:
        return override
    model = str(conf["model"])
    if os.path.isabs(model):
        return model
    return str(ROOT / model)


def arg_value(args: list[str], flag: str) -> str | None:
    try:
        i = args.index(flag)
    except ValueError:
        return None
    return args[i + 1] if i + 1 < len(args) else None


def set_arg(args: list[str], flag: str, value: str) -> list[str]:
    out = list(args)
    try:
        i = out.index(flag)
    except ValueError:
        return out + [flag, value]
    if i + 1 < len(out):
        out[i + 1] = value
    else:
        out.append(value)
    return out


def server_argv(
    conf: dict,
    *,
    model: str | None = None,
    server: str | None = None,
    port: int | None = None,
    context: int | None = None,
) -> list[str]:
    argv = [
        server or conf.get("server", "llama-server"),
        "-m", resolve_model(conf, model),
        "--alias", conf["name"],
        "--host", conf.get("host", "127.0.0.1"),
        "--port", str(port if port is not None else conf.get("port", 8080)),
        "--ctx-size", str(context if context is not None else conf["context"]),
    ]
    argv.extend(str(a) for a in conf.get("args", []))
    return argv


def command_line(argv: list[str]) -> str:
    return shlex.join(argv)


def format_number(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}"


def validate(conf: dict, path: pathlib.Path | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one recipe."""
    errors: list[str] = []
    warnings: list[str] = []
    where = f"{path}: " if path else ""

    required = ("schema_version", "name", "title", "model", "model_info", "hardware",
                "server", "port", "context", "args", "min_free_mib", "max_proc_mib",
                "results", "notes")
    for key in required:
        if key not in conf:
            errors.append(f"{where}missing {key!r}")

    if conf.get("schema_version") != 1:
        errors.append(f"{where}schema_version must be 1")

    name = conf.get("name", "")
    if not isinstance(name, str) or not NAME_RE.match(name):
        errors.append(f"{where}name must match {NAME_RE.pattern}")

    model_info = conf.get("model_info", {})
    for key in ("family", "quant", "size_gib", "native_context"):
        if key not in model_info:
            errors.append(f"{where}model_info missing {key!r}")
    if model_info.get("size_gib", 0) <= 0:
        errors.append(f"{where}model_info.size_gib must be > 0")
    if model_info.get("native_context", 0) <= 0:
        errors.append(f"{where}model_info.native_context must be > 0")

    hardware = conf.get("hardware", {})
    for key in ("gpu", "vram_mib", "ram_gib", "cpu"):
        if key not in hardware:
            errors.append(f"{where}hardware missing {key!r}")
    vram = hardware.get("vram_mib", 0)
    if vram <= 0:
        errors.append(f"{where}hardware.vram_mib must be > 0")

    context = conf.get("context", 0)
    if context <= 0:
        errors.append(f"{where}context must be > 0")
    if model_info.get("native_context") and context > model_info["native_context"]:
        errors.append(f"{where}context {context} exceeds native_context {model_info['native_context']}")

    args = conf.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        errors.append(f"{where}args must be a list of strings")
    else:
        bad = sorted({a for a in args if a in FORBIDDEN_ARGS})
        if bad:
            errors.append(f"{where}args must not contain {', '.join(bad)} (the runner adds those)")
        for flag in FORBIDDEN_ARGS:
            if flag in args:
                i = args.index(flag)
                if i + 1 < len(args):
                    warnings.append(f"{where}{flag} value {args[i + 1]!r} is ignored by the runner")

    max_proc = conf.get("max_proc_mib", 0)
    min_free = conf.get("min_free_mib", 0)
    if max_proc <= 0:
        errors.append(f"{where}max_proc_mib must be > 0")
    if min_free <= 0:
        errors.append(f"{where}min_free_mib must be > 0")
    if vram and max_proc and max_proc > vram:
        errors.append(f"{where}max_proc_mib {max_proc} exceeds hardware.vram_mib {vram}")
    if vram and max_proc and min_free and max_proc + min_free > vram:
        errors.append(f"{where}max_proc_mib + min_free_mib exceeds hardware.vram_mib ({vram})")

    results = conf.get("results", {})
    if not results.get("peak_proc_mib"):
        warnings.append(f"{where}results.peak_proc_mib is empty; benchmark it before publishing")
    if not results.get("tested_on"):
        warnings.append(f"{where}results.tested_on is empty")

    return errors, warnings


def all_recipe_paths() -> list[pathlib.Path]:
    return sorted(p for p in RECIPES.rglob("*.json") if not p.name.startswith("_"))
