#!/usr/bin/env python3
"""Check every recipe for missing fields and impossible budgets.

    python3 scripts/validate.py
    python3 scripts/validate.py recipes/qwen4-35b-a3b/16gb-192k.json
"""

from __future__ import annotations

import pathlib
import sys

import recipe_lib


def main() -> int:
    paths = [pathlib.Path(a).resolve() for a in sys.argv[1:]] or recipe_lib.all_recipe_paths()
    if not paths:
        print("no recipes found", file=sys.stderr)
        return 1

    errors = 0
    warnings = 0
    names: dict[str, pathlib.Path] = {}

    for path in paths:
        try:
            conf = recipe_lib.load(path)
        except Exception as exc:
            print(f"error: {path}: {exc}", file=sys.stderr)
            errors += 1
            continue

        errs, warns = recipe_lib.validate(conf, path)
        for error in errs:
            print(f"error: {error}", file=sys.stderr)
        for warning in warns:
            print(f"warning: {warning}", file=sys.stderr)
        errors += len(errs)
        warnings += len(warns)

        name = conf.get("name")
        if name:
            if name in names:
                print(f"error: {path}: duplicate name {name!r} (also {names[name]})", file=sys.stderr)
                errors += 1
            else:
                names[name] = path

        rel = path.relative_to(recipe_lib.RECIPES) if path.is_relative_to(recipe_lib.RECIPES) else path
        if path.is_relative_to(recipe_lib.RECIPES) and len(rel.parts) != 2:
            print(f"warning: {path}: expected recipes/<model>/<target>.json", file=sys.stderr)
            warnings += 1
        if path.name == "_template.json":
            continue
        print(f"ok      {path}")

    print(f"\n{len(paths)} recipes, {errors} errors, {warnings} warnings", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
