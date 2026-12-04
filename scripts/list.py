#!/usr/bin/env python3
"""Print the recipe index as a Markdown table.

    python3 scripts/list.py

The table is what goes in the top-level README. Numbers come from each recipe's
`results` block; empty results show as an em dash.
"""

from __future__ import annotations

import json
import pathlib
import sys

import recipe_lib


def cell(value, digits: int = 1) -> str:
    return recipe_lib.format_number(value, digits)


def table() -> str:
    out = [
        "| Recipe | Model | Hardware | Context | Peak VRAM | Decode | Prefill |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for path in recipe_lib.all_recipe_paths():
        conf = recipe_lib.load(path)
        rel = path.relative_to(recipe_lib.ROOT)
        info = conf.get("model_info", {})
        hw = conf.get("hardware", {})
        res = conf.get("results", {})
        dec = res.get("decode", {})
        pre = res.get("prefill", {})
        decode = dec.get("code_tok_s") or dec.get("at_full_tok_s") or dec.get("prose_tok_s")
        prefill = pre.get("32k_tok_s") or pre.get("full_tok_s") or pre.get("8k_tok_s")
        model = f"{info.get('family', '?')} {info.get('quant', '')}".strip()
        out.append(
            f"| [{conf.get('name', path.stem)}]({rel}) "
            f"| {model} "
            f"| {hw.get('gpu', '?')} "
            f"| {cell(conf.get('context'))} "
            f"| {cell(res.get('peak_proc_mib'))} MiB "
            f"| {cell(decode)} tok/s "
            f"| {cell(prefill)} tok/s |"
        )
    return "\n".join(out)


def readme_table() -> str | None:
    """The recipe table as it currently sits in README.md, if present."""
    readme = recipe_lib.ROOT / "README.md"
    if not readme.is_file():
        return None
    lines = readme.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("| Recipe |")), None)
    if start is None:
        return None
    block = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        block.append(line.rstrip())
    return "\n".join(block)


def main() -> int:
    generated = table()
    if "--check" in sys.argv:
        current = readme_table()
        if current is None:
            print("README.md has no recipe table", file=sys.stderr)
            return 1
        if current.strip() != generated.strip():
            print("README recipe table is stale; run `python3 scripts/list.py` "
                  "and paste the output", file=sys.stderr)
            print("--- README ---\n" + current, file=sys.stderr)
            print("--- generated ---\n" + generated, file=sys.stderr)
            return 1
        print("README recipe table matches the recipes")
        return 0

    print(generated)
    if "--json" in sys.argv:
        data = [recipe_lib.load(p) for p in recipe_lib.all_recipe_paths()]
        print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
