#!/usr/bin/env python3
"""Write a model config that is a base config with some settings changed.

    scripts/whitepaper_variant.py configs/default.toml out.toml experts_per_token=6 routing='"soft"'

Each override is `key=value`, with the value written as TOML (`6`, `0.5`, `true`, `"soft"`).
A key already in the base file is replaced in place; a new key is appended. The model
configs are flat TOML with no tables, so this is a line edit, not a TOML rewrite.
`scripts/whitepaper.sh` uses it to build the round-two variants and their combinations.
"""

import re
import sys


def apply(text: str, overrides: list[str]) -> str:
    lines = text.rstrip("\n").split("\n")
    for override in overrides:
        key, _, value = override.partition("=")
        key, value = key.strip(), value.strip()
        if not re.fullmatch(r"[a-z_]+", key) or not value:
            raise SystemExit(f"bad override {override!r}: expected key=value")
        pattern = re.compile(rf"^{key}\s*=")
        hits = [index for index, line in enumerate(lines) if pattern.match(line)]
        if len(hits) > 1:
            raise SystemExit(f"{key} appears {len(hits)} times in the base config")
        if hits:
            lines[hits[0]] = f"{key} = {value}"
        else:
            lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    base, out, overrides = sys.argv[1], sys.argv[2], sys.argv[3:]
    with open(base) as handle:
        text = handle.read()
    header = f"# Generated from {base} with: {' '.join(overrides) or '(no changes)'}\n"
    with open(out, "w") as handle:
        handle.write(header + apply(text, overrides))


if __name__ == "__main__":
    main()
