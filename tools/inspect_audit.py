#!/usr/bin/env python3
"""Inspect bimagic5 *_audit.json summaries and C++ solver CLI flags cleanly without grep hacks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


FLAG_RE = re.compile(r'strcmp\s*\(\s*argv\[[^\]]+\]\s*,\s*"(--?[A-Za-z0-9_-]+)"\s*\)')
USAGE_RE = re.compile(r'Usage:[^\n"]+', re.I)


def summarize_audits(root: Path) -> None:
    json_files = sorted(root.rglob("*.json"))
    print(f"=== bimagic5 JSON artifacts under {root} ({len(json_files)} found) ===")
    for jf in json_files[:40]:
        rel = jf.relative_to(root)
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"- {rel}: JSON_ERROR ({e})")
            continue
        if isinstance(data, dict):
            keys = list(data.keys())[:8]
            highlights = []
            for k in ("hits", "solutions", "checked", "elapsed_s", "status", "best", "count", "total"):
                if k in data and not isinstance(data[k], (dict, list)):
                    highlights.append(f"{k}={data[k]}")
                elif k in data and isinstance(data[k], list):
                    highlights.append(f"{k}_len={len(data[k])}")
            h_s = f" [{', '.join(highlights)}]" if highlights else ""
            print(f"- {rel}: dict keys={keys}{h_s}")
        elif isinstance(data, list):
            print(f"- {rel}: list len={len(data)}")


def inspect_cpp_cli(root: Path) -> None:
    cpp_files = sorted(root.rglob("*.cpp"))
    print(f"\n=== C++ solver CLI flags ({len(cpp_files)} files) ===")
    for cf in cpp_files[:30]:
        text = cf.read_text(encoding="utf-8", errors="replace")
        flags = sorted(set(FLAG_RE.findall(text)))
        usages = USAGE_RE.findall(text)[:2]
        rel = cf.relative_to(root)
        print(f"- {rel}: flags={flags or 'none'}")
        for u in usages:
            print(f"    {u.strip()}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Summarize bimagic5 audit JSONs and C++ CLI contracts.")
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="bimagic5 directory path")
    args = p.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.exists():
        print(f"inspect_audit: root not found: {root}", file=sys.stderr)
        return 2
    summarize_audits(root)
    inspect_cpp_cli(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
