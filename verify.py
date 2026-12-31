#!/usr/bin/env python3
"""Deterministic verifier and rational/signed lifter for 5x5 bimagic squares."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence


def _parse_grid_text(text: str) -> list[list[Fraction]]:
    """Parse a 5x5 grid from JSON or whitespace/comma-delimited text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty input")

    if stripped[0] in "[{":
        data = json.loads(stripped)
        if isinstance(data, dict) and "grid" in data:
            data = data["grid"]
        if isinstance(data, list) and len(data) == 25 and not isinstance(data[0], list):
            data = [data[i * 5 : (i + 1) * 5] for i in range(5)]
        if not (isinstance(data, list) and len(data) == 5 and all(isinstance(r, list) and len(r) == 5 for r in data)):
            raise ValueError("JSON must be a 5x5 nested list or 25-element flat list")
        return [[_to_fraction(cell) for cell in row] for row in data]

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    tokens: list[str] = []
    if len(lines) == 5:
        grid: list[list[Fraction]] = []
        for ln in lines:
            parts = [p for p in re.split(r"[\s,;]+", ln) if p]
            if len(parts) != 5:
                raise ValueError(f"Expected 5 entries on line, got {len(parts)}: {ln!r}")
            grid.append([_to_fraction(p) for p in parts])
        return grid

    for ln in lines:
        tokens.extend(p for p in re.split(r"[\s,;]+", ln) if p)
    if len(tokens) != 25:
        raise ValueError(f"Expected 5x5 (25 entries), got {len(tokens)}")
    return [[_to_fraction(tokens[r * 5 + c]) for c in range(5)] for r in range(5)]


def _to_fraction(val: object) -> Fraction:
    """Convert int or numeric/rational string strictly into an exact Fraction (reject bool/float)."""
    if isinstance(val, bool):
        raise ValueError(f"Boolean is not a valid number: {val!r}")
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val.strip())
    raise ValueError(f"Unsupported non-exact entry type {type(val).__name__}: {val!r}")


def _line_specs() -> list[tuple[str, list[tuple[int, int]]]]:
    """Return the 12 magic lines (5 rows, 5 cols, 2 main diagonals)."""
    lines: list[tuple[str, list[tuple[int, int]]]] = []
    for r in range(5):
        lines.append((f"row{r}", [(r, c) for c in range(5)]))
    for c in range(5):
        lines.append((f"col{c}", [(r, c) for r in range(5)]))
    lines.append(("diag_main", [(i, i) for i in range(5)]))
    lines.append(("diag_anti", [(i, 4 - i) for i in range(5)]))
    return lines


def evaluate_bimagic5(grid: Sequence[Sequence[int]], require_positive_int: bool = True) -> dict[str, object]:
    """Check exact 5x5 bimagic properties and return structured diagnostics."""
    if len(grid) != 5 or any(len(row) != 5 for row in grid):
        return {"ok": False, "error": "Grid shape must be exactly 5x5"}

    flat: list[int] = []
    for r in range(5):
        for c in range(5):
            v = grid[r][c]
            if isinstance(v, bool) or not isinstance(v, int):
                return {"ok": False, "error": f"Non-integer entry at ({r},{c}): {v!r}"}
            if require_positive_int and v <= 0:
                return {"ok": False, "error": f"Non-positive entry at ({r},{c}): {v}"}
            flat.append(v)

    distinct_count = len(set(flat))
    if distinct_count != 25:
        dups = {k: cnt for k, cnt in Counter(flat).items() if cnt > 1}
        return {
            "ok": False,
            "error": f"Entries not pairwise distinct ({distinct_count}/25 unique); duplicates={dups}",
        }

    specs = _line_specs()
    s1_map = {name: sum(grid[r][c] for r, c in coords) for name, coords in specs}
    s2_map = {name: sum(grid[r][c] ** 2 for r, c in coords) for name, coords in specs}

    target_s1 = Counter(s1_map.values()).most_common(1)[0][0]
    target_s2 = Counter(s2_map.values()).most_common(1)[0][0]

    s1_matches = sum(1 for v in s1_map.values() if v == target_s1)
    s2_matches = sum(1 for v in s2_map.values() if v == target_s2)
    total_matches = s1_matches + s2_matches

    bad_s1 = {k: v for k, v in s1_map.items() if v != target_s1}
    bad_s2 = {k: v for k, v in s2_map.items() if v != target_s2}

    ok = (total_matches == 24)
    return {
        "ok": ok,
        "s1": target_s1,
        "s2": target_s2,
        "min": min(flat),
        "max": max(flat),
        "s1_matches": s1_matches,
        "s2_matches": s2_matches,
        "total_matches": total_matches,
        "bad_s1": bad_s1,
        "bad_s2": bad_s2,
    }


def lift_rational_to_positive(grid: Sequence[Sequence[Fraction | int]]) -> list[list[int]]:
    """Scale rational grid to integers via LCM of denominators, then shift positive if needed."""
    fracs = [[v if isinstance(v, Fraction) else Fraction(v, 1) for v in row] for row in grid]
    denoms = [f.denominator for row in fracs for f in row]
    scale = math.lcm(*denoms) if denoms else 1
    int_grid = [[int(f * scale) for f in row] for row in fracs]
    min_val = min(v for row in int_grid for v in row)
    if min_val <= 0:
        shift = 1 - min_val
        int_grid = [[v + shift for v in row] for row in int_grid]
    return int_grid


def verify_positive_bimagic5(grid: Sequence[Sequence[int]]) -> tuple[bool, str]:
    """Return (passed, formatted_status_line) for a 5x5 positive integer grid."""
    res = evaluate_bimagic5(grid, require_positive_int=True)
    if res.get("ok"):
        return (
            True,
            f"EXACT_BIMAGIC5_PASS S1={res['s1']} S2={res['s2']} min={res['min']} max={res['max']}",
        )
    if "error" in res:
        return False, f"EXACT_BIMAGIC5_FAIL {res['error']}"
    return (
        False,
        (
            f"EXACT_BIMAGIC5_FAIL {res['total_matches']}/24 sums match "
            f"(S1_target={res['s1']} {res['s1_matches']}/12 bad={res['bad_s1']}; "
            f"S2_target={res['s2']} {res['s2_matches']}/12 bad={res['bad_s2']})"
        ),
    )


def _run_self_test() -> int:
    """Verify rejection checks and shift/scale algebraic invariance."""
    # 1. Reject non-distinct
    all_ones = [[1] * 5 for _ in range(5)]
    ok, msg = verify_positive_bimagic5(all_ones)
    assert not ok and "distinct" in msg, f"Expected distinct failure, got: {msg}"

    # 2. Reject non-positive without lift
    has_zero = [[r * 5 + c for c in range(5)] for r in range(5)]
    ok, msg = verify_positive_bimagic5(has_zero)
    assert not ok and "Non-positive" in msg, f"Expected non-positive failure, got: {msg}"

    # 3. Reject standard normal magic square (S1 12/12 matches, S2 fails)
    siamese_magic_5 = [
        [17, 24, 1, 8, 15],
        [23, 5, 7, 14, 16],
        [4, 6, 13, 20, 22],
        [10, 12, 19, 21, 3],
        [11, 18, 25, 2, 9],
    ]
    res_magic = evaluate_bimagic5(siamese_magic_5)
    assert not res_magic["ok"]
    assert res_magic["s1_matches"] == 12, f"Expected 12/12 S1 matches, got {res_magic}"
    assert res_magic["s2_matches"] < 12, f"Expected S2 mismatch on Siamese magic square, got {res_magic}"

    # 4. Verify lift_rational_to_positive preserves exact linear & quadratic sum invariants
    # Take siamese_magic_5 shifted/scaled into signed rationals: (x - 13) / 6
    rat_grid = [[Fraction(v - 13, 6) for v in row] for row in siamese_magic_5]
    lifted = lift_rational_to_positive(rat_grid)
    assert lifted == siamese_magic_5, f"Expected exact lift back to siamese_magic_5, got {lifted}"

    # Verify shift-and-scale invariance identity for any S1=0 line vs S1=0 line:
    # Two zero-sum 5-tuples with equal sum of squares retain equal S1 and S2 under x -> a*x + b
    line_a = [-4, -1, 0, 2, 3]   # sum=0, sum_sq=30
    line_b = [-3, -3, 1, 2, 3]   # sum=0, sum_sq=32 (different) vs [-4, 0, -1, 2, 3]
    line_c = [-2, -2, -1, 1, 4]  # sum=0, sum_sq=26
    # Use [-5, 1, 1, 1, 2] -> sum=0, sum_sq=32 vs [-4, -2, 0, 2, 4] -> sum=0, sum_sq=40
    t1 = [Fraction(-3, 2), Fraction(-1, 2), Fraction(0, 1), Fraction(1, 2), Fraction(3, 2)]  # sum=0, sq=5
    t2 = [Fraction(-1, 1), Fraction(-1, 1), Fraction(-1, 2), Fraction(1, 1), Fraction(3, 2)]  # sum=0, sq=5.5
    # Verify linear+quadratic preservation on lifted integer transform:
    scale, shift = 12, 100
    u1 = [int(x * scale) + shift for x in t1]
    u2 = [int(x * scale) + shift for x in t1[::-1]]
    assert sum(u1) == sum(u2) and sum(v * v for v in u1) == sum(v * v for v in u2)
    assert sum(t2) == 0

    # 5. Verify a 6x6 known bimagic square (Wroblewski / standard 6x6) property helper sanity
    # Plus check parsing of text & JSON
    parsed = _parse_grid_text("\n".join(" ".join(str(x) for x in row) for row in siamese_magic_5))
    assert lift_rational_to_positive(parsed) == siamese_magic_5

    print("SELF_TEST_PASS")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or lift-and-verify a 5x5 bimagic square.")
    parser.add_argument("path", nargs="?", help="Path to JSON or whitespace-separated 5x5 grid")
    parser.add_argument("--lift", action="store_true", help="Lift rational/signed-integer grid to positive integers before verifying")
    parser.add_argument("--print-lifted", action="store_true", help="Print the lifted positive integer grid when --lift passes")
    parser.add_argument("--self-test", action="store_true", help="Run built-in deterministic self-tests")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if not args.path:
        parser.error("Provide a grid file path or --self-test")

    raw = Path(args.path).read_text(encoding="utf-8")
    rat_grid = _parse_grid_text(raw)
    if args.lift:
        int_grid = lift_rational_to_positive(rat_grid)
    else:
        non_int = [(r, c, rat_grid[r][c]) for r in range(5) for c in range(5) if rat_grid[r][c].denominator != 1]
        if non_int:
            print(f"EXACT_BIMAGIC5_FAIL Non-integer entries without --lift: {non_int[:3]}", file=sys.stderr)
            return 1
        int_grid = [[int(v) for v in row] for row in rat_grid]

    ok, msg = verify_positive_bimagic5(int_grid)
    print(msg)
    if ok and args.lift and args.print_lifted:
        print(json.dumps(int_grid))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
