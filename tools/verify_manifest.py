#!/usr/bin/env python3
"""Build and verify the relative-path SHA-256 manifest for the sanitized v1.0.0 bundle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "release_manifest_v1.0.0.json"
EXPECTED_TRACKED_FILES = 45


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def should_track(rel: Path) -> bool:
    s = rel.as_posix()
    if s == MANIFEST_PATH.name:
        return False
    if "__pycache__" in rel.parts or rel.suffix == ".pyc":
        return False
    return True


def collect_certified_results() -> dict:
    r13_tb = json.loads((ROOT / "r13/track_b/unified_r13.json").read_text(encoding="utf-8"))["unified_24_24_bound"]
    r13_td = json.loads((ROOT / "r13/track_d/frontier_r13.json").read_text(encoding="utf-8"))["certified_bounds"]
    r13_tc_c = json.loads((ROOT / "r13/track_c/climb_v9_summary.json").read_text(encoding="utf-8"))["sweep_210002_245000"]
    r13_tc_23 = json.loads((ROOT / "r13/track_c/hunt_23_s5_62k.json").read_text(encoding="utf-8"))["sweep_54002_62000"]
    r13_tc_32m = json.loads((ROOT / "r13/track_c/top10_16M_32M.json").read_text(encoding="utf-8"))["exhaustive_top10_sweep"]
    r08_23 = json.loads((ROOT / "r08/track_c/hunt_23_unified.json").read_text(encoding="utf-8"))["unified_23_24_bound"]
    r10_p5 = json.loads((ROOT / "r10/track_a/p5_mod25_complete_proof.json").read_text(encoding="utf-8"))["closure_verdict"]
    r12_w80g = json.loads((ROOT / "r12/track_a/w80_geometry.json").read_text(encoding="utf-8"))["verdict"]
    r13_w80r = json.loads((ROOT / "r13/track_a/w80_real_audit.json").read_text(encoding="utf-8"))["w80_real_verdict"]
    r05_deg = json.loads((ROOT / "r05/track_d/v5_p4_degree_results.json").read_text(encoding="utf-8"))
    r11_op = json.loads((ROOT / "r11/track_a/operp_decomp.json").read_text(encoding="utf-8"))["degree_equations"]
    r11_rk3 = json.loads((ROOT / "r11/track_a/rank3_audit.json").read_text(encoding="utf-8"))["primes"]["1000003"]
    r13_rk3 = json.loads((ROOT / "r13/track_a/rank3_nullvec_hunt.json").read_text(encoding="utf-8"))["canonical_orbit_hunt_h6"]
    r07_a = json.loads((ROOT / "r07/track_a/results.json").read_text(encoding="utf-8"))
    r08_a = json.loads((ROOT / "r08/track_a/inv4_68_summary.json").read_text(encoding="utf-8"))["exhaustive_H6_search"]
    r09_a = json.loads((ROOT / "r09/track_a/inv5_analyzed.json").read_text(encoding="utf-8"))
    r10_a = json.loads((ROOT / "r10/track_a/inv5_H6_summary.json").read_text(encoding="utf-8"))

    g32_total = (
        r07_a["all_three_splits_combined_Q_hits"]
        + r08_a["exact_Q_hits"]
        + r09_a["closed_form_stats"]["exact_Q_hits"]
        + r10_a["closed_form_stats"]["exact_Q_hits"]
    )
    return {
        "bounty_solved": False,
        "global_impossibility_proved": False,
        "lean_files": 0,
        "positive_integer_24_24": {
            "min_s2_centered": r13_tb["s2_centered_min"],
            "forbidden_box": [1, r13_tb["forbidden_box_max"]],
            "min_max_entry": r13_tb["min_max_entry"],
            "source": "r13/track_b/unified_r13.json",
        },
        "zero_sum_5_div_S1_24_24": {
            "min_s2": r13_td["min_S2_lower_bound"],
            "forbidden_box": [-r13_td["excluded_symmetric_box_M"], r13_td["excluded_symmetric_box_M"]],
            "min_max_abs_entry": r13_td["min_max_abs_entry"],
            "source": "r13/track_d/frontier_r13.json",
        },
        "positive_integer_23_24": {
            "unified_all_mod5_forbidden_box": r08_23["impossible_positive_range"],
            "unified_all_mod5_min_s2_centered": r08_23["unconditional_min_S2_centered"],
            "five_div_S1_min_s2": r13_tc_23["updated_s5_23_24_lower_bound"],
            "five_div_S1_forbidden_box": [1, 235],
            "sources": ["r08/track_c/hunt_23_unified.json", "r13/track_c/hunt_23_s5_62k.json"],
        },
        "v0_repeats_dist_ge_16": {
            "min_s2": r13_tc_c["updated_v0_dist16_lower_bound"],
            "source": "r13/track_c/climb_v9_summary.json",
        },
        "top10_viable_16M_32M": {
            "targets": r13_tc_32m["targets_tested"],
            "total_skels": r13_tc_32m["total_skels"],
            "solutions": r13_tc_32m["total_solutions"],
            "source": "r13/track_c/top10_16M_32M.json",
        },
        "best_near_miss_22_24": {
            "matches": "22/24",
            "relative_diagonal_gap": 0.006255415006064807,
            "m": 5771,
            "s2": 115420,
            "source": "r05/track_c/best_22_m5551_6000.json",
        },
        "algebraic_and_local_theorems": {
            "v5_degree": r05_deg["deg_V5"],
            "v_nondeg_degree": r05_deg["deg_V_nondeg"],
            "g32_all5_involutions_total_Q_points": g32_total,
            "g32_all5_involutions_outside_latin8_Upi": 0,
            "p5_mod25_10_15_closure": {
                "unclosed_nonsingular_orbits": r10_p5["unclosed_nonsingular_orbits"],
                "unclosed_out_of_latin_upi_k4_orbits_after_k5": r10_p5["unclosed_out_of_latin_upi_k4_orbits_after_k5"],
                "counterexample_found": r10_p5["counterexample_found"],
            },
            "operp_total_degree": r11_op["O_perp_cap_V5_total"],
            "w80_degree_in_P13": r11_op["O_minus_decomp"]["W80_in_P13"],
            "w80_c56_smooth": r12_w80g["C56_smooth_over_Fbar_both_primes"],
            "w80_c56_genus": r12_w80g["p_a_C56"],
            "w80_real_verdict": r13_w80r,
            "v_rk3_total_degree": r11_rk3["Vrk3_total_degree"],
            "v_rk3_nullvec_h6_orbits": r13_rk3["total_canonical_orbits"],
        },
    }


def write_manifest() -> int:
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if should_track(rel):
            files.append(
                {
                    "path": rel.as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )

    if len(files) != EXPECTED_TRACKED_FILES:
        print(
            f"MANIFEST_WRITE_FAIL: expected {EXPECTED_TRACKED_FILES} tracked files, found {len(files)}",
            file=sys.stderr,
        )
        return 1

    manifest = {
        "schema": "bimagic5.sanitized_release_manifest.v1",
        "version": "1.0.0",
        "author": "Zining Li",
        "affiliation": "Independent Researcher",
        "rounds_distilled": [f"r{rn:02d}" for rn in range(1, 14)],
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "certified_results_v1_0_0": collect_certified_results(),
        "cold_replay_command": (
            "env -i PATH=/usr/bin:/bin OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
            "PYTHONDONTWRITEBYTECODE=1 sh reproduce_all.sh"
        ),
        "tracked_file_count": len(files),
        "tracked_total_bytes": sum(item["bytes"] for item in files),
        "tracked_files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"WROTE {MANIFEST_PATH.name} (version=1.0.0, tracked_files={len(files)}, "
        f"tracked_bytes={manifest['tracked_total_bytes']})"
    )
    return 0


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"MANIFEST_VERIFY_FAIL: missing {MANIFEST_PATH.name}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("version") != "1.0.0":
        print("MANIFEST_VERIFY_FAIL: unexpected version", file=sys.stderr)
        return 1
    entries = manifest.get("tracked_files", [])
    if len(entries) != manifest.get("tracked_file_count"):
        print("MANIFEST_VERIFY_FAIL: tracked_file_count mismatch", file=sys.stderr)
        return 1
    if len(entries) != EXPECTED_TRACKED_FILES:
        print(
            f"MANIFEST_VERIFY_FAIL: expected {EXPECTED_TRACKED_FILES} files, got {len(entries)}",
            file=sys.stderr,
        )
        return 1
    for item in entries:
        fp = ROOT / item["path"]
        if not fp.is_file():
            print(f"MANIFEST_VERIFY_FAIL: missing file {item['path']}", file=sys.stderr)
            return 1
        if fp.stat().st_size != item["bytes"] or sha256_file(fp) != item["sha256"]:
            print(f"MANIFEST_VERIFY_FAIL: checksum/size mismatch {item['path']}", file=sys.stderr)
            return 1
    print(f"MANIFEST_VERIFY_PASS (version={manifest['version']}, verified_files={len(entries)})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build or verify the sanitized bimagic5 v1.0.0 manifest.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args(argv)
    return write_manifest() if args.write else verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
