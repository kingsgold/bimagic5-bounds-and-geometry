# Certified Lower Bounds, 5-Adic Obstructions, and Algebraic/Real Geometry of 5x5 Bimagic Squares

**Author:** Zining Li (Independent Researcher)
**Repository:** `kingsgold/bimagic5-bounds-and-geometry`
**Release:** `v1.0.0` (45 manifest-verified source, script, and certificate files; 46 files total including `release_manifest_v1.0.0.json`)

## Open Problem Status

Across 13 computational and algebraic rounds (`r01` through `r13`), we found zero 25-distinct `5x5` bimagic squares (`24/24`) and zero 25-distinct `23/24` squares. Global existence versus impossibility remains open. This release publishes certified exhaustive lower bounds, finite-field algebraic decompositions, deterministic 5-adic local closure certificates, real-geometry witnesses, and reproducible verification code.

This package contains **0 `.lean` files**. Every bound and geometric statement relies on exact Python standard-library scripts, C++20 exhaustive search sources (`g++` with AVX2/BMI2 on `x86_64`), finite-field Groebner and Hilbert certificates over `F_1000003` and `F_1000033`, deterministic `Z/5^k Z` Smith normal form Hensel stratification, and 160-digit `Decimal` witness checks.

## Certified v1.0.0 Summary

| Domain | Certified Result | Primary Evidence |
| --- | --- | --- |
| Positive-integer `24/24` (all `S1 mod 5`) | `[1, 560]` impossible; `S2(A_centered) >= 375,000.8`, `max(A) >= 561` | `r13/track_b/unified_r13.json` |
| Zero-sum `5 | S1` (`24/24`, 25 distinct) | `[-347, 347]` impossible; `S2 >= 582,302`, `max|x| >= 348` | `r13/track_d/frontier_r13.json` |
| Positive-integer `23/24` (all / `5 | S1`) | `[1, 167]` (`S2 >= 30,202`) / `[1, 235]` (`S2 >= 62,002`) impossible | `r08/track_c/hunt_23_unified.json`, `r13/track_c/hunt_23_s5_62k.json` |
| `V_0(Z)` `dist >= 16` (repeats allowed) | `S2 >= 245,002` (0 hits outside `Latin_8 U Union U_pi`) | `r13/track_c/climb_v9_summary.json` |
| High-`S2` viable `A4`-richest `[16M, 32M]` | 0 hits across Top-10 targets (`5,809,051,894` skeletons) | `r13/track_c/top10_16M_32M.json` |
| Best 25-distinct near-miss (`22/24`) | `0.626%` rel. diag. gap (`S1=0`, `S2=115,420`, lifted `[1, 439]`) | `r05/track_c/best_22_m5551_6000.json` |
| `G_32` involution splits (all 5 classes) | `0 / 40,899` rational points outside `Latin_8 U Union U_pi` | `r07..r10/track_a/*.json` |
| 5-adic closure `S2 == {10, 15} (mod 25)` | 0 unclosed nonsingular orbits; 0 unclosed outside `Latin_8 U U_44 U U_75` | `r10/track_a/p5_mod25_complete_proof.json` |
| Normal locus & `W_80(R)` / `W_80(Q_p)` | `N_5` deg `180`, `W_80` deg `56`, smooth `C_56` (`g=61`), `p <= 29` and `R` non-empty (3 witnesses `<= 2e-139`) | `r10..r13/track_a/*.json` |
| Rank-3 surface `V_rk3` | deg `4096 = 32 + 120 + 120 + 3824`; `p in {2,3,5,7}` non-empty; 1,089 nullvector orbits (`0` `dist=25`) | `r11/track_a/rank3_audit.json`, `r13/track_a/rank3_nullvec_hunt.json` |

## Cleanroom Reproduction

Requirements: Python 3.10+ (standard library only) and `g++` supporting C++20 (with `-mavx2 -mbmi2` on `x86_64`).

```sh
env -i PATH="/usr/bin:/bin" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1   sh reproduce_all.sh
```

`reproduce_all.sh` invokes `verify_all.py`, which runs:
1. `verify.py --self-test` (`SELF_TEST_PASS`).
2. `tools/verify_manifest.py --verify` (`MANIFEST_VERIFY_PASS`, 45/45 SHA-256 checks) plus exact cross-checks of all headline bounds and geometry certificates.
3. Exact verification of `r05/track_c/best_22_m5551_6000.json` and 160-digit `Decimal` verification of the three `W_80(R)` witnesses in `r13/track_a/w80_real_audit.json`.
4. Temporary-directory compilation (`g++ -O2 -std=c++20`) and `--self-test` of all five flagship exhaustors (`mod5_exact_v13.cpp`, `general_s2_fast_v14.cpp`, `climb_v0_distinct_v9.cpp`, `general_s2_fast_v13_w160.cpp`, and `hunt_23_mod5_v3.cpp`), plus bounded frontier micro-replays (`1mod5 [9374870, 9374970]`, `2mod5 [9374880, 9374980]`, `5|S1 [582290, 582300]`, `dist>=16 [244996, 245000]`, and `23/24 [61996, 62000]`). All temporary binaries are deleted upon exit.
5. Six destructive negative controls (duplicate entry, non-positive entry without lift, Siamese magic square, 1-byte manifest tamper, `1e-6` `W_80(R)` witness perturbation, and invalid C++ solver modes), all of which must be rejected.

Pass `--skip-cpp` to run Python-only checks (`5/5` negative controls).

## Archive Notes

This sanitized archive retains the 39 distilled source and certificate files underlying the `v1.0.0` claims alongside 6 verification/metadata files (`LICENSE`, `CITATION.cff`, `README.md`, `reproduce_all.sh`, `verify_all.py`, `tools/verify_manifest.py`) and the re-signed relative-path `release_manifest_v1.0.0.json`. Eight copied files had only the original local checkout root prefix stripped with zero mathematical changes. Full multi-round raw search logs are omitted from this compact source archive.
