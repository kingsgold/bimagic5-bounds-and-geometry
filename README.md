# Certified Lower Bounds, $p$-Adic Obstructions, and Algebraic/Real Geometry of $5\times 5$ Bimagic Squares

**Author:** Zining Li (`kingsgold`, Independent Researcher)  
**Repository:** <https://github.com/kingsgold/bimagic5-bounds-and-geometry>  
**Release:** `v1.0.0` (`13/13` audited rounds `r01`–`r13`, `819` manifest-verified source, script, and certificate files)

> **Honest Open Status Statement:**  
> Across `13` audited computational and algebraic rounds (`r01`–`r13`), **no 25-distinct $5\times 5$ bimagic square (`24/24`)** and **no 25-distinct `23/24` square** was found, and **global existence vs. impossibility remains open**. All claims in this release concern **certified exhaustive lower bounds**, **algebraic, $p$-adic, and real-geometric structure** of the bimagic variety $\mathcal{V}_5 \subset \mathbb{P}^{13}$, and **verified near-miss witnesses**.

---

## Certified `v1.0.0` Frontier Summary

| Domain / Theorem | Certified Bound or Result (`v1.0.0`) | Source / Audit |
|---|---|---|
| **Positive-integer $5\times 5$ bimagic (`24/24`, all $S_1 \bmod 5$)** | **$S_2(A_{\text{centered}}) \ge 375{,}000.8$**; **`[1, 560]` impossible** ($\max(A) \ge 561$) | `r13/track_b/unified_r13.json`, `r13/lead_audit/audit_r13.json` |
| **Zero-sum $5 \mid S_1$ (`24/24`, `25` distinct)** | **$S_2 \ge 582{,}302$**; **`[-347, 347]` impossible** ($\max\lvert x\rvert \ge 348$) | `r13/track_d/frontier_r13.json`, `r13/lead_audit/audit_r13.json` |
| **Positive-integer `23/24` (all $S_1 \bmod 5$ / $5 \mid S_1$)** | Unified **`[1, 167]` impossible** ($S_2(A_{\text{centered}}) \ge 30{,}202$); $5 \mid S_1$: **`[1, 235]` impossible** ($S_2 \ge 62{,}002$) | `r08/track_c/hunt_23_unified.json`, `r13/track_c/hunt_23_s5_62k.json` |
| **$V_0(\mathbb{Z})$ `dist >= 16` (repeats allowed)** | **$S_2 \ge 245{,}002$** (`0` hits outside $\text{Latin}_8 \cup \bigcup_\pi U_\pi$) | `r13/track_c/climb_v9_summary.json` |
| **High-$S_2$ viable $A_4$-richest probes** | `0` hits across Top-200 `[250k,500k]`, Top-100 `[500k,1M]`/`[1M,2M]`, Top-50 `[2M,4M]`, Top-30 `[4M,8M]`, Top-20 `[8M,16M]`, Top-10 `[16M,32M]` (`5.809B` skeletons) | `r07`–`r13/track_c` |
| **Best 25-distinct near-miss** | **`22/24`**, **`0.626%`** relative diagonal gap ($m=5771, S_2=115{,}420$, lifted `S1=1080`, `S2=348,700`, `min=1, max=439`) | `r05/track_c/best_22_m5551_6000.json` |
| **Global $G_{32}$ splits (all 5 involution classes)** | **`0 / 40,899`** $\mathbb{Q}$-points strictly outside $\text{Latin}_8 \cup \bigcup_\pi U_\pi$ (`9+5`, `6+8`, `8+6`, `inv_4`, `inv_5`) | `r05`–`r10/track_a` |
| **Algebraic & local structure** | $\deg(\mathcal{V}_{\text{nondeg}})=956$ ($1024 = 8\cdot 1 + 2\cdot 30 + 956$); $S_2 \equiv \{10,15\}\pmod{25}$ **100% closed over $\mathbb{Q}_5$**; $\mathcal{W}_{80} \subset O^-(\mathbf{1}_5^\perp)$ has smooth $C_{56}$ ($g=61$), is soluble over $\mathbb{Q}_p$ ($p \le 29$) and **$\mathcal{W}_{80}(\mathbb{R})$ is non-empty** (`3` 139-digit witnesses, `max_F11_residual <= 2e-139`); $\mathcal{V}_{\text{rk3}}$ has $\deg 4096$ | `r05`–`r13/track_a` |

---

## Cold Verification

```bash
OMP_NUM_THREADS=1 python3 -B verify_all.py
```

`verify_all.py` requires only Python 3.10+ and `g++` (C++20 with AVX2/BMI2 on x86_64) and performs:
1. `verify.py --self-test` (`SELF_TEST_PASS`)
2. `tools/build_release_manifest.py --verify` (`MANIFEST_VERIFY_PASS`, `13/13` audits `all_passed=true`, `819/819` SHA-256 files) and cross-checks of headline bounds against source JSON certificates
3. Exact verification of `r05/track_c/best_22_m5551_6000.json` (`22/24`, `25` distinct, `0.626%` relative diagonal gap) and 160-digit `Decimal` verification of the three $\mathcal{W}_{80}(\mathbb{R})$ witnesses in `r13/track_a/w80_real_audit.json`
4. Single-core compilation (`g++ -O2 -std=c++20`) and `--self-test` of the flagship `r13` C++20 exact exhaustors (`r13/track_b/mod5_exact_v13.cpp`, `r13/track_d/general_s2_fast_v14.cpp`, `r13/track_c/climb_v0_distinct_v9.cpp`), cleaning all temporary binaries afterward.
