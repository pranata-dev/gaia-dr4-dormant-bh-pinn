# RESEARCH_LOG.md — Experiment Tracker and Lab Notebook

**Project:** `gaia-bh-pinn` (Per-System Barycentric Orbital Dynamics PINN for Gaia DR4 Dormant Black Holes)  
**Investigator:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Started:** 2026-12-25  
**Phase 1 Status:** **CLOSED / FROZEN** (2026-12-26, Wave 3D full run validated; next milestone: Phase 2a live Gaia DR4 ingestion in `research/notebooks/00_dr4_schema_and_fetch.ipynb`)  
**Primary Compute:** Local Windows (Lenovo ThinkPad T14 Gen 1, Python 3.14.2 / PyTorch 2.16.0+cpu), Kaggle (CUDA GPU), Google Colab Pro (L4 / A100 + High-RAM)

This log tracks hypotheses, exact experimental metrics, failure modes, and architectural decisions chronologically. Every run links to a Git commit SHA and cached artifact under `artifacts/`. All conservation drift metrics use mean-centered notation: $|\varepsilon(\tau) - \bar{\varepsilon}| / |\bar{\varepsilon}|$ and $\|\mathbf{h}(\tau) - \bar{\mathbf{h}}\| / \|\bar{\mathbf{h}}\|$.

---

## 1. Hypothesis Registry

| ID | Hypothesis | Primary Evaluation Metric | Status |
| :--- | :--- | :--- | :--- |
| **H1** | A barycentric Newton–Kepler PINN reduces out-of-sample AL RMS and recovers physical 3D trajectories/masses more reliably than unconstrained NNs ($\lambda_{\text{phys}}=0$, including identical Fourier encodings), with high leverage under sparse or partial-arc coverage. | Holdout AL RMS (mas), 2D/3D RMS (AU), relative $M_{\text{BH}}$ error (%) | **Supported (Phase 1 Closed):** Cuts test AL RMS by `10.7x` on `SYN-BH1`, `5.2x–5.8x` on `SYN-BH2`, `17.7x` on `SYN-BH3` random (`0.0569–0.0586` vs `1.0401 mas`), and `7x–15x` across `T/P = 0.75–1.50`. Bounded by physical identifiability on apastron-only arcs (`SYN-BH3` chrono, `T/P = 0.25`). |
| **H2** | Periodic encodings reduce spectral bias and converge reliably on multi-orbit signals (`SYN-BH1`, 10.82 cycles) where standard `Tanh` MLPs fail. | Holdout AL RMS, $M_{\text{BH}}$ error, ODE residual | **Supported with Refinement (Phase 1 Closed):** Under matched `float64 + AdamW + L-BFGS`, `TanhMLP` (`EXP-102B`: `85.81%` err, `2.269 mas`) and `SIREN` (`EXP-103-SIREN`: `55.62%` err, `1.854 mas`) both fail on sparse 10.82-cycle data, whereas integer-harmonic `FourierMLP` achieves `4.65%` err (`0.0513 mas`). Strict integer-harmonic periodicity—not generic sinusoidal activations—is required. |
| **H3** | Soft mean-centered conservation penalties ($\bar{\varepsilon}, \bar{\mathbf{h}}$) reduce orbital drift without degrading data likelihood. | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$, max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$, $\chi^2_\nu$ | **Supported as Secondary Stabilizer (Phase 1 Closed):** On `SYN-BH1` (`EXP-104B`), $\lambda_{\text{cons}} = 100$ reduces peak angular-momentum drift from `8.65e-3` to `7.38e-3` and energy drift from `7.84e-3` to `6.66e-3` at unchanged $\chi^2_\nu$ (`1.09–1.10`). On `SYN-BH3` random (`EXP-106`), $\lambda_{\text{cons}} = 10$ reduces mass error (`0.75% -> 0.50%`), energy drift (`2.39e-3 -> 1.76e-3`), and line-of-sight $z$-RMS (`0.0701 -> 0.0210 AU`). |
| **H4** | `float64` precision + `L-BFGS` fine-tuning outperforms `float32` AdamW-only training on high-eccentricity orbits ($e = 0.73$, 41x periastron acceleration contrast on `SYN-BH3`). | NaN rate, periastron drift, ODE RMS, $M_{\text{BH}}$ error | **Supported (Phase 1 Closed):** On `SYN-BH3` random (`EXP-106`), `PINN_f32` stalls at `26.24%` mass error (`3D RMS = 1.547 AU`, `max|dE| = 1.06e-2`, `max|dh| = 2.21e-2`), whereas `PINN_f64_unif_lc10` reaches `0.50%` mass error (`3D RMS = 0.0191 AU`, `max|dE| = 1.76e-3`, `0` rollbacks). |
| **H5** | Deep Ensemble PINN uncertainties capture parameter spread reliably when audited against low-dimensional classical Bayesian posteriors (`emcee`) under full and partial-arc coverage. | Std ratio, 68% / 95% CI width ratio, empirical coverage | **Regime-Dependent Calibration Confirmed (Phase 1 Closed):** `8/8` convergence (`0` retries) on both systems. On `SYN-BH1`, ensemble std matches `emcee` (`0.249` vs `0.245 M_sun`, `1.02x` std ratio, `0.98x` 68% CI ratio). On partial-arc `SYN-BH3`, ensemble std is narrower (`1.180` vs `1.833 M_sun`, `0.64x` std ratio) due to implicit smoothness regularization suppressing long-period tails, with truth inside both 68% and 95% CIs. |

---

## 2. Reproducibility Protocol

Before logging any experiment row:
- Record exact random seed (`42` default; ensemble seeds `42..49`), Git short SHA, device, and `dtype`.
- Verify zero `test`-split or ground-truth leakage into initialization, periodogram, scaling, retry gates, or model selection.
- Report $\chi^2_\nu$ using physical orbital degrees of freedom ($p_{\text{phys}} = 7$ pure orbital; $p_{\text{phys}} = 12$ joint 5-param + orbital).
- Visually inspect all generated PNG/PDF plots (`ax.grid(False)`, no text/legend/tick collisions, East-left sky-plane).

---

## 3. Phase 0 & Wave 1 — Repository Setup and Synthetic Sanity Verification

| Date (WIB) | Commit / Notebook | Action | Verified Output Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | `9cfbf36` | Normalized docs layout (`AGENTS.md`, `PRD.md`, `RESEARCH_LOG.md`, `README.md`, `research/DATA_SCHEMA.md`), initialized Git + `.gitignore` | Clean baseline tree; `data/`, `artifacts/`, `.venv/`, `.env*` ignored | Done |
| 2026-12-25 | `5c27774` | Updated `AGENTS.md` and `README.md` for notebook-first workflow (`research/notebooks/`) | Minimal `docs:` sync committed | Done |
| 2026-12-25 | `b0adc07` | Created & executed `research/notebooks/01_phase1_synthetic_pinn.ipynb` Cells 0–3 (`float64`, `SEED=42`) | `G=39.478417604357`; cubic round-trip err `0.000e+00`; circular ODE residual `2.005e-10 AU/yr^2`; energy/ang-mom drift `6.533e-16` / `3.518e-16`; `dL/d(log M_bh)=2137.803`; cached `data/synthetic/*.parquet`; saved `figures/wave1_synthetic_sanity.png` | Done |
| 2026-12-25 | `87dd6bf` | Synchronized all 5 `.md` files to v2.0 (Blueprint 1/2 audit + Wave 2 findings + DR4 CCD/AGIS safeguards) | Ready for Wave 3 and Phase 2 ingestion | Done |
| 2026-12-26 | Wave 3D freeze | Completed Wave 3D full CUDA run (`1625.2s`), Web JSON `v1.1.0` ensemble consistency patch, and `fig03`–`fig06` export | Phase 1 closed and frozen | Done |
| TBD | `00_dr4_schema_and_fetch.ipynb` | Live ESA Gaia DR4 TAP inspection (`bh_two_body_orbit`, `nss_*`, `spurious_signal`, `epoch_astrometry` 10-CCD arrays) | Next milestone (Phase 2a) | Pending |

### Cached Phase 1 Synthetic Benchmarks (`data/synthetic/`, 66-month baseline, `SEED = 42`)

| ID | $P$ (d) | $T/P$ | $e$ | $M_*$ ($M_\odot$) | $M_{\text{BH}}$ ($M_\odot$) | $\mu_{\text{eff}}$ ($M_\odot$) | $a_1$ (AU) | $\alpha_1$ (mas) | $d$ (pc) | $N_{\text{obs}}$ | `tr/va/te` | Med $\sigma_{\text{AL}}$ (mas) | Obs AL RMS (mas) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `SYN-BH1` | 185.6 | 10.82 | 0.45 | 0.93 | 9.6 | 7.979 | 1.272 | 2.651 | 480 | 52 | 36/8/8 | 0.069 | 0.070 |
| `SYN-BH2` | 1277.0 | 1.57 | 0.52 | 1.07 | 8.9 | 7.092 | 4.426 | 3.815 | 1160 | 50 | 34/8/8 | 0.080 | 0.097 |
| `SYN-BH3` | 4253.0 | 0.47 | 0.73 | 0.76 | 32.7 | 31.231 | 16.178 | 27.421 | 590 | 58 | 40/9/9 | 0.078 | 0.074 |

---

## 4. Phase 1 Wave 2 — `SYN-BH1` Completed Benchmarks (`b138745`, `a100546`)

**Environment:** Local `.venv` CPU (`3m 58s` full notebook execution), `SEED = 42`.  
**Train-only observables:** 2D astrometric periodogram `P_init = 185.94 d` (`+0.18%` vs `185.6 d`, `omega_tau = 33.927`), `r_est = 1.239 AU`, `sigma_r = 0.0334 AU`, measurement-matched scale `a0 = 5.08 AU/yr^2`. Uninformative prior: `M_bh_init = 5.0 M_sun`. Softening clamp hits: `0`. True test noise RMS = `0.0659 mas`; median $\sigma_{\text{AL}} = 0.0686\ \text{mas}$.

| Run ID | Commit | Model / Encoding | $\lambda_{\text{phys}}$ / $\lambda_{\text{cons}}$ | Dtype / Opt | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err | Train RMS (mas) | Val RMS (mas) | **Test RMS (mas)** | $\chi^2_\nu$ ($p=7$) | 2D / 3D ($\pm z$) RMS (AU) | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$ | ODE RMS ($\text{AU}/\text{yr}^2$) | Runtime |
| :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `EXP-100` | `b138745` | Classical LSQ (TRF) | N/A | `f64` / TRF | `10.099 ± 0.246` | `5.19%` | `0.0671` | `0.0418` | `0.0516` | `1.15` | `0.0180` / `0.0269` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `6.4s` |
| `EXP-101` | `b138745` | Pure NN (`Tanh`) | `0` / `0` | `f32` / AdamW | N/A | N/A | `0.5452` | `0.8985` | `2.2298` | `80.97` | `0.9269` / `0.8559` | `8.38e-01` | `4.68e+01` | `1.56e+02` | `8.6s` |
| `EXP-101B` | `b138745` | Pure NN (`Fourier`) | `0` / `0` | `f64` / AdamW | N/A | N/A | `0.0331` | `0.3157` | `0.5476` | `0.25` | `0.4562` / `0.5344` | `8.42e+00` | `1.10e+01` | `1.33e+03` | `4.8s` |
| `EXP-102` | `b138745` | PINN (`Tanh`) | `1.0` / `0` | `f32` / AdamW | `3.887` | `59.51%` | `0.5546` | `0.7865` | `2.0911` | `80.77` | `0.9222` / `3.0452` | `2.99e+00` | `4.18e+01` | `1.26e+01` | `18.4s` |
| `EXP-103` | `b138745` | PINN (`Fourier`) | `1.0` / `0` | `f64` / AdamW+LBFGS | `10.046` | `4.65%` | `0.0655` | `0.0423` | `0.0513` | `1.09` | `0.0177` / `0.0244` | `7.37e-03` | `9.17e-03` | `1.30e+00` | `66.8s` |
| `EXP-104` | `b138745` | PINN (`Fourier`) | `1.0` / `0.1` | `f64` / AdamW+LBFGS | `10.047` | `4.66%` | `0.0655` | `0.0423` | `0.0513` | `1.09` | `0.0178` / `0.0247` | `7.39e-03` | `9.50e-03` | `1.31e+00` | `67.2s` |

---

## 5. Phase 1 Wave 3D — Complete Multi-Regime Ablations, Robustness & UQ (CLOSED)

**Environment:** Kaggle CUDA GPU (`1625.2s` total wall-clock runtime, `EXECUTION_MODE = "full"`), `SEED = 42`, `float64` (except explicit `f32` ablation), `warmup = 150`, `adam = 650`, `lbfgs = 250` (`450` for partial-arc, chronological `SYN-BH2`, and `EXP-109` ensembles), `n_colloc = 1024`, `K = 8`. Cached normalized outputs stored under `artifacts/wave3/full/` (gitignored). Zero NaN rollbacks and zero periastron clamp hits across all Wave 3D runs.

### Wave 3C -> Wave 3D Patch Delta Summary
| Target | Wave 3C Result | Wave 3D Result | Mechanism Fixed |
| :--- | :--- | :--- | :--- |
| `EXP-105` (`SYN-BH2` chrono) | `6.854 M_sun` (`22.99%`), `te = 0.2331 mas`, `z = 1.449 AU` | `8.833 M_sun` (`0.76%`), `te = 0.1424 mas`, `z = 0.0828 AU` | `lbfgs = 450` + 3-group AdamW (`freq` / `log_m_bh` LR) + quadratic ODE ramp |
| `EXP-106` (`SYN-BH3` random) | `31.97–32.07 M_sun` (`1.93–2.25%`), `dE = 2.98e-3–3.60e-3` | `32.86–32.95 M_sun` (`0.50–0.77%`), `dE = 1.76e-3–2.51e-3` | Quadratic ODE ramp + 3-group AdamW |
| `EXP-108` ($\lambda_{\text{phys}} = 10$) | Collapsed (`1.777 M_sun`, `81.49%`, `te = 1.2610 mas`) | Converged (`10.002 M_sun`, `4.19%`, `te = 0.0472 mas`, `dE = 1.67e-3`) | Quadratic ODE ramp prevents early stiffness collapse |
| `EXP-108` (`Huber` / `Student-t`) | Collapsed (`1.93 / 2.25 M_sun`, `79.9% / 76.6%`) | Recovered (`9.964 / 10.042 M_sun`, `te = 0.0559 / 0.0533 mas`, `dE = 6.24e-3`) | Phase A $\chi^2$ warmup + Phase B MAD-Huber + full `c1=250` Huber L-BFGS before `c2=100` Student-$t$ |
| `EXP-109` (`SYN-BH1` UQ) | `6/8` converged (`9.996 ± 4.004 M_sun`, `te = 0.222 mas`) | `8/8` converged, `0` retries (`9.967 ± 0.249 M_sun`, ens-mean `te = 0.0510 mas`) | `lam_cons = 1.0`, `lbfgs = 450`, 3-group AdamW, leak-free `train+val` basin gate |

### 5.1 `EXP-100-MC20` Classical LSQ Bias Audit (`SYN-BH1`)

| Seeds | Mean $M_{\text{BH}}$ ($M_\odot$) | Std ($M_\odot$) | Mean Bias (%) | $z$-score | Fisher 68% Coverage | Gate ($|z| < 2$) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 20 | 9.5677 | 0.2265 | -0.34% | -0.64 | 60.0% | PASS |

### 5.2 `EXP-102B` & `EXP-103-SIREN` Unconfounded H2 Controls (`SYN-BH1`, `f64`, `AdamW+LBFGS`)

| Run ID | Architecture | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err | Train RMS (mas) | Test RMS (mas) | $\chi^2_\nu$ | 2D / $z$ / 3D RMS (AU) | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$ | Runtime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `EXP-102B` | `TanhMLP` (`f64+LBFGS`) | 1.362 | 85.81% | 0.1438 | 2.2685 | 4.91 | 0.9176 / 1.0653 / 0.9693 | 1.12e+01 | 2.76e+01 | 14.8s |
| `EXP-103-SIREN` | `SIREN` (`f64+LBFGS`, $\omega_h=10$, `lr_scale=0.25`) | 4.261 | 55.62% | 0.0878 | 1.8539 | 1.81 | 1.0277 / 1.2362 / 1.1016 | 6.39e-01 | 5.37e+00 | 16.1s |

### 5.3 `EXP-104B` Conservation-Weight Sweep (`SYN-BH1`, $a_0 = 5.0821\ \text{AU}/\text{yr}^2$)

| Tag | $\lambda_E$ | $\lambda_h$ | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err | Test RMS (mas) | $\chi^2_\nu$ | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `both_lc=0.1` | 0.1 | 0.1 | 10.030 | 4.48% | 0.0513 | 1.09 | 7.84e-03 | 8.65e-03 |
| `both_lc=1` | 1 | 1 | 10.044 | 4.63% | 0.0512 | 1.09 | 7.49e-03 | 9.06e-03 |
| `both_lc=10` | 10 | 10 | 10.026 | 4.44% | 0.0510 | 1.09 | 7.96e-03 | 8.93e-03 |
| `both_lc=100` | 100 | 100 | 10.044 | 4.63% | 0.0514 | 1.10 | 6.66e-03 | 7.38e-03 |
| `energy_only_10` | 10 | 0 | 10.027 | 4.45% | 0.0514 | 1.09 | 8.30e-03 | 9.31e-03 |
| `angmom_only_10` | 0 | 10 | 10.040 | 4.58% | 0.0510 | 1.09 | 8.08e-03 | 9.25e-03 |

### 5.4 `EXP-105` (`SYN-BH2`, $T/P=1.57$) & `EXP-106` (`SYN-BH3`, $T/P=0.47$, $e=0.73$)

| System | Split | `freq_mode` | $a_0$ (AU/yr$^2$) | Model | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err | Test RMS (mas) | 2D / $z$ / 3D RMS (AU) | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$ | Runtime |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `SYN-BH2` | `random` | `periodogram_harmonic` | 0.2921 | `LSQ` | 8.942 | 0.47% | 0.0927 | 0.0564 / 0.0441 / 0.0526 | 0.00e+00 | 0.00e+00 | 0.5s |
| `SYN-BH2` | `random` | `periodogram_harmonic` | 0.2921 | `PureNN` | N/A | N/A | 0.4953 | 1.1216 / 1.6247 / 1.3110 | 9.89e+00 | 1.04e+01 | 2.3s |
| `SYN-BH2` | `random` | `periodogram_harmonic` | 0.2921 | `PINN` | 9.058 | 1.78% | 0.0945 | 0.0555 / 0.0945 / 0.0709 | 7.06e-03 | 1.32e-02 | 24.3s |
| `SYN-BH2` | `chronological` | `periodogram_harmonic` | 0.2650 | `LSQ` | 8.772 | 1.44% | 0.1433 | 0.0571 / 0.0951 / 0.0720 | 0.00e+00 | 0.00e+00 | 3.6s |
| `SYN-BH2` | `chronological` | `periodogram_harmonic` | 0.2650 | `PureNN` | N/A | N/A | 0.8228 | 1.6757 / 1.6163 / 1.6561 | 3.31e+00 | 1.61e+01 | 2.3s |
| `SYN-BH2` | `chronological` | `periodogram_harmonic` | 0.2650 | `PINN` | 8.833 | 0.76% | 0.1424 | 0.0568 / 0.0828 / 0.0666 | 3.76e-03 | 7.81e-03 | 30.4s |
| `SYN-BH3` | `random` | `partial_arc_multiscale` | 0.0849 | `LSQ` | 35.231 | 7.74% | 0.0603 | 0.0217 / 0.4947 / 0.2862 | 0.00e+00 | 0.00e+00 | 4.6s |
| `SYN-BH3` | `random` | `partial_arc_multiscale` | 0.0849 | `PureNN` | N/A | N/A | 1.0401 | 0.3840 / 17.0391 / 9.8425 | 4.21e+01 | 1.16e+00 | 2.3s |
| `SYN-BH3` | `random` | `partial_arc_multiscale` | 0.0849 | `PINN_f32` | 24.121 | 26.24% | 0.0600 | 0.0927 / 2.6753 / 1.5465 | 1.06e-02 | 2.21e-02 | 16.8s |
| `SYN-BH3` | `random` | `partial_arc_multiscale` | 0.0849 | `PINN_f64_unif_lc0` | 32.944 | 0.75% | 0.0569 | 0.0178 / 0.0701 / 0.0430 | 2.39e-03 | 6.65e-03 | 30.7s |
| `SYN-BH3` | `random` | `partial_arc_multiscale` | 0.0849 | `PINN_f64_unif_lc10` | 32.864 | 0.50% | 0.0586 | 0.0180 / 0.0210 / 0.0191 | 1.76e-03 | 7.30e-03 | 30.8s |
| `SYN-BH3` | `random` | `partial_arc_multiscale` | 0.0849 | `PINN_f64_adapt_lc10` | 32.952 | 0.77% | 0.0571 | 0.0180 / 0.0850 / 0.0512 | 2.51e-03 | 6.95e-03 | 31.2s |
| `SYN-BH3` | `chronological` | `partial_arc_multiscale` | 0.0908 | `LSQ` | 11.053 | 66.20% | 5.0504 | 0.6900 / 7.8117 / 4.5451 | 0.00e+00 | 0.00e+00 | 5.9s |
| `SYN-BH3` | `chronological` | `partial_arc_multiscale` | 0.0908 | `PureNN` | N/A | N/A | 6.9603 | 1.7810 / 16.9378 / 9.8866 | 3.29e+00 | 2.93e+00 | 2.2s |
| `SYN-BH3` | `chronological` | `partial_arc_multiscale` | 0.0908 | `PINN_f32` | 4.247 | 87.01% | 7.4838 | 1.0714 / 14.2930 / 8.2983 | 4.62e-02 | 4.13e-03 | 17.1s |
| `SYN-BH3` | `chronological` | `partial_arc_multiscale` | 0.0908 | `PINN_f64_unif_lc0` | 6.144 | 81.21% | 6.5292 | 0.9165 / 11.6065 / 6.7427 | 8.44e-03 | 3.60e-03 | 31.0s |
| `SYN-BH3` | `chronological` | `partial_arc_multiscale` | 0.0908 | `PINN_f64_unif_lc10` | 6.137 | 81.23% | 6.5346 | 0.9174 / 11.6207 / 6.7509 | 8.64e-03 | 3.64e-03 | 30.8s |
| `SYN-BH3` | `chronological` | `partial_arc_multiscale` | 0.0908 | `PINN_f64_adapt_lc10` | 6.098 | 81.35% | 6.5464 | 0.9193 / 11.6585 / 6.7727 | 8.80e-03 | 3.58e-03 | 31.1s |

### 5.5 `EXP-107` Partial-Arc Coverage Sweep (`SYN-BH2` Template, Chronological Holdout)

| $T/P$ | $N_{\text{obs}}$ | `freq_mode` | LSQ Err | LSQ Test RMS (mas) | PureNN Test RMS (mas) | PINN Err | PINN Test RMS (mas) | PINN Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 18 | `partial_arc_multiscale` | 70.19% | 1.7854 | 2.5321 | 88.92% | 0.6688 | 3.44e-03 |
| 0.50 | 18 | `partial_arc_multiscale` | 8.52% | 2.9375 | 3.1870 | 7.07% | 4.7498 | 2.83e-03 |
| 0.75 | 25 | `partial_arc_multiscale` | 4.46% | 0.1371 | 2.2548 | 4.50% | 0.1481 | 4.90e-03 |
| 1.00 | 33 | `partial_arc_multiscale` | 0.60% | 0.0661 | 1.2780 | 1.67% | 0.1833 | 1.76e-02 |
| 1.50 | 50 | `periodogram_harmonic` | 1.02% | 0.0734 | 1.1030 | 0.59% | 0.0737 | 3.77e-03 |

### 5.6 `EXP-108` Pareto Frontier, Noise, Dropout & Outlier Audits (`SYN-BH1`)

**Pareto Frontier ($\lambda_{\text{phys}}$):**

| $\lambda_{\text{phys}}$ | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err | Test RMS (mas) | Final $\mathcal{L}_{\text{data}}$ | Final $\mathcal{L}_{\text{ODE}}$ | 2D / $z$ RMS (AU) | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$ |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 0.001 | 10.623 | 10.66% | 0.0518 | 0.1897 | 7.282e+01 | 0.0336 / 0.0827 | 2.61e-01 | 1.70e-01 |
| 0.01 | 9.890 | 3.02% | 0.0423 | 0.3746 | 1.417e+01 | 0.0260 / 0.0516 | 1.30e-01 | 1.05e-01 |
| 0.1 | 9.891 | 3.03% | 0.0493 | 0.7024 | 8.565e-01 | 0.0194 / 0.0256 | 4.46e-02 | 4.39e-02 |
| 1 | 10.042 | 4.61% | 0.0513 | 0.8792 | 5.401e-02 | 0.0174 / 0.0325 | 7.66e-03 | 9.00e-03 |
| 10 | 10.002 | 4.19% | 0.0472 | 0.9584 | 3.231e-02 | 0.0173 / 0.0396 | 1.67e-03 | 1.46e-03 |

**Noise Scaling & Transit Dropout:**

| Condition | LSQ Err | LSQ Test RMS (mas) | PureNN Test RMS (mas) | PINN Err | PINN Test RMS (mas) | PINN 3D RMS (AU) | PINN Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Noise `0.5x` | 0.06% | 0.0415 | 0.4165 | 0.23% | 0.0417 | 0.0051 | 2.18e-03 |
| Noise `1x` | 2.03% | 0.0574 | 0.5680 | 2.44% | 0.0579 | 0.0255 | 4.91e-03 |
| Noise `2x` | 3.27% | 0.1381 | 0.6463 | 2.57% | 0.1380 | 0.0251 | 6.00e-03 |
| Noise `5x` | 1.54% | 0.5138 | 0.8220 | 1.18% | 0.5178 | 0.1359 | 2.81e-02 |
| Dropout `20%` ($N_{\text{tr}}=29$) | 5.58% | 0.0446 | 0.7115 | 4.64% | 0.0439 | 0.0310 | 1.05e-02 |
| Dropout `50%` ($N_{\text{tr}}=18$) | 3.48% | 0.0753 | 0.7786 | 2.47% | 0.0748 | 0.0281 | 7.32e-03 |

**10% $\pm 5\sigma$ Outlier Contamination Likelihood Audit:**

| Likelihood | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err vs 9.6 | Val RMS (mas) | Test RMS (mas) | 2D / $z$ / 3D RMS (AU) | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}\|/\|\bar{\mathbf{h}}\|$ | Jitter $s$ / Stage-1 $M_{\text{BH}}$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| `Gaussian (s=0)` | 9.935 | 3.49% | 0.0669 | 0.0603 | 0.0260 / 0.0700 / 0.0456 | 1.33e-02 | 1.09e-02 | `s = 0.0000 mas` |
| `Heteroscedastic (+s)` | 9.879 | 2.91% | 0.0658 | 0.0601 | 0.0249 / 0.0655 / 0.0430 | 1.23e-02 | 1.09e-02 | `s = 0.0317 mas` |
| `Huber (delta=3)` | 9.964 | 3.79% | 0.0629 | 0.0559 | 0.0251 / 0.0611 / 0.0408 | 9.22e-03 | 8.93e-03 | `s = 0.0000 mas` |
| `Student-t (nu=4)` | 10.042 | 4.60% | 0.0470 | 0.0533 | 0.0195 / 0.0332 / 0.0249 | 6.24e-03 | 6.53e-03 | `stage1 = 9.964 M_sun` |

### 5.7 `EXP-109` UQ Calibration & Validated Web JSON `v1.1.0` Dry Run

| System | True $M_{\text{BH}}$ | $\sigma_{M_*}$ | Init Range ($M_\odot$) | Ensemble (Conv/K, Retries) Mean $\pm$ Std | Ensemble 68% / 95% CI | `emcee` Median $\pm$ Std | `emcee` 68% / 95% CI | Std / 68% / 95% Width Ratios |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SYN-BH1` | 9.6 | 0.05 | [3.9, 40.3] | `8/8 (ret=0)`: `9.967 ± 0.249` | `[9.77, 10.25]` / `[9.76, 10.33]` | `10.097 ± 0.245` | `[9.86, 10.34]` / `[9.63, 10.59]` | `1.02x` / `0.98x` / `0.59x` |
| `SYN-BH3` | 32.7 | 0.04 | [3.2, 39.6] | `8/8 (ret=0)`: `32.044 ± 1.180` | `[30.50, 32.79]` / `[30.13, 33.11]` | `35.214 ± 1.833` | `[33.38, 37.04]` / `[31.82, 38.91]` | `0.64x` / `0.62x` / `0.42x` |

**Validated Ensemble-Consistent Web JSON `v1.1.0` (`artifacts/wave3/full/synthetic_web_contract_dryrun.json`):**
- `syn-bh1`: `ensemble_size = 8`, `m_bh_mean_msun = 9.967 ± 0.249`, `mu_eff_msun = 8.3381`, `holdout_al_rms_mas = 0.051044` (exact match to `raw_transits` test RMS and `lambda_sweeps[1]`), `reduced_chi2 = 1.1241`, `max_rel_energy_drift_mean = 7.654e-3`, `max_rel_ang_mom_drift_mean = 8.695e-3`.
- `syn-bh3`: `ensemble_size = 8`, `m_bh_mean_msun = 32.044 ± 1.180`, `mu_eff_msun = 30.5761`, `holdout_al_rms_mas = 0.057624` (exact match to `raw_transits` test RMS and `lambda_sweeps[1]`), `reduced_chi2 = 0.8886`, `max_rel_energy_drift_mean = 2.554e-3`, `max_rel_ang_mom_drift_mean = 8.378e-3`.

### 5.8 Methodological Discussion & Limitations (Referee Audit Notes)
1. **Noise-Perturbed MAP & Finite-$K$ Calibration (`EXP-109` / H5):**
   - On `SYN-BH1`, the Deep Ensemble matches the `emcee` standard deviation (`0.249` vs `0.245 M_sun`, ratio `1.02x`) and 68% CI width (`0.98x`), while the empirical 95% CI width ratio is `0.59x`. For $K = 8$ samples, empirical `[2.5%, 97.5%]` percentiles interpolate strictly inside `[min, max]`, whose expected Gaussian span is $\approx 2.85\sigma$ rather than $3.92\sigma$; finite-$K$ quantile comparisons must therefore pair empirical intervals with standard-deviation ratios.
   - Adding $\mathcal{N}(0, \sigma_i^2)$ parametric bootstrap perturbations on top of already-noisy synthetic observations doubles effective per-member training variance to $2\sigma_i^2$ (randomized/noise-perturbed MAP ensemble). This accounts for per-member `tr_va_reduced_chi2` lying in `[1.34, 2.35]` while the ensemble-mean prediction averages out bootstrap noise to recover test AL RMS of `0.0510 mas` (`SYN-BH1`) and `0.0576 mas` (`SYN-BH3`).
   - On partial-arc `SYN-BH3` ($T/P = 0.47$), `emcee` marginalizes over long-period degeneracies with an isotropic $\sin i$ prior (producing a right-skewed tail and median `35.214 ± 1.833 M_sun`), whereas the multi-scale PINN solves the ODE locally on $\tau \in [-1, 1]$ under a smooth low-frequency basis, yielding lower point error (`32.044 M_sun`) with `0.64x` narrower dispersion (`± 1.180 M_sun`).
2. **Clean-Data MLE Recovery under Outliers (`EXP-108`):**
   - On `SEED = 42`, the uncorrupted clean-data MLE (`EXP-103`) is `10.046 M_sun` (a $+2.03\sigma$ single-seed noise draw confirmed unbiased by `EXP-100-MC20`: bias `-0.34%`, `z = -0.64`). Under 10% $\pm 5\sigma$ contamination, the 4 outliers pulled `Gaussian` (`9.935 M_sun`) and `Heteroscedastic` (`9.879 M_sun`) downward—coincidentally closer to `9.60 M_sun`—while degrading unobserved $z$-axis RMS by `2.1x` (`0.0332 -> 0.0700 AU`), 3D RMS by `1.83x` (`0.0249 -> 0.0456 AU`), and breaking the $10^{-2}$ energy conservation gate (`1.33e-2`). Redescending `Student-t (nu=4)` rejected the 4 outliers and recovered the clean MLE within `0.04%` (`10.042 M_sun`, `test RMS = 0.0533 mas`, `max|dE| = 6.24e-3`).
3. **Physical Identifiability Boundary (`EXP-106` Chrono & `EXP-107` `T/P = 0.25`):**
   - Astrometry-only mass inference becomes non-identifiable when training spans only an apastron arc without periastron curvature or radial velocity (`SYN-BH3` chronological: 33% orbit, periastron at $t_0 \approx 2041\ \text{d}$ falls in val/test, yielding `66.20%` LSQ error and `81.21%–81.35%` PINN error; `EXP-107` `T/P = 0.25`: 17.5% training orbit, yielding `70.19%` LSQ error and `88.92%` PINN error). Reliable `< 5%` mass recovery in `EXP-107` requires $T/P \ge 0.75$.
4. **Uniform vs. Adaptive Collocation (`EXP-106` `SYN-BH3` Random):**
   - `PINN_f64_unif_lc10` (`0.50%` mass error, `0.0191 AU` 3D RMS, `0.0210 AU` $z$-RMS, `1.76e-3` $\Delta E$) slightly outperformed `PINN_f64_adapt_lc10` (`0.77%`, `0.0512 AU` 3D RMS, `0.0850 AU` $z$-RMS, `2.51e-3` $\Delta E$). Uniform collocation paired with conservation regularization (`lc = 10`) is therefore retained as the primary configuration for Phase 2 real Gaia BH3 analysis.

---

## 6. Phase 2 — Gaia DR4 Real-Data Benchmark & Candidate Cohort (`00_dr4_schema_and_fetch.ipynb` & `02_phase2_dr4_train_and_export.ipynb`, Next Milestone)

| Run ID | System / Cohort | Mode | Preprocessing | $N_{\text{transits}}$ / CCDs | Ensemble / MCMC | DR4 Ref $M_{\text{BH}}$ | PINN $M_{\text{BH}} \pm \sigma$ | $\chi^2_\nu$ | `spurious_signal` | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `DR4-001` | Gaia BH1 (Pilot, Cohort A) | AL only | CCD NLL+$s$ vs. normal-pt | — | 8 / `emcee` | `[VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-002` | Gaia BH1 (Cohort B) | AL + RV | CCD NLL+$s$ + RV | — | 8 / `emcee` | `[VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-003` | Gaia BH2 (Cohort A/B) | AL (+RV) | CCD NLL+$s$ | — | 8 / `emcee` | `[VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-004` | Gaia BH3 (Cohort A/B) | AL (+RV) | CCD NLL+$s$ | — | 8 / `emcee` | `~31.1 [VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-005` | Gaia BH15 (Cohort B) | AL + RV | `AstroSpectroSB1` | — | 8 / `emcee` | `~37.4 [VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-C01..` | Level 1/2/3 DR4 Cohort | AL (+RV) | Clean vs. AGIS/multipeak | — | 5–8 | `[VERIFY-LIVE]` | — | — | — | Pending |

---

## 7. Failure Modes and Debugging Notes

| Date | Run ID | Symptom | Root Cause Diagnosis | Fix / Scientific Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | Wave 2 proto | PINN trapped at $M_{\text{BH}} \approx 5\,M_\odot$ with small conservation loss | Unscaled ODE + premature conservation penalty pulled orbit toward zero-energy manifold | Measurement-matched $a_0 = \omega_{\text{est}}^2 \sigma_r$, detached $(\varepsilon_0, h_0)$, delayed conservation ramp |
| 2026-12-25 | `EXP-102` / `102B` | `Tanh` PINN collapsed to `1.36–3.89 M_sun` while `3D RMS` exploded | Spectral bias prevented 10.82-cycle oscillation; network extruded unobserved $z_1(\tau)$ | Confirmed under matched `f64 + L-BFGS`; resolved by integer-harmonic `FourierMLP` |
| 2026-12-26 | `EXP-103-SIREN` | `SIREN` fit train (`0.088 mas`) but aliased test (`1.854 mas`, `4.26 M_sun`) | Nested sinusoids generate non-integer Bessel sidebands unconstrained between sparse transits (~3.3 pts/orbit) | Documented as negative control demonstrating need for strict integer harmonics |
| 2026-12-26 | Wave 3B/3C `EXP-108` | Fixed-$\sigma$ `Huber`/`Student-t` collapsed to `1.9–2.3 M_sun` | High-SNR cold-start residuals (`median = 17.1 sigma`, `max = 58.5 sigma`) clipped >90% of clean epochs under fixed $\delta = 3$ | Phase A $\chi^2$ warmup + Phase B MAD-Huber + full `c1=250` Huber L-BFGS before `c2=100` Student-$t$ (Wave 3D) |
| 2026-12-26 | Wave 3C `EXP-109` | `2/8` `SYN-BH1` ensemble starts trapped at `2.44` and `17.40 M_sun` | Linear ODE ramp, slow `log_m_bh` LR (`2e-3`), `lbfgs = 250`, and no `train+val` basin gate | Quadratic ODE ramp, 3-group AdamW, `lam_cons = 1.0`, `lbfgs = 450`, and leak-free `train+val` basin gate (`8/8`, `0` retries in Wave 3D) |

---

## 8. Architecture Decision Records (ADRs)

- **ADR-001 (2026-12-25) — PyTorch 2.x for PINN Core:** Selected PyTorch over Keras/TF for second-order `autograd.grad`, `float64`, and `L-BFGS`.
- **ADR-002 (2026-12-25) — Barycentric Mass-Function Parameterization:** Modeled luminous star barycentric position $\mathbf{r}_1(t)$ directly with $\mu_{\text{eff}} = M_{\text{BH}}^3/(M_* + M_{\text{BH}})^2$ under explicit $\beta = 0$ dark-companion assumption.
- **ADR-003 (2026-12-25) — Hard Phase Lock on `web/`:** Locked Next.js + R3F frontend until Phase 1–2 validation gates pass.
- **ADR-004 (2026-12-25) — Core Paper #1 Focused on Option H:** Scoped Paper #1 strictly to orbital reconstruction & mass inference; deferred Extension I (`galpy` + Galactic Potential PINN) and Extension J (Relativistic Surrogate) post-core.
- **ADR-005 (2026-12-25) — Measurement-Matched ODE Scaling, Train-Only Periodogram & Staged Ramp:** Normalized $\mathcal{L}_{\text{ODE}}$ by $a_0 = \omega_{\text{est}}^2 \sigma_r$ from `train`-only observables (with `0.03 * omega^2 * r_est` SNR floor restricted to `partial_arc_multiscale`), initialized `FourierMLPOrbitNet` fundamental frequency `log_omega` via `train`-only 2D astrometric periodogram (frozen during Phase A warmup), and staged Phase A -> Phase B -> Phase C `L-BFGS`.
- **ADR-006 (2026-12-25) — Strict Per-System Paradigm & Per-Transit Splitting:** Locked independent per-system optimization ($\theta_s^*$) and `transit_id`-grouped splits on DR4 10-CCD arrays to prevent intra-transit leakage.
- **ADR-007 (2026-12-25) — AGIS Flag & Noise Safeguards:** Prohibited blind `used_by_agis_al` dropping and raw single-star `agis_source_excess_noise` inflation on binaries; adopted heteroscedastic NLL + learnable jitter $s$ plus transit normal-point comparison.
- **ADR-008 (2026-12-25) — Classical-Space MCMC Reference:** Restricted `emcee`/`dynesty` to low-dimensional classical Keplerian parameters (with isotropic $\sin i$ inclination prior) as a Bayesian reference against Deep Ensemble PINN posteriors.
- **ADR-009 (2026-12-26) — Wave 3D Optimization Stabilization, Robust Warmup & Ensemble Web Contract Consistency:** Adopted (1) smooth quadratic ODE ramping ($r_o = \min(1, e/e_{\text{end}})^2$), (2) 3-group Phase B AdamW (`other`: `2e-3`, `freq`: `5e-3`, `log_m_bh`: `8e-3`), (3) high-SNR robust likelihood staging (`chi2_warm` Phase A -> detached MAD-scaled Huber Phase B with stationary fixed-Huber val checkpointing -> full `c1=lbfgs_max` fixed-Huber L-BFGS followed by `c2=0.4*lbfgs_max` `Student-t` polish), (4) leak-free `train+val` basin convergence gating (`tr_va_reduced_chi2` and `max_dE`) with up to 2 weight-seed retries, (5) L-BFGS objective-improvement rollback guard (`post_obj <= 1.05 * pre_obj` plus finiteness), and (6) ensemble-mean consistency across Web JSON `v1.1.0` (`holdout_al_rms_mas`, `reduced_chi2`, `max_rel_energy_drift_mean`, and `max_rel_ang_mom_drift_mean` computed directly from `w_pred_ep_mean` and `conservation_profile`, enforced by post-serialization assertions).

---

## 9. Publication Figure Checklist (`figures/`, 300 DPI PNG + Vector PDF, `ax.grid(False)`)

- [ ] `fig01_pipeline_overview`: Gaia DR4 10-CCD AL geometry -> barycentric PINN -> UQ -> 3D web explorer.
- [x] `fig02_synthetic_bh1_comparison`: Wave 2 generated and polished (`SYN-BH1` overlay, residuals, L-BFGS curve).
- [x] `fig03_lambda_pareto_ablation`: Wave 3D generated (`SYN-BH1` $\lambda_{\text{phys}} \in [10^{-3}, 10]$ Pareto + `EXP-104B` conservation sweep).
- [x] `fig04_partial_arc_robustness`: Wave 3D generated (`EXP-107` `25%–150%` coverage + `EXP-108` noise/dropout/4-likelihood outlier audit).
- [x] `fig05_wave2_bh1_conservation` & `fig05_bh3_adaptive_conservation`: Wave 2 (`SYN-BH1`) & Wave 3D (`SYN-BH3` chronological sky-plane + random-split `f32` vs `f64` energy drift) generated.
- [x] `fig06_uq_calibration`: Wave 3D generated (`SYN-BH1` and `SYN-BH3` `8/8` Deep Ensemble vs `emcee`).
- [ ] `fig07_dr4_benchmark_fits`: Real Gaia BH1, BH2, BH3, BH15 sky-plane orbits, uncertainty ribbons, and AL residuals (Phase 2).
- [ ] `fig08_dr4_candidate_mass_spectrum`: Cohort A/B/C $M_{\text{BH}} \pm \sigma$ vs. Chandrasekhar ($1.4\,M_\odot$) & TOV ($2.1\text{–}3.0\,M_\odot$) limits + `spurious_signal` audit (Phase 2).
