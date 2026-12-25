# RESEARCH_LOG.md — Experiment Tracker and Lab Notebook

**Project:** `gaia-bh-pinn` (Orbital Dynamics PINN on Gaia DR4 Dormant Black Holes)  
**Investigator:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Started:** 2026-12-25  
**Primary Compute:** Local Windows (Lenovo ThinkPad T14 Gen 1, dev/tests), Kaggle GPU (T4 x2 / P100), Google Colab Pro (L4 / A100 + High-RAM)

This log tracks hypotheses, experimental configurations, quantitative metrics, failure modes, and architectural decisions chronologically. Link every logged run to a Git commit hash and saved checkpoint filename for full reproducibility.

---

## 1. Hypothesis Registry

| ID | Hypothesis | Evaluation Metric | Status |
| :--- | :--- | :--- | :--- |
| **H1** | A Newton–Kepler barycentric PINN reduces out-of-sample epoch RMS error and inferred $M_{\text{BH}}$ bias relative to an identical pure data-driven NN ($\lambda_{\text{phys}}=0$) across all orbital coverage regimes, with the largest margin in sparse/partial-arc orbits (BH3-like). | Held-out AL RMS (mas), relative error on $M_{\text{BH}}$ (%) | Partially Supported (`SYN-BH1` passed; `BH2`/`BH3` pending) |
| **H2** | Random Fourier Features / SIREN encoders significantly reduce spectral bias and converge faster than standard `Tanh` MLPs on multi-orbit Gaia BH1-like time-series (~10.8 orbits across 66 months). | Epochs to threshold loss, held-out RMS, final $M_{\text{BH}}$ error | Supported (`SYN-BH1`) |
| **H3** | Adding soft conservation-law penalties ($\varepsilon, \mathbf{h}$) reduces unphysical energy/angular-momentum drift over extrapolated epochs without hurting data likelihood on noisy observations. | Max $\|\Delta\varepsilon/\varepsilon_0\|$, max $\|\Delta\mathbf{h}/|\mathbf{h}_0|\|$, data $\chi^2_\nu$ | Inconclusive on `SYN-BH1` at $\lambda_{\text{cons}}=0.1$ (test on `BH3`/sweep) |
| **H4** | Using `float64` precision with L-BFGS fine-tuning outperforms `float32` AdamW-only training on high-eccentricity ($e \ge 0.7$) orbits near periastron. | NaN failure rate, final ODE residual, $M_{\text{BH}}$ bias | Open |

---

## 2. Reproducibility Protocol

Before adding any experiment row below, confirm:
- Random seed recorded (`42` default; ensemble seeds `42..51`).
- Git working tree committed and short SHA logged (`git rev-parse --short HEAD`).
- Device and dtype recorded (`cuda` / `cpu`, `float32` / `float64`, GPU model).
- Saved diagnostic figure path recorded (verify `ax.grid(False)` and readable typography).

---

## 3. Phase 0 — Schema Verification & Data Ingestion Log

| Date (WIB) | Script / Commit | Action | Output Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | Scaffold | Created `AGENTS.md`, `PRD.md`, `RESEARCH_LOG.md`, `README.md`, `research/DATA_SCHEMA.md` | Monorepo documentation baseline complete | Done |
| TBD | `00_inspect_schema.py` | Inspect live ESA Gaia DR4 TAP schema (`gaia_source`, NSS/orbital tables, epoch astrometry, `spurious_signal`, DataLink keys) | Verify exact table/column names and update `DATA_SCHEMA.md` | Pending |
| TBD | `01_fetch_dr4.py` | Fetch Gaia BH1, BH2, BH3 + initial DR4 candidate cohort | Check epoch count, baseline span, scan-angle coverage, flags | Pending |

---

## 4. Phase 1 — Synthetic Kepler Testbed Log

Ground-truth test cases (66-month irregular cadence, realistic AL noise):
- `SYN-BH1`: $P \approx 185.6\text{ d}$, $e \approx 0.45$, $M_* = 0.93\,M_\odot$, $M_{\text{BH}} = 9.6\,M_\odot$ (~10.8 orbits).
- `SYN-BH2`: $P \approx 1277\text{ d}$, $e \approx 0.52$, $M_* = 1.07\,M_\odot$, $M_{\text{BH}} = 8.9\,M_\odot$ (~1.57 orbits).
- `SYN-BH3`: $P \approx 4253\text{ d}$, $e \approx 0.73$, $M_* = 0.76\,M_\odot$, $M_{\text{BH}} = 32.7\,M_\odot$ (~0.47 orbit).

| Run ID | Date | Commit | Case | Model / Encoding | $\lambda_{\text{phys}}$ / $\lambda_{\text{cons}}$ | Dtype / Opt | Noise / Drop | Inferred $M_{\text{BH}}$ ($M_\odot$) | Rel. Err $M_{\text{BH}}$ | Holdout RMS (mas) | Max $\|\Delta\varepsilon/\varepsilon_0\|$ | Runtime / GPU | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-100` | 2026-12-25 | `b138745` | `SYN-BH1` | Classical LSQ (TRF) | N/A | `float64` / TRF | 1x / 0% | 10.099 +/- 0.246 | 5.19% | 0.0516 | 0.00e+00 | 6.4s / CPU | `SEED=42`, `P=185.652 d`, `e=0.447`, `rChi2=1.15`, `2D/3D=0.0180/0.0269 AU` (`+/-z`), `+2.03 sigma` noise realization (`artifacts/wave2/exp100_classical_lsq.json`) |
| `EXP-101` | 2026-12-25 | `b138745` | `SYN-BH1` | Pure NN (`Tanh`) | `0.0` / `0.0` | `float32` / AdamW | 1x / 0% | N/A | N/A | 2.2298 | 8.38e-01 | 8.6s / CPU | Spectral bias + underfit (`rChi2=80.97`, `2D/3D=0.9269/0.8559 AU`, `artifacts/wave2/exp-101.pt`) |
| `EXP-101B` | 2026-12-25 | `b138745` | `SYN-BH1` | Pure NN (`Fourier`) | `0.0` / `0.0` | `float64` / AdamW | 1x / 0% | N/A | N/A | 0.5476 | 8.42e+00 | 4.8s / CPU | Anti-confounding periodic control; overfits train (`trRMS=0.0331`, `rChi2=0.25`, `2D/3D=0.4562/0.5344 AU`, `artifacts/wave2/exp-101b.pt`) |
| `EXP-102` | 2026-12-25 | `b138745` | `SYN-BH1` | PINN (`Tanh`) | `1.0` / `0.0` | `float32` / AdamW | 1x / 0% | 3.887 | 59.51% | 2.0911 | 2.99e+00 | 18.4s / CPU | Fails H2 on 10.82 cycles (`rChi2=80.77`, `max |dh|=4.18e+01`, `artifacts/wave2/exp-102.pt`) |
| `EXP-103` | 2026-12-25 | `b138745` | `SYN-BH1` | PINN (`Fourier`, no cons) | `1.0` / `0.0` | `float64` / AdamW+LBFGS | 1x / 0% | 10.046 | 4.65% | 0.0513 | 7.37e-03 | 66.8s / CPU | All Phase 1 gates PASS; matches MLE within 0.5%; `rChi2=1.09`, `2D/3D=0.0177/0.0244 AU` (`+/-z`), `max |dh|=9.17e-03` (`artifacts/wave2/exp-103.pt`) |
| `EXP-104` | 2026-12-25 | `b138745` | `SYN-BH1` | PINN (`Fourier`, +cons) | `1.0` / `0.1` | `float64` / AdamW+LBFGS | 1x / 0% | 10.047 | 4.66% | 0.0513 | 7.39e-03 | 67.2s / CPU | All Phase 1 gates PASS; `rChi2=1.09`, `2D/3D=0.0178/0.0247 AU` (`+/-z`), `max |dh|=9.50e-03`; `0.1*L_cons ~ 5e-6` negligible vs `L_data~1` (`artifacts/wave2/exp-104.pt`) |
| `EXP-105` | TBD | — | `SYN-BH2` | PINN (Best from BH1) | TBD | `float64` / AdamW+LBFGS | 1x / 0% | — | — | — | — | — | Intermediate regime |
| `EXP-106` | TBD | — | `SYN-BH3` | Pure NN vs PINN | `0` vs Best | `float64` / AdamW+LBFGS | 1x / 0% | — | — | — | — | — | Partial-arc stress test |

### Ablation Sweep Matrix (Populate After First Passing `SYN-BH1` Run)
- **$\lambda_{\text{phys}}$ sweep:** `1e-3`, `1e-2`, `1e-1`, `1.0`, `10.0` (Pareto curve: Data Residual vs. ODE Residual).
- **Noise stress test:** `0.5x`, `1.0x`, `2.0x`, `5.0x` nominal Gaia AL error.
- **Cadence sparsity test:** `0%`, `20%`, `50%` random epoch dropout.
- **Precision comparison:** `float32` vs `float64` on `SYN-BH3` ($e = 0.73$).

---

## 5. Phase 2 — Gaia DR4 Real Data Benchmark and Candidate Cohort

| Run ID | Date | Commit | Gaia DR4 Source / Name | Input Mode | $N_{\text{obs}}$ / Span | Ensemble Size | DR4 Ref $M_{\text{BH}}$ ($M_\odot$) | PINN $M_{\text{BH}} \pm \sigma$ ($M_\odot$) | Reduced $\chi^2_\nu$ | `spurious_signal` Flag | Notes / Anomaly |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `DR4-001` | TBD | — | Gaia BH1 | AL only | — | 5–10 | — | — | — | — | Benchmark #1 |
| `DR4-002` | TBD | — | Gaia BH1 | AL + RV | — | 5–10 | — | — | — | — | Check $\pm z$ break |
| `DR4-003` | TBD | — | Gaia BH2 | AL (+RV) | — | 5–10 | — | — | — | — | Benchmark #2 |
| `DR4-004` | TBD | — | Gaia BH3 | AL (+RV) | — | 5–10 | — | — | — | — | Benchmark #3 |
| `DR4-C01..` | TBD | — | DR4 Candidates | AL (+RV) | — | 5–10 | — | — | — | — | Top 10–25 cohort |

---

## 6. Failure Modes and Debugging Notes

Record every dead end, NaN divergence, local minimum, or surprising residual pattern here (valuable for the Methods & Limitations section of the preprint).

| Date | Run ID | Symptom | Root Cause Diagnosis | Fix Applied |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | `EXP-103` (proto) | Overfit `train` AL noise (`0.029 mas`), large energy drift (`dE=0.35`), and ODE residual `49.7 AU/yr^2` | Normalizing `L_ode` by orbital acceleration `a_orb = omega^2 * r_est = 188.7 AU/yr^2` under-weighted physics by `(r_est/sigma_r)^2 ~ 1300x` relative to `L_data` (`1/sigma_AL^2`) | Normalized `L_ode` by train-only measurement-matched acceleration scale `a0 = omega_est^2 * (median(sigma_AL) / parallax) = 5.08 AU/yr^2`, restoring 1:1 dimensionless parity (`dE` dropped 48x to `7.37e-3`, `trRMS=0.0655 mas`) |
| 2026-12-25 | `EXP-104` (proto) | `M_bh` trapped near initial prior (`4.97 M_sun`) when `lambda_cons=0.1` ramped simultaneously with `lambda_phys` | Starting at uninformative `M_bh=5.0` yields near-zero/unbound mean energy `eps_bar`, creating a repulsive gradient barrier when normalizing `L_cons` by non-detached `|eps_bar|` before a bound orbit forms | Detached `eps_bar`/`h_bar` in denominators with train-derived orbital scale floors `(E0, h0)` and staged conservation ramp (`ep 180..380`, after ODE establishes bound orbit); `M_bh` converged cleanly to `10.047 M_sun` |
| 2026-12-25 | `EXP-102` | Severe underfitting (`test RMS = 2.09 mas`, `M_bh = 3.89 M_sun`, `dE = 2.99`) | Spectral bias of plain `Tanh` MLP over ~10.82 orbital cycles (`omega_tau ~ 34 rad / unit tau`) | Confirmed H2: replaced with `FourierMLPOrbitNet` initialized from train-only 2D astrometric periodogram (`EXP-103`/`EXP-104`) |

---

## 7. Architecture Decision Records (ADRs)

- **ADR-001 (2026-12-25) — PyTorch for PINN Core:** Selected PyTorch 2.x over TensorFlow/Keras (used in prior Gaia DR3 thesis) for cleaner second-order `autograd.grad` graphs, L-BFGS availability, and straightforward `float64` switching.
- **ADR-002 (2026-12-25) — Barycentric Mass-Function Parameterization:** Parameterized the luminous star's barycentric orbit directly with $\mu_{\text{eff}} = M_{\text{BH}}^3 / (M_* + M_{\text{BH}})^2$ and trainable $\log M_{\text{BH}}$ to avoid confusing barycentric radius $r_1$ with relative binary separation $r$.
- **ADR-003 (2026-12-25) — Phase-Gated Monorepo:** Locked `web/` (Next.js + R3F) until Phase 1 synthetic tests and Phase 2 DR4 benchmark validation pass, preventing premature UI polish before research validity.
- **ADR-004 (2026-12-25) — Start with Option H Before Expansion:** Prioritized Orbital Dynamics PINN (Option H) as the standalone core before optionally adding Option I (Galactic Potential PINN) or Option J (Relativistic Geodesic Surrogate PINN).
- **ADR-005 (2026-12-25) — Measurement-Matched ODE Scaling & Train-Only 2D Astrometric Periodogram:** Standardized ODE normalization to `a0 = omega_est^2 * (median(sigma_AL) / parallax)` (strictly from `train` observables) so `L_ode` and `L_data` share identical `sigma^-2` units, and initialized `FourierMLPOrbitNet` fundamental frequency `log_omega` from a `train`-only linear 2D astrometric periodogram respecting 1D scan angles `psi_k` (zero `val`/`test`/ground-truth leakage).

---

## 8. Preprint Figure Checklist

All figures must be exported in both 300 DPI PNG and vector PDF to `figures/`, with **no interior grid lines** and enlarged high-contrast typography.

- [ ] `fig01_pipeline_overview`: Schematic of Gaia DR4 epoch astrometry -> barycentric PINN -> ensemble UQ -> 3D web visualizer.
- [x] `fig02_synthetic_bh1_comparison`: Raw epochs vs. Classical LSQ (`EXP-100`) vs. Pure NN (`EXP-101B`) vs. PINN (`EXP-103`) vs. Ground Truth orbit + AL residuals + convergence (`figures/fig02_synthetic_bh1_comparison.{png,pdf}`, commit `b138745`).
- [ ] `fig03_lambda_pareto_ablation`: Data loss vs. ODE loss Pareto frontier and inferred $M_{\text{BH}}$ bias across $\lambda_{\text{phys}}$.
- [ ] `fig04_coverage_regime_stress`: Relative $M_{\text{BH}}$ error across BH1/BH2/BH3 coverage regimes and noise/dropout sweeps.
- [ ] `fig05_conservation_drift`: Fractional energy $\varepsilon(t)$ and angular momentum $|\mathbf{h}(t)|$ drift (Wave 2 `SYN-BH1` diagnostic saved as `figures/fig05_wave2_bh1_conservation.{png,pdf}`, commit `b138745`; full BH1/BH2/BH3 panel pending Wave 3).
- [ ] `fig06_dr4_benchmark_fits`: Gaia BH1, BH2, BH3 sky-plane orbits, ensemble uncertainty ribbons, and residual diagnostics.
- [ ] `fig07_dr4_candidate_mass_spectrum`: Candidate $M_{\text{BH}} \pm \sigma$ ranked against Chandrasekhar (~$1.4\,M_\odot$) and TOV (~$2.1\text{–}3.0\,M_\odot$) limits.
