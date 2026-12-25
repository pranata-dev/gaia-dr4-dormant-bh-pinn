# RESEARCH_LOG.md — Experiment Tracker and Lab Notebook

**Project:** `gaia-bh-pinn` (Per-System Barycentric Orbital Dynamics PINN for Gaia DR4 Dormant Black Holes)  
**Investigator:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Started:** 2026-12-25  
**Primary Compute:** Local Windows (Lenovo ThinkPad T14 Gen 1, Python 3.14.2 / PyTorch 2.16.0+cpu), Kaggle (CPU / T4 x2 / P100), Google Colab Pro (L4 / A100 + High-RAM)

This log tracks hypotheses, exact experimental metrics, failure modes, and architectural decisions chronologically. Every run links to a Git commit SHA and cached artifact under `artifacts/`. All conservation drift metrics use mean-centered notation: $|\varepsilon(\tau) - \bar{\varepsilon}| / |\bar{\varepsilon}|$ and $\|\mathbf{h}(\tau) - \bar{\mathbf{h}}\| / \|\bar{\mathbf{h}}\|$.

---

## 1. Hypothesis Registry

| ID | Hypothesis | Primary Evaluation Metric | Status |
| :--- | :--- | :--- | :--- |
| **H1** | A barycentric Newton–Kepler PINN reduces out-of-sample AL RMS and recovers physical 3D trajectories/masses far more reliably than unconstrained NNs ($\lambda_{\text{phys}}=0$, including identical Fourier encodings), with largest leverage under incomplete orbital coverage. | Holdout AL RMS (mas), 2D/3D RMS (AU), relative $M_{\text{BH}}$ error (%) | **Supported on `SYN-BH1`** (`EXP-101B` vs `EXP-103`); partial-arc (`SYN-BH3`, `25%–150%`) pending Wave 3 |
| **H2** | Periodic encodings (Fourier Features / SIREN) reduce spectral bias and converge reliably on multi-orbit signals (`SYN-BH1`, 10.82 cycles) where standard `Tanh` MLPs fail. | Holdout AL RMS, $M_{\text{BH}}$ error, ODE residual | **Partially Supported** (`EXP-102` failed vs `EXP-103`, but confounded by `f32` + AdamW-only; unconfounded `EXP-102B` `Tanh+f64+L-BFGS` queued in Wave 3) |
| **H3** | Soft mean-centered conservation penalties ($\bar{\varepsilon}, \bar{\mathbf{h}}$) reduce orbital drift over extrapolated/sparse epochs without harming data likelihood. | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$, max $\|\Delta\mathbf{h}/\|\bar{\mathbf{h}}\|\|$, $\chi^2_\nu$ | **Inconclusive on `SYN-BH1`** (`lambda_cons=0.1` negligible at $\sim 10^{-5}$ vs $\mathcal{L}_{\text{data}} \sim 1$; sweep $\lambda_{\text{cons}} \in \{1, 10, 100\}$ + `SYN-BH3` queued in Wave 3) |
| **H4** | `float64` precision + `L-BFGS` fine-tuning (plus adaptive periastron collocation) outperforms `float32` AdamW-only training on high-eccentricity orbits ($e \ge 0.7$, ~41x periastron acceleration contrast on `SYN-BH3`). | NaN rate, periastron drift spike, ODE RMS, $M_{\text{BH}}$ error | **Strong evidence for L-BFGS** on `SYN-BH1` (`fig02d`); direct `f32` vs `f64` & high-$e$ `SYN-BH3` test queued in Wave 3 |
| **H5** | Deep Ensemble PINN uncertainties capture parameter spread reliably when audited against low-dimensional classical Bayesian posteriors (`emcee`/`dynesty`) under both full and partial-arc coverage. | 68% / 95% coverage, interval width, posterior agreement | **Open** (queued in Wave 3 / Phase 2) |

---

## 2. Reproducibility Protocol

Before logging any experiment row:
- Record exact random seed (`42` default; ensemble seeds `42..51`), Git short SHA, device, and `dtype`.
- Verify zero `test`-split or ground-truth leakage into initialization, periodogram, scaling, or model selection.
- Report $\chi^2_\nu$ using physical orbital degrees of freedom ($p_{\text{phys}}$) explicitly (never NN parameter count).
- Visually inspect all generated PNG/PDF plots (`ax.grid(False)`, no text/legend collisions, East-left sky-plane).

---

## 3. Phase 0 & Wave 1 — Repository Setup and Synthetic Sanity Verification

| Date (WIB) | Commit / Notebook | Action | Verified Output Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | `9cfbf36` | Normalized docs layout (`AGENTS.md`, `PRD.md`, `RESEARCH_LOG.md`, `README.md`, `research/DATA_SCHEMA.md`), initialized Git + `.gitignore` | Clean baseline tree; `data/`, `artifacts/`, `.venv/`, `.env*` ignored | Done |
| 2026-12-25 | `5c27774` | Updated `AGENTS.md` and `README.md` for notebook-first workflow (`research/notebooks/`) | Minimal `docs:` sync committed | Done |
| 2026-12-25 | `b0adc07` | Created & executed `research/notebooks/01_phase1_synthetic_pinn.ipynb` Cells 0–3 (`float64`, `SEED=42`) | `G=39.478417604357`; cubic round-trip err `0.000e+00`; circular ODE residual `2.005e-10 AU/yr^2`; energy/ang-mom drift `6.533e-16` / `3.518e-16`; `dL/d(log M_bh)=2137.803`; cached `data/synthetic/*.parquet`; saved `figures/wave1_synthetic_sanity.png` | Done |
| 2026-12-25 | `v2.0 sync` | Synchronized all 5 `.md` files to v2.0 (Blueprint 1/2 audit + Wave 2 findings + DR4 CCD/AGIS safeguards) | Ready for Wave 3 and Phase 2 ingestion | Done |
| TBD | `00_dr4_schema_and_fetch.ipynb` | Live ESA Gaia DR4 TAP inspection (`bh_two_body_orbit`, `nss_*`, `spurious_signal`, `epoch_astrometry` 10-CCD arrays) | Confirm exact live column spellings & DataLink keys | Pending |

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

| Run ID | Commit | Model / Encoding | $\lambda_{\text{phys}}$ / $\lambda_{\text{cons}}$ | Dtype / Opt | $M_{\text{BH}}$ ($M_\odot$) | Rel. Err | Train RMS (mas) | Val RMS (mas) | **Test RMS (mas)** | $\chi^2_\nu$ ($p=7$) | 2D / 3D ($\pm z$) RMS (AU) | Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | Max $\|\Delta\mathbf{h}/\|\bar{\mathbf{h}}\|\|$ | ODE RMS ($\text{AU}/\text{yr}^2$) | Runtime |
| :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `EXP-100` | `b138745` | Classical LSQ (TRF) | N/A | `f64` / TRF | `10.099 ± 0.246` | `5.19%` | `0.0671` | `0.0418` | `0.0516` | `1.15` | `0.0180` / `0.0269` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `6.4s` |
| `EXP-101` | `b138745` | Pure NN (`Tanh`) | `0` / `0` | `f32` / AdamW | N/A | N/A | `0.5452` | `0.8985` | `2.2298` | `80.97` | `0.9269` / `0.8559` | `8.38e-01` | `4.68e+01` | `1.56e+02` | `8.6s` |
| `EXP-101B` | `b138745` | Pure NN (`Fourier`) | `0` / `0` | `f64` / AdamW | N/A | N/A | `0.0331` | `0.3157` | `0.5476` | `0.25` | `0.4562` / `0.5344` | `8.42e+00` | `1.10e+01` | `1.33e+03` | `4.8s` |
| `EXP-102` | `b138745` | PINN (`Tanh`) | `1.0` / `0` | `f32` / AdamW | `3.887` | `59.51%` | `0.5546` | `0.7865` | `2.0911` | `80.77` | `0.9222` / `3.0452` | `2.99e+00` | `4.18e+01` | `1.26e+01` | `18.4s` |
| `EXP-103` | `b138745` | PINN (`Fourier`) | `1.0` / `0` | `f64` / AdamW+LBFGS | `10.046` | `4.65%` | `0.0655` | `0.0423` | `0.0513` | `1.09` | `0.0177` / `0.0244` | `7.37e-03` | `9.17e-03` | `1.30e+00` | `66.8s` |
| `EXP-104` | `b138745` | PINN (`Fourier`) | `1.0` / `0.1` | `f64` / AdamW+LBFGS | `10.047` | `4.66%` | `0.0655` | `0.0423` | `0.0513` | `1.09` | `0.0178` / `0.0247` | `7.39e-03` | `9.50e-03` | `1.31e+00` | `67.2s` |

**Cached Wave 2 artifacts (`artifacts/wave2/`, gitignored):** `exp100_classical_lsq.json` (`P = 185.652 d`, `e = 0.4473`, `i = 125.07 deg`, `train chi2 = 33.48`), `exp-101.pt`, `exp-101b.pt`, `exp-102.pt`, `exp-103.pt`, `exp-104.pt`.

### Wave 2 Audit Notes (Critical Interpretations)
1. **All 3 `SYN-BH1` gates PASSED** (`EXP-103` & `EXP-104`), with `EXP-103` cutting test AL RMS `10.7x` vs. `EXP-101B` (`0.5476 -> 0.0513 mas`) and recovering unobserved $z_1(t)$ (sign-aligned `z`-component RMS $\approx 0.0341\ \text{AU}$, implied by $\sqrt{3\cdot\text{RMS}_{3\text{D}}^2 - 2\cdot\text{RMS}_{2\text{D}}^2}$) via $1/|\mathbf{r}_1|^3$ coupling.
2. **Do not claim PINN beats LSQ on `SYN-BH1`:** `EXP-100` (`10.099 ± 0.246 M_sun`) sits `+2.03 sigma` above `9.60 M_sun` on this single `SEED=42` noise realization (elasticity $d\ln\mu_{\text{eff}}/d\ln M_{\text{BH}} = 1.177$, so `+6.12%` in $\mu_{\text{eff}}$ corresponds to `+2.00%` in $a_1$, i.e., $d\ln M_{\text{BH}}/d\ln a_1 \approx 2.55$). `EXP-103` agrees with the exact MLE within `0.52%`, while taking ~`10.4x` longer on CPU.
3. **`L-BFGS` drives ~80% of convergence (`fig02d`):** By end of `AdamW` (iter 800), $M_{\text{BH}} \approx 6.1\,M_\odot$ and $\mathcal{L}_{\text{ODE}} \approx 5$; `L-BFGS` (iters 800–1050) drops $\mathcal{L}_{\text{ODE}}$ by ~2 orders of magnitude and snaps $M_{\text{BH}}$ to `10.05 M_sun`.
4. **Periodic periastron spikes (`fig05`):** ~11 regular drift peaks match `T/P = 10.82` periastron passages ($(1+e)^2/(1-e)^2 \approx 6.95\times$ accel. contrast). On `SYN-BH3` ($e=0.73$), contrast jumps to `41.1x`, motivating adaptive collocation in Wave 3.

---

## 5. Phase 1 Wave 3 — Queued Experiments (`01_phase1_synthetic_pinn.ipynb` Cells 8–10)

| Run ID | Target | Experiment Design | Purpose | Status |
| :--- | :--- | :--- | :--- | :--- |
| `EXP-100-MC20` | `SYN-BH1` | 20-seed noise realizations for Classical LSQ | Confirm zero systematic bias (verify `+2.03 sigma` was finite-sample noise) | Queued |
| `EXP-102B` | `SYN-BH1` | PINN (`Tanh`, `f64`, `AdamW+LBFGS`) | Unconfounded H2 control isolating `Tanh` vs. `Fourier` | Queued |
| `EXP-103-SIREN` | `SYN-BH1` | PINN (`SIREN`, `f64`, `AdamW+LBFGS`) | Compare Fourier Features vs. SIREN | Queued |
| `EXP-104B` | `SYN-BH1` | $\lambda_{\text{cons}} \in \{1, 10, 100\}$ + separate $\lambda_E / \lambda_h$ | Properly resolve H3 scale sensitivity | Queued |
| `EXP-105` | `SYN-BH2` | Classical LSQ vs. Pure NN vs. PINN (random + chrono splits) | Intermediate regime ($T/P = 1.57$) | Queued |
| `EXP-106` | `SYN-BH3` | Classical LSQ vs. Pure NN vs. PINN (random + chrono; `f32` vs `f64`; uniform vs. adaptive periastron collocation) | Partial-arc ($T/P = 0.47$) & high-$e$ ($0.73$) stress test (H1, H3, H4) | Queued |
| `EXP-107` | Synthetic | Controlled partial-arc coverage sweep (`25% / 50% / 75% / 100% / 150%`) | Core RQ2 contribution curve | Queued |
| `EXP-108` | Synthetic | Noise (`0.5x–5x`), transit dropout (`20% / 50%`), outlier robustness (NLL vs. Student-$t$), $\lambda_{\text{phys}}$ Pareto (`1e-3..10`) | Stress-test robustness & Pareto frontier | Queued |
| `EXP-109` | `SYN-BH1/3` | Deep Ensemble ($K=5\text{–}10$) vs. Classical `emcee` MCMC posterior + Pydantic JSON dry run | Resolve H5 UQ calibration & validate Web JSON v1.1 contract | Queued |

---

## 6. Phase 2 — Gaia DR4 Real-Data Benchmark & Candidate Cohort (`02_phase2_dr4_train_and_export.ipynb`, Pending)

| Run ID | System / Cohort | Mode | Preprocessing | $N_{\text{transits}}$ / CCDs | Ensemble / MCMC | DR4 Ref $M_{\text{BH}}$ | PINN $M_{\text{BH}} \pm \sigma$ | $\chi^2_\nu$ | `spurious_signal` | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `DR4-001` | Gaia BH1 (Pilot, Cohort A) | AL only | CCD NLL+$s$ vs. normal-pt | — | 5 / `emcee` | `[VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-002` | Gaia BH1 (Cohort B) | AL + RV | CCD NLL+$s$ + RV | — | 5 / `emcee` | `[VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-003` | Gaia BH2 (Cohort A/B) | AL (+RV) | CCD NLL+$s$ | — | 5 / `emcee` | `[VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-004` | Gaia BH3 (Cohort A/B) | AL (+RV) | CCD NLL+$s$ | — | 5 / `emcee` | `~31.1 [VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-005` | Gaia BH15 (Cohort B) | AL + RV | `AstroSpectroSB1` | — | 5 / `emcee` | `~37.4 [VERIFY-LIVE]` | — | — | — | Pending |
| `DR4-C01..` | Level 1/2/3 DR4 Cohort | AL (+RV) | Clean vs. AGIS/multipeak | — | 3–5 | `[VERIFY-LIVE]` | — | — | — | Pending |

---

## 7. Failure Modes and Debugging Notes

| Date | Run ID | Symptom | Root Cause Diagnosis | Fix / Scientific Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | Wave 2 proto | PINN trapped at $M_{\text{BH}} \approx 5\,M_\odot$ with small conservation loss | Unscaled ODE + premature conservation penalty pulled orbit toward zero-energy/small-amplitude manifold | Applied measurement-matched $a_0 = \omega_{\text{est}}^2 \sigma_r$, detached $(\varepsilon_0, h_0)$, and delayed conservation ramp until after bound orbit formed |
| 2026-12-25 | `EXP-102` | `Tanh` PINN reduced ODE RMS (`156 -> 12.6`) while `3D RMS` exploded to `3.045 AU` and $M_{\text{BH}}$ collapsed to `3.89 M_sun` | Spectral bias prevented 10.82-cycle oscillation; network exploited unobserved $z$-axis by pushing $|\mathbf{r}_1|$ large to cheapen $G\mu_{\text{eff}}/|\mathbf{r}_1|^2$ | Documented as canonical PINN inverse failure mode; resolved by periodic Fourier encoding + `f64` + `L-BFGS` |
| 2026-12-25 | `EXP-104` | $\lambda_{\text{cons}} = 0.1$ produced nearly identical drift to `EXP-103` (`7.39e-3` vs `7.37e-3`) | At $7\times 10^{-3}$ drift, $0.1\,\mathcal{L}_{\text{cons}} \sim 4\times 10^{-6}$ is ~5 orders below $\mathcal{L}_{\text{data}} \sim 1$ | Scheduled $\lambda_{\text{cons}} \in \{1, 10, 100\}$ sweep in Wave 3 (`EXP-104B`) |
| 2026-12-25 | `fig02` | Visual polish needed before preprint: Panel (d) reference line crosses legend text; Panel (a) legend clips bottom of ellipse; Panel (c) single `-1.45 mas` NN outlier compresses PINN residuals | Default legend placement & unclipped outlier y-range | Logged for final figure polish pass in `01_phase1_synthetic_pinn.ipynb` / Wave 3 |

---

## 8. Architecture Decision Records (ADRs)

- **ADR-001 (2026-12-25) — PyTorch 2.x for PINN Core:** Selected PyTorch over Keras/TF for clean second-order `autograd.grad`, `float64`, and `L-BFGS`.
- **ADR-002 (2026-12-25) — Barycentric Mass-Function Parameterization:** Modeled luminous star barycentric position $\mathbf{r}_1(t)$ directly with $\mu_{\text{eff}} = M_{\text{BH}}^3/(M_* + M_{\text{BH}})^2$ under explicit $\beta = 0$ dark-companion assumption.
- **ADR-003 (2026-12-25) — Hard Phase Lock on `web/`:** Locked Next.js + R3F frontend until Phase 1–2 validation gates pass.
- **ADR-004 (2026-12-25) — Core Paper #1 Focused on Option H:** Scoped Paper #1 strictly to orbital reconstruction & mass inference; deferred Extension I (`galpy` + Galactic Potential PINN) and Extension J (Relativistic Surrogate) post-core.
- **ADR-005 (2026-12-25) — Measurement-Matched ODE Scaling, Train-Only Periodogram & Staged Ramp:** Normalized $\mathcal{L}_{\text{ODE}}$ by $a_0 = \omega_{\text{est}}^2 \sigma_r$ from `train`-only observables, initialized `FourierMLPOrbitNet` fundamental frequency `log_omega` via a `train`-only linear 2D astrometric periodogram respecting 1D scan angles $\psi_k$, and staged Phase A warmup -> Phase B physics ramp -> Phase C `L-BFGS`.
- **ADR-006 (2026-12-25) — Strict Per-System Paradigm & Per-Transit Splitting:** Locked independent per-system optimization ($\theta_s^*$) and `transit_id`-grouped splits on DR4 10-CCD arrays to prevent intra-transit leakage.
- **ADR-007 (2026-12-25) — AGIS Flag & Noise Safeguards:** Prohibited blind `used_by_agis_al` dropping and raw single-star `agis_source_excess_noise` inflation on binaries; adopted heteroscedastic NLL + learnable jitter $s$ plus transit normal-point comparison.
- **ADR-008 (2026-12-25) — Classical-Space MCMC Reference:** Restricted `emcee`/`dynesty` to low-dimensional classical Keplerian parameters as a calibrated Bayesian reference against Deep Ensemble PINN posteriors.

---

## 9. Publication Figure Checklist (`figures/`, 300 DPI PNG + Vector PDF, `ax.grid(False)`)

- [ ] `fig01_pipeline_overview`: Gaia DR4 10-CCD AL geometry -> barycentric PINN -> UQ -> 3D web explorer.
- [x] `fig02_synthetic_bh1_comparison`: Wave 2 generated (`b138745`); *needs minor legend/ylim polish before manuscript*.
- [ ] `fig03_lambda_pareto_ablation`: Data vs. ODE Pareto frontier and $M_{\text{BH}}$ bias across $\lambda_{\text{phys}}$ & $\lambda_{\text{cons}}$.
- [ ] `fig04_partial_arc_robustness`: Relative $M_{\text{BH}}$ error & holdout RMS across `25%–150%` coverage + `SYN-BH2/3` & noise/dropout sweeps.
- [x] `fig05_wave2_bh1_conservation`: Wave 2 generated (`b138745`); expand with `SYN-BH3` adaptive collocation comparison in Wave 3.
- [ ] `fig06_uq_calibration`: Deep Ensemble vs. `emcee` classical posterior coverage & corner comparisons.
- [ ] `fig07_dr4_benchmark_fits`: Real Gaia BH1, BH2, BH3, BH15 sky-plane orbits, uncertainty ribbons, and AL residuals.
- [ ] `fig08_dr4_candidate_mass_spectrum`: Cohort A/B/C $M_{\text{BH}} \pm \sigma$ vs. Chandrasekhar ($1.4\,M_\odot$) & TOV ($2.1\text{–}3.0\,M_\odot$) limits + `spurious_signal` audit.
