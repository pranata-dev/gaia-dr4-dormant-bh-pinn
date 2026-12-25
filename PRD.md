# PRD.md — Orbital Dynamics PINN for Gaia DR4 Dormant Black Holes

**Project Name:** `gaia-bh-pinn`  
**Owner / Principal Investigator:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Version:** 2.0 (Synchronized with Wave 1–2 empirical findings + Blueprint 1/2 methodological audit)  
**Target Timeline:** 8–12 Week Core Sprint (Preprint v1 + Interactive Web MVP; journal submission & Galactic Extension follow)  
**Proposed Core Paper Title:**  
*Physics-Informed Neural Networks for Orbital Reconstruction and Mass Inference of Dormant Black Hole Binaries Using Gaia DR4: An Uncertainty-Aware Comparative Study with Keplerian Optimization and Neural Network Baselines*

**Primary Deliverables:**
1. Reproducible research repository (`pranata-dev/gaia-bh-pinn`) + arXiv/Zenodo-ready LaTeX preprint supporting international MSc/PhD graduate applications.
2. Public interactive 3D scientific web application (`Gaia Black Hole Research Explorer`, built with Next.js + React Three Fiber, deployed on Vercel).

---

## 1. Executive Summary and Scientific Positioning

Gaia Data Release 4 (DR4, released December 2, 2026) extends astrometric observations to 66 months (July 2014 – January 2020), unlocks full CCD-level epoch time-series astrometry (`gaiadr4.epoch_astrometry`), and introduces the dedicated dormant black hole binary catalog (`gaiadr4.bh_two_body_orbit`).

This project extends the author's prior B.S. Physics thesis on Gaia DR3 (tabular neural networks on 1.35M stars), deliberately shifting from **static catalog emulation** to a **per-system barycentric inverse physics framework**. Crucially, we do **not** aim to replace Gaia's official Non-Single Star (NSS) pipeline, nor do we claim to be the first independent epoch-level analysis (independent DR4 epoch modeling, e.g., Tenachi et al. 2026, and DR4 natal-kick studies, e.g., Mapelli et al. 2026, appeared in December 2026).

### Defensible Research Contribution
> A per-system barycentric physics-informed inverse framework for uncertainty-aware recovery of dormant black-hole companion masses from 1D along-scan astrometry, with controlled evaluation under incomplete orbital coverage, noise/artifact stress tests, and transparent benchmarking against classical Keplerian optimization, Bayesian posterior sampling, and unconstrained neural networks.

*Strategic Scope Decision:* Core Paper #1 focuses strictly on **Binary Orbital Reconstruction and Mass Inference (Option H)**. Galactic Dynamics and Natal-Kick analysis (Extension I, benchmarked against `galpy`) and Relativistic Lensing Surrogates (Extension J) are explicitly scoped as post-core extensions so they never dilute or delay core scientific validity.

---

## 2. Literature Foundation (Key References)

Exact numeric catalog values and late-December 2026 arXiv metadata marked `[VERIFY-LIVE]` must be re-verified directly against PDFs and the live ESA DR4 Archive before manuscript submission.

- **Gaia DR4 Dormant Black Holes & Processing:**
  - Gaia Collaboration et al. (2026), *Gaia DR4: Dormant black holes discovered in binaries* (`arXiv:2612.04279`) — 26 high-confidence binary BHs (23 newly discovered + BH1/BH2/BH3).
  - Arenou et al. (2026), *Gaia DR4: Astrometric Binary Processing* (`arXiv:2612.04623`) — NSS astrometric processing, scan geometry, and epoch modeling.
  - Independent candidate audit of 126 `bh_two_body_orbit` entries (`arXiv:2612.09953` `[VERIFY-LIVE]`: 26 solid Level 1, 29 uncertain Level 2, 71 refuted Level 3).
  - Tenachi, Ibata, Ferrone & Shankar (2026), *Gaia's Eleven* (`arXiv:2612.33435` `[VERIFY-LIVE]`) — joint epoch astrometry + spectroscopy discovering BH27; shapes our precise research gap.
  - Discovery papers: Gaia BH1 (El-Badry et al. 2023), Gaia BH2 (El-Badry et al. 2023), Gaia BH3 (Gaia Collaboration 2024).
- **PINNs & Uncertainty Quantification:**
  - Raissi, Perdikaris & Karniadakis (2019), *Physics-informed neural networks* (JCP).
  - Periodic representations (Fourier Features, SIREN), Deep Ensembles, and Bayesian MCMC/Nested Sampling (`emcee`, `dynesty`).
- **Galactic Dynamics & Natal Kicks (Extension I Context):**
  - Bovy (2015), `galpy` (`arXiv:1412.3451`); Mapelli et al. (2026), *Exploring black hole natal kicks with Gaia DR4* (`arXiv:2612.19351`).

---

## 3. Core Research Questions

- **RQ1 (Physical Reconstruction & Numerical Stability):** How accurately can a per-system direct-coordinate barycentric PINN reconstruct the 3D stellar trajectory $\mathbf{r}_1(t)$ from noisy, irregularly sampled 1D Gaia DR4 along-scan astrometry across multi-orbit, intermediate, and partial-arc regimes—and how do periodic encodings (Fourier/SIREN), `float64` + `L-BFGS`, adaptive periastron collocation, and conservation penalties govern convergence?
- **RQ2 (Mass Recovery, Partial-Arc Robustness & Uncertainty Calibration):** To what extent does physics-informed regularization improve effective mass-parameter ($\mu_{\text{eff}} \to M_{\text{BH}}$) recovery, out-of-sample interpolation/extrapolation, and uncertainty calibration compared with classical Keplerian optimization (`least_squares`, `emcee`/`dynesty`) and unconstrained neural networks ($\lambda_{\text{phys}} = 0$) under incomplete orbital coverage (`25%`–`150%`)?
- **RQ3 (Gaia DR4 Real-Data Validation & Artifact Audit):** How consistently does the frozen PINN pipeline recover orbital parameters and black-hole mass constraints for Gaia DR4 benchmark systems (Gaia BH1 pilot, BH2, BH3, BH15) and candidate tiers (`confidence_level` 1/2/3), and how do `spurious_signal`, `multipeak`/`blended` transits, and flux ratio assumptions ($\beta$) impact robustness?

---

## 4. Exact Mathematical Formulation

### 4.1 Paradigm: Per-System Direct-Coordinate Barycentric Inverse PINN
Each binary system $s$ with dataset $\mathcal{D}_s$ is fitted independently ($\theta_s^* = \arg\min_{\theta_s}\mathcal{L}(\theta_s; \mathcal{D}_s)$). A neural network maps normalized time $\tau \in [-1, 1]$ directly to the 3D barycentric position of the luminous star $\hat{\mathbf{r}}_1(\tau) = (\hat{x}_1, \hat{y}_1, \hat{z}_1)^\top$ in AU.

### 4.2 Barycentric Equation of Motion and Photocentre Relation
Let $M_*$ ($M_1$) be the luminous star mass (external prior) and $M_{\text{BH}}$ ($M_2$) the unseen companion mass. From $M_1\mathbf{r}_1 + M_2\mathbf{r}_2 = \mathbf{0}$, the exact barycentric ODE for the luminous star is:

$$\frac{d^2\mathbf{r}_1}{dt^2} + \frac{G\,\mu_{\text{eff}}}{\left(|\mathbf{r}_1|^2 + \epsilon^2\right)^{3/2}}\mathbf{r}_1 = \mathbf{0}, \qquad \mu_{\text{eff}} = \frac{M_{\text{BH}}^3}{(M_* + M_{\text{BH}})^2}$$

with $G = 4\pi^2\ \text{AU}^3\,M_\odot^{-1}\,\text{yr}^{-2}$ and $\epsilon = 10^{-6}\ \text{AU}$.

**Photocentre & Flux Ratio ($\beta$):** Gaia observes the photocentre $\mathbf{r}_{\text{ph}} = (B - \beta)\mathbf{r}$, where $B = M_2/(M_1 + M_2)$ and $\beta = F_2/(F_1 + F_2)$. Under the dark-companion assumption ($\beta \approx 0$), $\mathbf{r}_{\text{ph}} = \mathbf{r}_1$ and $\mu_{\text{eff}}$ equals the astrometric mass function $f_{M,a} = (a_0/\varpi_{\text{corr}})^3 P^{-2}$. For luminous non-BH contaminants ($\beta > 0$), $\mathbf{r}_{\text{ph}} = (1 - \beta/B)\mathbf{r}_1$, biasing naive dark-companion mass inference downward by $(1 - \beta/B)^3$ in $\mu_{\text{eff}}$.

**Identifiability & Mass Marginalization:** Astrometry directly constrains $\mu_{\text{eff}}$. Companion mass $M_{\text{BH}}$ is recovered by propagating posterior $\mu_{\text{eff}}$ samples against the external stellar mass prior $P(M_*)$ through the unique positive real root of $M_{\text{BH}}^3 - \mu_{\text{eff}}(M_* + M_{\text{BH}})^2 = 0$:

$$P(M_{\text{BH}} \mid \mathcal{D}_s) = \int P(M_{\text{BH}} \mid \mu_{\text{eff}}, M_*)\, P(\mu_{\text{eff}}, M_* \mid \mathcal{D}_s)\, d\mu_{\text{eff}}\, dM_*$$

Note the local mass-to-axis elasticity: $\frac{d\ln\mu_{\text{eff}}}{d\ln M_{\text{BH}}} = 3 - \frac{2M_{\text{BH}}}{M_* + M_{\text{BH}}}$ (e.g., $\approx 1.177$ for Gaia BH1, meaning a $2\%$ shift in $a_1$ shifts $M_{\text{BH}}$ by $\approx 5.1\%$).

### 4.3 Gaia 1D Along-Scan Observation Model & Likelihood
At transit/CCD epoch $t_k$ with scan position angle $\psi_k$ (East of North) and along-scan parallax factor $\Pi_{\text{AL},k}$ (or $(f_{\alpha,k}, f_{\delta,k})$):

$$w_{\text{AL}}^{\text{pred}}(t_k) = \left[\Delta\alpha_0^* + \mu_\alpha^*(t_k - t_{\text{ref}}) + \varpi x_1(t_k)\right]\sin\psi_k + \left[\Delta\delta_0 + \mu_\delta(t_k - t_{\text{ref}}) + \varpi y_1(t_k)\right]\cos\psi_k + \varpi\,\Pi_{\text{AL},k}$$

*(In Phase 1 synthetic testbeds, pure orbital projection is tested first before enabling full joint 5-parameter astrometric + orbital fitting prior to Phase 2 real DR4 runs.)*

**Heteroscedastic Observation Likelihood (Phase 2 Default):**
$$\mathcal{L}_{\text{obs}} = \frac{1}{2N_{\text{obs}}}\sum_{k=1}^{N_{\text{obs}}} \left[\frac{\left(w_{\text{AL}}^{\text{obs}}(t_k) - w_{\text{AL}}^{\text{pred}}(t_k)\right)^2}{\sigma_k^2 + s^2} + \ln\left(\sigma_k^2 + s^2\right)\right]$$
where $\sigma_k$ is `centroid_pos_error_al` and $s \ge 0$ is a learnable excess jitter parameter (switchable to Student-$t$ or Huber robust likelihood for `multipeak`/`blended` robustness tests). When fixed $s = 0$ in clean synthetic benchmarks, this reduces to weighted $\chi^2 / N_{\text{obs}}$.

**Intra-Transit CCD Correlation Safeguard:** Because up to 10 CCDs within a single Gaia `transit_id` share correlated attitude/calibration errors, Phase 2 must benchmark (i) CCD-level fits with learnable jitter $s$ against (ii) transit-level inverse-variance weighted normal points so parameter uncertainties are not artificially underestimated.

**Optional Radial Velocity (RV) Term (Cohort B Only):**
$$\mathcal{L}_{\text{RV}} = \frac{1}{N_{\text{RV}}}\sum_{j=1}^{N_{\text{RV}}} \left(\frac{v_{z,\text{pred}}(t_j) + \gamma - v_{r,j}}{\sigma_{v,j}}\right)^2$$
where $v_{z,\text{pred}} = 4.74047\,\frac{dz_1}{dt}$ [km/s]. Cohort A ("astrometry-only") runs strictly set $\mathcal{L}_{\text{RV}} = 0$.

### 4.4 Composite Physics-Informed Loss Function
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{obs}} + \lambda_{\text{phys}}\,\mathcal{L}_{\text{ODE}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}} + \lambda_{\text{prior}}\,\mathcal{L}_{\text{prior}}$$

1. **Dimensionless ODE Collocation Loss:** Evaluated on $N_c$ dense collocation points $\{\tau_m\} \subset [-1, 1]$ (with optional adaptive residual-based refinement near high-acceleration periastron segments for $e \ge 0.7$):
   $$\mathcal{L}_{\text{ODE}} = \frac{1}{N_c}\sum_{m=1}^{N_c}\frac{1}{a_0^2}\left\|\frac{4}{T^2}\frac{d^2\mathbf{r}_1}{d\tau^2}(\tau_m) + \frac{G\,\mu_{\text{eff}}}{\left(|\mathbf{r}_1(\tau_m)|^2 + \epsilon^2\right)^{3/2}}\mathbf{r}_1(\tau_m)\right\|_2^2$$
   with measurement-matched scale $a_0 = \omega_{\text{est}}^2\cdot(\text{median}(\sigma_{\text{AL}})/\varpi)$ computed strictly from `train` observables (verified in Wave 2 ADR-005).
2. **Mean-Centered Conservation-Law Loss:**
   $$\varepsilon(\tau) = \frac{1}{2}|\dot{\mathbf{r}}_1|^2 - \frac{G\mu_{\text{eff}}}{|\mathbf{r}_1|}, \qquad \mathbf{h}(\tau) = \mathbf{r}_1 \times \dot{\mathbf{r}}_1$$
   $$\mathcal{L}_{\text{cons}} = \frac{1}{N_c}\sum_{m=1}^{N_c}\left[\left(\frac{\varepsilon(\tau_m) - \bar{\varepsilon}}{\max(|\bar{\varepsilon}|, \varepsilon_0)}\right)^2 + \left\|\frac{\mathbf{h}(\tau_m) - \bar{\mathbf{h}}}{\max(\|\bar{\mathbf{h}}\|, h_0)}\right\|_2^2\right]$$
   Note from Wave 2: once ODE compliance reaches $|\Delta\varepsilon/\bar{\varepsilon}| \sim 10^{-2}$, $\lambda_{\text{cons}} = 0.1$ contributes $\sim 10^{-5}$ relative to $\mathcal{L}_{\text{obs}} \sim 1$; Wave 3 must sweep $\lambda_{\text{cons}} \in \{0.1, 1, 10, 100\}$ to properly evaluate H3.
3. **Training Curriculum (Anti-Collapse):**
   - Phase A: Data-only warmup ($\lambda_{\text{phys}} = \lambda_{\text{cons}} = 0$) to establish non-zero orbital amplitude.
   - Phase B: Staged physics ramp (`AdamW` + `CosineAnnealingLR`); delay $\lambda_{\text{cons}}$ until bound orbit is established.
   - Phase C: `L-BFGS` fine-tuning (`float64`, `strong_wolfe`, finite-loss rollback to best `val` state). Wave 2 confirmed `L-BFGS` drives the majority of final ODE and mass convergence.

### 4.5 Uncertainty Quantification (Two-Layer Strategy)
- **PINN Uncertainty (Deep Ensemble):** $K = 5\text{–}10$ independent seeds per target system with noise/bootstrap transit resampling and $M_* \sim \mathcal{N}(\hat{M}_*, \sigma_{M_*}^2)$ propagation.
- **Bayesian Reference Posterior (Classical Space Only):** Run `emcee` (ensemble MCMC) or `dynesty` (nested sampling) on the low-dimensional classical Keplerian + astrometric parameter vector (~7–12 params) to measure true multimodal degeneracy and audit whether the PINN Deep Ensemble is well-calibrated (68% / 95% coverage).

---

## 5. Target Systems, Cohorts, and Evaluation Regimes

### 5.1 Phase 1 Synthetic Testbed (Frozen for Waves 1–3 Continuity)
- `SYN-BH1` (Multi-orbit): $P = 185.6\text{ d}$, $e = 0.45$, $M_* = 0.93\,M_\odot$, $M_{\text{BH}} = 9.6\,M_\odot$, $d = 480\text{ pc}$ ($T/P = 10.82$).
- `SYN-BH2` (Intermediate): $P = 1277.0\text{ d}$, $e = 0.52$, $M_* = 1.07\,M_\odot$, $M_{\text{BH}} = 8.9\,M_\odot$, $d = 1160\text{ pc}$ ($T/P = 1.57$).
- `SYN-BH3` (Partial-arc, high-$e$): $P = 4253.0\text{ d}$, $e = 0.73$, $M_* = 0.76\,M_\odot$, $M_{\text{BH}} = 32.7\,M_\odot$, $d = 590\text{ pc}$ ($T/P = 0.47$). *(Retained at pre-release reference mass for Phase 1 synthetic continuity; Phase 2 uses live DR4 parameters.)*
- **Controlled Partial-Arc Sweep (Wave 3):** Evaluate orbital coverage slices of `25%`, `50%`, `75%`, `100%`, and `150%` under both random-transit and chronological tail holdout.

### 5.2 Phase 2 Gaia DR4 Real-Data Cohorts (`[VERIFY-LIVE]` exact DR4 numbers via `00_dr4_schema_and_fetch.ipynb`)
From `gaiadr4.bh_two_body_orbit` (126 binary rows: 26 Level 1 solid, 29 Level 2 uncertain, 71 Level 3 refuted; excluding 11 isolated microlensing BH candidates):
- **Pilot Benchmark:** **Gaia BH1** ($P \approx 185.4\text{ d}$, $M_{\text{BH}} \approx 8\text{–}9\,M_\odot$ DR4 `[VERIFY-LIVE]`) — end-to-end CCD pipeline validation first.
- **Cohort A — Astrometry-Only Primary (`Orbital` solutions):** Gaia BH1, Gaia BH2 ($P \approx 1276.9\text{ d}$, $M_{\text{BH}} \approx 9\,M_\odot$), Gaia BH3 ($P \approx 4399.6\text{ d}$, revised DR4 $M_{\text{BH}} \approx 31.1\,M_\odot$ `[VERIFY-LIVE]`), plus top Level 1 astrometric DR4 candidates.
- **Cohort B — Combined Astrometry + Spectroscopy (`AstroSpectroSB1`):** Gaia BH15 ($P \approx 2620.7\text{ d}$, $M_{\text{BH}} \approx 37.4\,M_\odot$ `[VERIFY-LIVE]`) and BH1–BH3 joint AL+RV validation (reported separately from Cohort A).
- **Cohort C — Controls & Failure Audit:** Gaia BH4 ($P \approx 1.88\text{ d}$, RV-discovered `SB1` — excluded from astrometric benchmark), selected Level 2 uncertain candidates, and Level 3 refuted / `spurious_signal`-flagged systems as negative controls.

---

## 6. Baselines and Controlled Ablation Matrix

Never claim PINN superiority unless demonstrated under matched precision and optimization; honest regimes where classical Keplerian solvers outperform PINNs are valid scientific findings.

1. **B0 — Published Gaia DR4 Solution** (`bh_two_body_orbit` / `nss_two_body_orbit[_supp]` / `nss_masses[_supp]`).
2. **B1 — Classical Keplerian Optimization & Bayesian Reference:** Multi-start `scipy.optimize.least_squares` (`float64`, TRF) + `emcee`/`dynesty` posterior baseline on identical `train` splits.
3. **B2 — Pure Data-Driven NNs ($\lambda_{\text{phys}} = 0$):** Both `TanhMLP` (`EXP-101`) and `FourierMLP` (`EXP-101B` anti-confounding control).
4. **B3–B6 — PINN Ablations:**
   - Unconfounded spectral-bias control: `Tanh + float64 + L-BFGS` vs. `FourierMLP + float64 + L-BFGS` vs. `SIREN + float64 + L-BFGS`.
   - Conservation-weight sweep: $\lambda_{\text{cons}} \in \{0, 0.1, 1, 10, 100\}$ and separate $\lambda_E$ vs. $\lambda_h$ checks.
   - Physics-weight Pareto sweep: $\lambda_{\text{phys}} \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$.
   - Precision & stiffness check: `float32` vs. `float64` and uniform vs. adaptive periastron collocation on `SYN-BH3` ($e = 0.73$).
   - Stress tests: `0.5x / 1x / 2x / 5x` AL noise, `20% / 50%` transit dropout, outlier contamination (Gaussian NLL vs. Student-$t$), and partial-arc coverage (`25%–150%`).

---

## 7. Evaluation Metrics and Acceptance Gates

| Phase | Metric | Gate / Target Criterion |
| :--- | :--- | :--- |
| **Phase 1 (`SYN-BH1`, Wave 2)** | Relative $M_{\text{BH}}$ error, holdout AL RMS, max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ | `< 5%` mass error, test RMS `< Pure NN` & `<= 1.5x` noise floor, drift `< 1e-2` (**PASSED** in `b138745`) |
| **Phase 1 (Wave 3 Bias Audit)** | 20-seed Classical LSQ mean bias on `SYN-BH1` | Mean mass bias consistent with 0 within $2\sigma/\sqrt{20}$ (verifies zero projection/sign bugs) |
| **Phase 1 (`SYN-BH2`, `SYN-BH3`)** | Random + chronological holdout AL RMS & partial-arc mass variance | Quantify PINN vs. B1/B2 honestly across 25%–150% coverage; check `L_cons` & adaptive collocation |
| **Phase 1 (UQ Calibration)** | 68% / 95% interval coverage (Deep Ensemble vs. `emcee`) | Empirical coverage and interval width benchmarked transparently against classical posterior |
| **Phase 2 (Real DR4 Benchmarks)** | Gaia BH1 (pilot), BH2, BH3, BH15 inferred $M_{\text{BH}} \pm \sigma$ | Consistent within $2\sigma$ combined uncertainty with DR4 solution (AL-only vs. AL+RV separated cleanly) |
| **Phase 2 (Export Contract)** | `web/public/data/black_holes_dr4.json` | Passes Pydantic v2 and Zod validation (`v1.1.0`), zero NaN/Inf, `< 4 MB` gzipped |
| **Phase 3 (Web MVP)** | Interactive 3D scientific explorer | 60 FPS desktop rendering, instant system switching, explicit observed-vs-reconstructed labels |

---

## 8. Execution Roadmap (12-Week Core Sprint)

- **Phase 0 & Phase 1 Wave 1–2 (COMPLETE — `9cfbf36` to `a100546`):** Repo scaffolding, barycentric autograd verification, synthetic testbed (`SYN-BH1/2/3`), `SYN-BH1` classical + NN + PINN benchmarks and publication plots.
- **Phase 1 Wave 3 (Weeks 2–3):** Append Cells 8–10 to `01_phase1_synthetic_pinn.ipynb`: 20-seed LSQ bias check, `Tanh+f64+L-BFGS` control, `SYN-BH2` & `SYN-BH3` (random + chronological splits), partial-arc `25%–150%` sweep, $\lambda_{\text{phys}}/\lambda_{\text{cons}}$ & noise/dropout ablations, Deep Ensemble vs. `emcee` UQ audit, and Pydantic JSON export dry run.
- **Phase 2a — DR4 Schema & Pilot System (Weeks 4–5):** Build `00_dr4_schema_and_fetch.ipynb`; verify live DR4 tables, CCD 10-element arrays, and `int64` timestamps; run full pilot validation on **Gaia BH1** (CCD-level vs. transit normal-point + jitter $s$ + AGIS flag audit).
- **Phase 2b — Full DR4 Cohort & Export (Weeks 6–7):** Build `02_phase2_dr4_train_and_export.ipynb`; run frozen pipeline on Gaia BH2, BH3, BH15, Cohort A/B candidates, and Level 2/3 `spurious_signal` controls; export `web/public/data/black_holes_dr4.json`.
- **Phase 3 — Interactive Web MVP (`web/`, Weeks 8–10):** Build `Gaia Black Hole Research Explorer` (Next.js App Router + React Three Fiber + Tailwind CSS):
  1. *Binary System Explorer (Module B):* 3D luminous-star orbit around barycenter, ensemble uncertainty ribbon, orbital phase slider, toggleable raw AL projections vs. PINN vs. Pure NN ($\lambda=0$) vs. Classical Keplerian fit.
  2. *Inference Dashboard (Module C):* $\mu_{\text{eff}}$, $M_{\text{BH}} \pm \sigma$ posterior, $M_*$ prior, Chandrasekhar ($1.4\,M_\odot$) and TOV ($2.1\text{–}3.0\,M_\odot$) reference thresholds.
  3. *Model Comparison (Module D):* Interactive $\lambda_{\text{phys}}$ sweep, AL residuals vs. epoch, and mean-centered energy/angular-momentum drift charts.
  4. *Data Quality Explorer (Module E):* Per-transit CCD counts, scan angles, `used_by_agis_al`, `multipeak`, `blended`, and `spurious_signal` flags.
- **Phase 4 — Preprint & Archival (Weeks 11–12):** Polish figures (8-figure manuscript plan), complete LaTeX draft (A&A / MNRAS / ApJ format), publish reproducible GitHub release + Zenodo DOI, deploy Vercel web app.

### Post-Core Extensions (Explicitly Deferred Until Phase 1–3 Complete)
- **Extension I — Galactic Dynamics & Natal Kicks (`galpy` + Galactic Potential PINN):** Integrate 6D barycentric phase-space coordinates $(X, Y, Z, V_X, V_Y, V_Z)$ in an axisymmetric Milky Way potential $\Phi_{\text{MW}}$ using `galpy` first as baseline. Enforce only static energy $E$ and axial $L_z$ conservation (never full 3D $\mathbf{L}$). Never zero-fill missing systemic RV; strictly separate natal-kick velocity, binary systemic velocity, and present-day Galactic peculiar velocity. Adds *Module A (3D Milky Way Explorer + time slider)* to `web/` post-MVP.
- **Extension J — Relativistic Lensing Surrogate PINN:** Schwarzschild/Kerr null-geodesic PINN exported to ONNX Runtime Web for real-time black hole shadow rendering driven by Phase 2 $M_{\text{BH}}$ values.

---

## 9. Key Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Partial-arc & $\pm z$ degeneracy (e.g., BH3-like $T/P < 0.5$) | Wide/multimodal $M_{\text{BH}}$ posterior without RV | Benchmark AL-only vs. AL+RV separately; validate uncertainty calibration against `emcee`/`dynesty`; never claim PINN invents missing physical information |
| High-eccentricity periastron stiffness ($e \ge 0.7$, ~41x accel. contrast on BH3) | Energy spikes near periastron or L-BFGS stalls | `float64` ODE, softening $\epsilon$, adaptive collocation refinement near periastron, finite-loss rollback |
| `used_by_agis_al` rejection & `agis_source_excess_noise` inflation on binaries | Loss of periastron epochs or suppressed orbital signal | Never blindly filter `used_by_agis_al == False`; model `centroid_pos_error_al` + learnable jitter $s$ rather than raw single-star excess noise |
| Intra-transit CCD error correlation (up to 10 CCDs / transit) | Overconfident $\chi^2_\nu$ and narrow error bars | Group splits strictly by `transit_id`; compare CCD-level NLL against transit-level weighted normal points |
| Non-zero flux ratio ($\beta > 0$) or `spurious_signal` artifacts | Biased mass or false-positive BH candidates | Explicit $\beta = 0$ assumption; test Level 2/3 & `spurious_signal`-flagged binaries as negative controls |
| Catalog-init confirmation bias | Invalidates "independent reconstruction" claim | Use uninformative mass prior + train-only periodogram for all primary benchmark runs |
