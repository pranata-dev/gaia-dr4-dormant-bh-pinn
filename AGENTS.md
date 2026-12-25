# AGENTS.md — Operational Guardrails for `gaia-bh-pinn`

This file defines mandatory technical rules, physics invariants, architectural boundaries, and workflow standards for AI coding agents (Google Antigravity IDE / CLI `agy`) operating inside the `pranata-dev/gaia-bh-pinn` monorepo.

**Author / Owner:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Specification Version:** 2.0 (Synchronized post-Wave 2 + Blueprint 1/2 methodological audit)  
**Project Scope:** Per-system barycentric Orbital Dynamics PINN for Gaia DR4 dormant stellar-mass black holes, benchmarked against classical Keplerian/Bayesian solvers and unconstrained neural networks, paired with a Phase 3 interactive 3D web visualizer.

---

## 1. Repository Architecture and Phase Locks

Keep the canonical repository name `gaia-bh-pinn` (do not rename to alternative blueprint slugs).

```text
gaia-bh-pinn/
├── AGENTS.md                           # Mandatory agent guardrails (this file)
├── PRD.md                              # Scientific spec, math model, cohorts, acceptance gates
├── RESEARCH_LOG.md                     # Chronological experiment tracker, ablations, ADRs
├── README.md                           # Public portfolio entry point
├── research/
│   ├── DATA_SCHEMA.md                  # Gaia DR4 CCD/catalog ingestion + Web JSON v1.1 contract
│   ├── notebooks/
│   │   ├── 00_dr4_schema_and_fetch.ipynb        # Live TAP verification, DR4 catalog & DataLink fetch
│   │   ├── 01_phase1_synthetic_pinn.ipynb       # Phase 1: Waves 1-3 (synthetic testbed, baselines, ablations)
│   │   └── 02_phase2_dr4_train_and_export.ipynb # Phase 2: DR4 benchmarks, candidates, UQ, JSON export
│   ├── src/                            # Optional reusable Python modules factored from notebooks
│   └── tests/                          # Unit tests (Kepler solver, autograd, int64 time, JSON schema)
├── data/                               # Gitignored raw, interim, synthetic, processed .parquet/.h5
├── artifacts/                          # Gitignored checkpoints (.pt), scalers, MCMC chains, Optuna DBs
├── figures/                            # Publication-ready PNG (300 DPI) and vector PDF plots
├── docs/                               # Preprint draft (LaTeX/Markdown) and architecture notes
└── web/                                # Phase 3 ONLY: Next.js App Router + React Three Fiber visualizer
    └── public/data/                    # Target destination for black_holes_dr4.json
```

### Hard Phase-Lock Rules
1. Do **not** initialize, scaffold, or modify anything under `web/` until Phase 1 (`01_phase1_synthetic_pinn.ipynb`, Waves 1–3) and the Phase 2 real-data benchmark validation (`Gaia BH1` pilot + `BH2`, `BH3`) pass the acceptance criteria in `PRD.md`.
2. Keep `data/`, `artifacts/`, `.venv/`, API keys, ESA archive credentials, and `.env*` files strictly in `.gitignore`.
3. Never commit raw astronomical catalogs, MCMC chain dumps, or large model weights to Git.
4. Maintain a single source of truth for each notebook: edit `.ipynb` directly (or remove any temporary generator scripts before committing so notebooks and builder scripts never diverge).

---

## 2. Approved Technology Stack

### Research Engine (`research/`)
- **Python:** 3.11+ compatible syntax (local `.venv` may run Python 3.14, but Kaggle/Colab run 3.10–3.12; avoid version-locked syntax or overly tight pins in `requirements.txt`).
- **Core Deep Learning:** PyTorch 2.x (mandatory for second-order automatic differentiation via `torch.autograd.grad(..., create_graph=True)` and `L-BFGS` in `float64`). Do not revert PINN training to Keras/TensorFlow.
- **Scientific & Classical Inference:** NumPy, SciPy (`scipy.optimize.least_squares`), Pandas, PyArrow (`.parquet`), Astropy (`coordinates`, `time`, `units`), Astroquery (`gaia`, `vizier`), Pydantic v2 (JSON contract validation), `pytest`.
- **Bayesian Reference Samplers (Low-Dimensional Classical Parameter Space Only):** `emcee` (ensemble MCMC) and/or `dynesty` (nested sampling for multimodal/partial-arc posteriors), plus `corner` for posterior plots. Never run `emcee`/`dynesty` directly over high-dimensional neural network weights.
- **Galactic Dynamics (Post-Core Extension I Only):** `galpy` (mandatory classical numerical baseline before testing any Galactic Potential PINN).
- **Plotting:** Matplotlib (publication styling; Seaborn optional only when compatible with `ax.grid(False)`).

### Web Visualizer (`web/` — Phase 3 Only)
- Next.js (App Router), React, TypeScript (strict mode), Tailwind CSS, Framer Motion (subtle scientific transitions only).
- Three.js, `@react-three/fiber`, `@react-three/drei`, Zustand.
- Zod (runtime validation of `web/public/data/black_holes_dr4.json` matching `research/DATA_SCHEMA.md`).
- Deployment target: Vercel (static JSON bundle; no heavy backend required for MVP).

---

## 3. Physics, Modeling, and Anti-Leakage Invariants (Do Not Violate)

### 3.1 Paradigm: Per-System Direct-Coordinate Barycentric Inverse PINN
- Every binary system $s$ is optimized **independently** ($\theta_s^* = \arg\min_{\theta_s}\mathcal{L}(\theta_s; \mathcal{D}_s)$). Do not conflate this with cross-system amortized pretraining.
- Synthetic populations are used strictly for controlled validation, ablation sweeps, and freezing hyperparameters **before** evaluating real Gaia DR4 benchmarks (`Gaia BH1`, `BH2`, `BH3`). Never tune hyperparameters iteratively on real benchmark test residuals.
- Canonical v1 architecture is **direct-coordinate PINN** ($\tau \mapsto \hat{\mathbf{r}}_1(\tau)$). Initial state $(\mathbf{r}_{1,0}, \mathbf{v}_{1,0})$ is represented implicitly by the network; do not add redundant free initial-state parameters unless explicitly building a separate residual/integrator ablation.

### 3.2 Exact Barycentric Governing Equation & Photocentre Flux-Ratio Assumption
1. **Barycentric Equation of Motion for the Luminous Star ($\mathbf{r}_1(t)$):**
   $$\frac{d^2\mathbf{r}_1}{dt^2} + \frac{G\,\mu_{\text{eff}}}{\left(|\mathbf{r}_1|^2 + \epsilon^2\right)^{3/2}}\mathbf{r}_1 = \mathbf{0}, \qquad \mu_{\text{eff}} = \frac{M_{\text{BH}}^3}{(M_* + M_{\text{BH}})^2}$$
   - Internal physics solver units: Length in AU, Mass in $M_\odot$, Time in Julian years (`1 yr = 365.25 d`), so $G = 4\pi^2 \approx 39.478417604357\ \text{AU}^3\,M_\odot^{-1}\,\text{yr}^{-2}$.
   - Softening $\epsilon = 10^{-6}\ \text{AU}$ (always log any periastron clamping hits).
   - Never replace $\mathbf{r}_1$ with relative separation $\mathbf{r} = \mathbf{r}_1 - \mathbf{r}_2$, and never leave both $M_*$ and $M_{\text{BH}}$ unconstrained in the ODE.
2. **Photocentre vs. Barycentre ($\beta$ Assumption):**
   - Gaia measures the photocentre $\mathbf{r}_{\text{ph}} = (B - \beta)\mathbf{r}$, where $B = M_2/(M_1 + M_2)$ and flux ratio $\beta = F_2/(F_1 + F_2)$.
   - For dark companions ($\beta \approx 0$), $\mathbf{r}_{\text{ph}} = \mathbf{r}_1$ and $\mu_{\text{eff}} = f_{M,a}$.
   - For luminous non-BH control binaries ($\beta > 0$), $\mathbf{r}_{\text{ph}} = c\,\mathbf{r}_1$ with $c = 1 - \beta/B$, scaling the observed effective mass parameter to $c^3\mu_{\text{eff}}$. Always state $\beta = 0$ explicitly when reporting $M_{\text{BH}}$ estimates.
3. **Mass Recovery & Prior Marginalization:**
   - Astrometry constrains $\mu_{\text{eff}}$; recovering $M_{\text{BH}}$ requires an external primary-star mass prior $P(M_*)$ via the single positive real root of $M_{\text{BH}}^3 - \mu_{\text{eff}}(M_* + M_{\text{BH}})^2 = 0$.
   - Parameterize `log_m_bh` (or `log_mu_eff`) as a learnable `nn.Parameter` initialized from an uninformative prior (e.g., $M_{\text{BH,init}} = 5.0\,M_\odot$), **never** initialized from ground truth or published DR4 black hole catalog solutions during primary independent evaluation.
4. **Coordinate, Along-Scan, and $\pm z$ Symmetry Conventions:**
   - Sky plane: $+x$ East ($\Delta\alpha^* = \Delta\alpha\cos\delta$), $+y$ North ($\Delta\delta$), $+z$ away from observer along line of sight.
   - Angular projection: $\Delta\alpha^*_{\text{orb}}(t) = \varpi x_1(t)$ [mas], $\Delta\delta_{\text{orb}}(t) = \varpi y_1(t)$ [mas].
   - 1D Along-Scan (AL) projection: $w_{\text{AL}}(t) = \Delta\alpha^*(t)\sin\psi(t) + \Delta\delta(t)\cos\psi(t)$, with scan position angle $\psi(t)$ measured East of North (convert Gaia `scan_pos_angle` from degrees to radians).
   - 1D AL astrometry without RV is invariant under $z_1(t) \to -z_1(t)$. Always evaluate synthetic 3D trajectory error as $\min(\text{RMS}(z), \text{RMS}(-z))$ and note the degeneracy explicitly.
   - Never inject RV observations into a model and report the result as "astrometry-only".

### 3.3 Time Normalization, Chain Rule, and Numerical Safeguards
- Map $t \in [t_{\min}, t_{\max}]$ to $\tau = \frac{2(t - t_{\min})}{T} - 1 \in [-1, 1]$ ($T = t_{\max} - t_{\min}$ in Julian years).
- Always apply exact chain-rule factors in autograd:
  $$\frac{d\mathbf{r}_1}{dt} = \frac{2}{T}\frac{d\mathbf{r}_1}{d\tau}, \qquad \frac{d^2\mathbf{r}_1}{dt^2} = \frac{4}{T^2}\frac{d^2\mathbf{r}_1}{d\tau^2}$$
- **Dimensionless ODE Scaling (Verified in Wave 2 ADR-005):** Normalize $\mathcal{L}_{\text{ODE}}$ by measurement-matched acceleration scale $a_0^2$ (e.g., $a_0 = \omega_{\text{est}}^2 \cdot \sigma_r$ derived strictly from `train`-split observables, or documented periastron-aware scaling on high-$e$ orbits) so $\mathcal{L}_{\text{data}}$ and $\mathcal{L}_{\text{ODE}}$ sit in comparable dimensionless units.
- **Mean-Centered Conservation Laws:** Standardize all formulas, logs, and plots to mean-centered specific energy and angular momentum drift:
  $$\frac{|\varepsilon(\tau) - \bar{\varepsilon}|}{\max(|\bar{\varepsilon}|, \varepsilon_0)}, \qquad \frac{\|\mathbf{h}(\tau) - \bar{\mathbf{h}}\|}{\max(\|\bar{\mathbf{h}}\|, h_0)}$$
  with detached train-derived reference scales $(\varepsilon_0, h_0)$ and delayed conservation ramping after Phase A warmup to prevent zero-orbit or zero-energy traps.
- **Precision & Optimizer Discipline:** Use `float64` for ODE residuals and `L-BFGS` fine-tuning (safely guarded with finite-loss rollback to the best `val` state). Do not claim spectral-bias superiority without matching `dtype` and optimizer across control baselines (e.g., include `Tanh + float64 + L-BFGS`).
- **Reduced $\chi^2_\nu$ Definition:** For neural fits, report $\chi^2 / (N_{\text{obs}} - p_{\text{phys}})$ using physical orbital degrees of freedom ($p_{\text{phys}} = 7$ pure orbital; $p_{\text{phys}} = 12$ joint 5-param + orbital) alongside raw $\chi^2 / N_{\text{obs}}$ — never neural parameter count.

### 3.4 Anti-Leakage Rules
- **Per-Transit Splitting:** On real Gaia DR4 CCD-level data, always split `train / val / test` grouped strictly by **`transit_id`**, never by individual CCD rows (up to 10 CCDs per transit share correlated attitude/calibration errors).
- Evaluate both **random transit holdout** (interpolation) and **chronological tail holdout** (extrapolation, mandatory for partial-arc systems like BH3).
- Fit all periodograms, scalers, normalization constants, and early-stopping checkpoints strictly on `train` (and `val` for selection only). Never inspect `test` epochs or ground-truth tables during fitting.

---

## 4. Gaia DR4 Archive, CCD Preprocessing, and Data Safety Rules

1. **Always Verify Live Schema First:** Confirm exact table names, column spellings, units, and DataLink retrieval keys (`EPOCH_ASTROMETRY`, `DATAMODEL_STANDARD`, etc.) against the live ESA Gaia DR4 Archive via `00_dr4_schema_and_fetch.ipynb` before running production ingestion.
2. **ESA Archive Quotas & Authentication:**
   - Authenticate via `Gaia.login()` using `.env` variables (`GAIA_USER`, `GAIA_PASS`).
   - Respect limits: maximum 5 concurrent queries and 50 queued jobs per user; prefer `launch_job_async` and server-side `upload_resource` joins.
   - Use spherical angular separation (`DISTANCE(POINT(...), POINT(...))` or `SkyCoord.separation`), never flat Euclidean approximations.
3. **Catalog Join & Cohort Hygiene:**
   - Never merge `gaiadr4.bh_two_body_orbit` with `gaiadr4.nss_two_body_orbit` (or `_supp`, `nss_masses`, `nss_masses_supp`) on `source_id` alone; always inspect `solution_type`, `special_solution_flag`, `confidence_level`, and supplementary-solution precedence.
   - Keep isolated microlensing BH candidates (11 systems) strictly separated from binary orbital systems (`bh_two_body_orbit`, 126 rows).
   - Separate Cohort A (`Orbital` astrometry-only), Cohort B (`AstroSpectroSB1`), and Cohort C (`SB1` RV-only, e.g., Gaia BH4).
4. **Int64 Nanosecond Timestamp Discipline:**
   - In `gaiadr4.epoch_astrometry`, `obs_time_tcb` and `obs_time_bary_corr` are stored in **nanoseconds** since J2010.0 TCB. Mask nulls first, apply `obs_time_bary_corr` and subtract `t_ref_ns` strictly in `int64` **before** dividing by `8.64e13` (days) or `8.64e13 * 365.25` (Julian years).
5. **AGIS Quality-Flag & Noise Safeguards (Critical):**
   - Do **not** blindly drop transits where `used_by_agis_al == False`; the 5-parameter single-star AGIS solver often flags true high-amplitude binary excursions near periastron as outliers. Audit clean vs. AGIS-rejected transits explicitly.
   - Do **not** blindly add single-star `agis_source_excess_noise` in quadrature to `centroid_pos_error_al` for binary fitting, as it absorbs unmodeled binary orbital wobble. Use `centroid_pos_error_al` plus a learnable jitter parameter $s$ in heteroscedastic Gaussian NLL (and compare CCD-level fits against transit-level weighted normal points to guard against intra-transit CCD error correlation).
   - Keep `multipeak` and `blended` transits categorized into Clean vs. Robustness sensitivity samples rather than silently deleting them.

---

## 5. Compute Environment Strategy

Design all notebooks and modules to run cleanly with automatic device selection (`cuda` > `mps` > `cpu`) and checkpoint caching:
- **Local Dev (Windows ThinkPad T14 Gen 1, Antigravity IDE `agy`):** Schema verification, unit tests, classical LSQ baselines, small-N `float64` PINN + L-BFGS runs (note: for single-system $N \approx 50$ epochs, local CPU can rival or beat GPU due to kernel launch overhead — benchmark before defaulting to GPU), Git commits, and Phase 3 web dev.
- **Kaggle (CPU / T4 x2 / P100):** Batched ADQL/DataLink fetching, multi-seed classical LSQ & `emcee`/`dynesty` runs, synthetic population sweeps.
- **Google Colab Pro (L4 / A100 + High-RAM):** Large multi-seed PINN ensembles, partial-arc coverage sweeps (`25%`–`150%`), adaptive collocation experiments, and full DR4 cohort runs with persistent Google Drive checkpointing.

---

## 6. Coding, Plotting, UI, and Documentation Standards

- **Reproducibility:** Fixed seed helper (`set_seed(42)` across `random`, `numpy`, `torch`), logged Git short SHA, hardware, and `dtype` in `RESEARCH_LOG.md`.
- **Publication Plots (Mandatory):**
  - **Zero interior grid lines** (`ax.grid(False)` explicitly on every axis).
  - White background, enlarged high-contrast serif typography (titles >= 16 pt, labels >= 14 pt, ticks >= 12 pt), generous `hspace`/`wspace`, non-overlapping legends (never allow data lines or reference lines to cut through legend text).
  - Astronomical sky-plane convention: East (`+Delta alpha*`) to the **left**.
  - Export both 300 DPI PNG and vector PDF to `figures/`.
- **Zero Emojis & Zero AI-Slop:** Strictly zero emojis in code, comments, logs, Markdown docs, commit messages, or UI copy. No fabricated metrics, no exaggerated superiority claims over classical solvers, and no neon sci-fi clichés in Phase 3 UI.
- **Scientific Honesty in Web UI (Phase 3):** Clearly distinguish observed 1D AL sky-plane projections from model-reconstructed 3D trajectories ($z_1(t)$ is inferred, not directly observed by Gaia).
- **Atomic Git Commits:** Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `exp:`, `test:`), pushed sequentially to `pranata-dev/gaia-bh-pinn`.

---

## 7. Agent Verification Checklist Before Completing Any Task

- [ ] No hardcoded secrets, usernames, or machine-specific absolute paths in committed files.
- [ ] Physics units, chain-rule scaling, `int64` timestamp math, and `transit_id` split integrity verified.
- [ ] Zero data leakage from `test` epochs, `dense_truth`, or catalog ground truth into fitting/initialization.
- [ ] Every generated Matplotlib figure visually inspected: `ax.grid(False)`, no text collisions, East-left sky plane.
- [ ] Zero emojis across all modified files.
- [ ] `web/` untouched during Phase 0–2.
- [ ] `RESEARCH_LOG.md` updated with exact metrics, commit SHA, and any failure modes discovered.
