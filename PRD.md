# PRD.md — Orbital Dynamics PINN for Gaia DR4 Dormant Black Holes

**Project Name:** `gaia-bh-pinn`  
**Owner / Principal Investigator:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Version:** 1.0 (Phase 1 Core Specification)  
**Target Date:** Q1 2027 (Research Core & Preprint Draft + Interactive Web Visualizer)  
**Primary Deliverables:**
1. Reproducible research repository + arXiv/Zenodo-ready preprint (LaTeX) supporting international MSc/PhD graduate applications.
2. Public interactive 3D scientific web application deployed on Vercel (`Next.js` + `React Three Fiber`).

---

## 1. Executive Summary and Scientific Positioning

Gaia Data Release 4 (DR4, released December 2, 2026) expands astrometric observation coverage to 66 months (July 2014 – January 2020) and unlocks full epoch time-series astrometry for the first time, delivering a substantial leap in dormant stellar-mass black hole discovery.

This project builds directly on the author's prior Gaia DR3 undergraduate thesis (neural network stellar evolution classification and mass/age regression across 1.35M stars), deliberately upgrading from **catalog-level static emulation** (which carried inherent GSP-Phot-to-FLAME circularity) to a **first-principles inverse physics problem**: reconstructing 3D orbital trajectories and inferring unseen compact companion masses directly from noisy, irregularly sampled astrometric epoch time-series using **Physics-Informed Neural Networks (PINNs)**.

---

## 2. Problem Statement and Research Questions

In dormant black hole binaries (such as Gaia BH1, BH2, and BH3), the black hole emits no detectable light; only the astrometric wobble of its luminous stellar companion is observed. Furthermore, Gaia observes along irregular 1D scanning angles with uneven cadence and finite observation baselines. When the orbital period approaches or exceeds the 66-month DR4 baseline (partial-arc orbits), purely data-driven interpolators overfit noise or produce unphysical trajectories, while classical gradient-free orbit searches can be brittle under sparse/noisy data or multimodality.

### Core Research Questions
- **RQ1 (Inverse Parameter Accuracy):** How accurately can a barycentric Newton–Kepler PINN reconstruct the 3D orbital trajectory $\mathbf{r}_1(t)$ and infer the unseen companion mass $M_{\text{BH}}$ across three orbital coverage regimes: multi-orbit (~10+ orbits, BH1-like), intermediate (~1.5 orbits, BH2-like), and partial-arc (<0.5 orbit, BH3-like)?
- **RQ2 (Physics Regularization vs. Pure Data-Driven NN):** How do trajectory interpolation/extrapolation error (out-of-sample epochs), physical conservation drift (specific energy $\varepsilon$ and angular momentum $\mathbf{h}$), and mass bias compare across a pure data-driven NN ($\lambda_{\text{phys}} = 0$), a Newton–Kepler PINN, and a classical nonlinear least-squares / Thiele-Innes orbital fit?
- **RQ3 (Spectral Bias & High-Eccentricity Stability):** To what extent do periodic representations (Random Fourier Features / SIREN) and soft conservation-law penalties improve convergence and prevent gradient pathologies at high orbital eccentricity ($e \ge 0.7$) compared to standard `Tanh` MLPs?
- **RQ4 (Uncertainty Quantification & Candidate Audit):** When applied to selected DR4 dormant black hole candidates with ensemble uncertainty quantification, how consistent are PINN-inferred masses and uncertainties with published DR4 orbital solutions (and where do flagged `spurious_signal` artifacts degrade convergence)?

---

## 3. Exact Mathematical Formulation

### 3.1 Physical Model: Barycentric Two-Body Dynamics
Let $\mathbf{r}_1(t) = (x_1(t), y_1(t), z_1(t))^\top$ denote the 3D position (in AU) of the luminous star (known mass $M_*$ in $M_\odot$ from spectroscopy/isochrone priors) relative to the binary center of mass (barycenter). The exact gravitational equation of motion is:

$$\frac{d^2 \mathbf{r}_1}{dt^2} + \frac{G \, \mu_{\text{eff}}}{\left(|\mathbf{r}_1|^2 + \epsilon^2\right)^{3/2}} \mathbf{r}_1 = \mathbf{0}$$

where $G = 4\pi^2\ \text{AU}^3\,M_\odot^{-1}\,\text{yr}^{-2}$, $\epsilon = 10^{-6}\ \text{AU}$ (numerical softening away from collision), and the effective gravitational mass parameter (identical to the binary mass function) is:

$$\mu_{\text{eff}} = \frac{M_{\text{BH}}^3}{(M_* + M_{\text{BH}})^2}$$

The unseen companion mass $M_{\text{BH}}$ is parameterized directly as a trainable positive variable $M_{\text{BH}} = \exp(\eta)$ (or softplus-bounded within astrophysical range) so gradients flow smoothly into both the ODE residual and conservation terms.

### 3.2 Observation Operator (Astrometric Forward Model)
For real Gaia DR4 1D along-scan (AL) epoch observations at epochs $\{t_k\}_{k=1}^{N_{\text{obs}}}$, the predicted AL abscissa combines standard 5-parameter linear/parallactic astrometry and projected orbital displacement:

$$w_{\text{AL}}^{\text{pred}}(t_k) = \left[\Delta\alpha_0^* + \mu_\alpha^*(t_k - t_{\text{ref}}) + \varpi f_{\alpha,k} + \varpi x_1(t_k)\right]\sin\psi_k + \left[\Delta\delta_0 + \mu_\delta(t_k - t_{\text{ref}}) + \varpi f_{\delta,k} + \varpi y_1(t_k)\right]\cos\psi_k$$

where $\psi_k$ is the scan angle, $(f_{\alpha,k}, f_{\delta,k})$ are parallax factors derived from Earth's barycentric ephemeris, and $\varpi$ is parallax in mas. (In **Phase 1 synthetic tests**, both 2D sky-plane $(\Delta\alpha^*_k, \Delta\delta_k)$ and 1D projected $w_{\text{AL},k}$ observation modes are evaluated.)

*Optional Radial Velocity (RV) Hook:* When independent RVS or archival ground-based RV measurements $v_r(t_j)$ exist (important for breaking the $\pm z$ ascending-node ambiguity and constraining partial-arc orbits like Gaia BH3), include:

$$\mathcal{L}_{\text{RV}} = \frac{1}{N_{\text{RV}}}\sum_{j=1}^{N_{\text{RV}}} \left(\frac{v_{z,\text{pred}}(t_j) + \gamma - v_{r,j}}{\sigma_{v,j}}\right)^2$$

where $v_{z,\text{pred}}(t) = \frac{dz_1}{dt}$ (converted from AU/yr to km/s via $1\ \text{AU/yr} \approx 4.74047\ \text{km/s}$) and $\gamma$ is the systemic velocity.

### 3.3 Composite Physics-Informed Loss Function

$$\mathcal{L}_{\text{total}}(\theta, \eta, \phi_{\text{astro}}) = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}}\,\mathcal{L}_{\text{ODE}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}$$

1. **Uncertainty-Weighted Data Likelihood Loss:**
   $$\mathcal{L}_{\text{data}} = \frac{1}{N_{\text{obs}}}\sum_{k=1}^{N_{\text{obs}}} \left(\frac{w_{\text{AL}}^{\text{pred}}(t_k) - w_{\text{AL},k}^{\text{obs}}}{\sigma_k}\right)^2$$
   (Switchable to Huber loss for heavy-tailed epoch outlier sensitivity ablations.)

2. **Newton–Kepler ODE Collocation Loss** evaluated on $N_c$ dense collocation points $\{\tau_m\}_{m=1}^{N_c} \subset [-1, 1]$ (Latin Hypercube / uniform + adaptive residual-based refinement near high-acceleration periastron segments):
   $$\mathcal{L}_{\text{ODE}} = \frac{1}{N_c}\sum_{m=1}^{N_c} \left\| \frac{4}{T^2}\frac{d^2\mathbf{r}_1}{d\tau^2}(\tau_m) + \frac{G\,\mu_{\text{eff}}}{\left(|\mathbf{r}_1(\tau_m)|^2 + \epsilon^2\right)^{3/2}}\mathbf{r}_1(\tau_m) \right\|_2^2$$
   *(Scaled by characteristic acceleration $a_0^2$ so $\mathcal{L}_{\text{ODE}}$ is dimensionless and balanced across short- and long-period binaries.)*

3. **Orbital Conservation-Law Loss** (specific energy and angular momentum consistency vs. anchor point $\tau_0$, detached or mean-centered to penalize drift without collapsing the orbit to zero):
   $$\varepsilon(\tau) = \frac{1}{2}|\dot{\mathbf{r}}_1|^2 - \frac{G\mu_{\text{eff}}}{|\mathbf{r}_1|}, \qquad \mathbf{h}(\tau) = \mathbf{r}_1 \times \dot{\mathbf{r}}_1$$
   $$\mathcal{L}_{\text{cons}} = \frac{1}{N_c}\sum_{m=1}^{N_c}\left[\left(\frac{\varepsilon(\tau_m) - \bar{\varepsilon}}{\max(|\bar{\varepsilon}|, \varepsilon_0)}\right)^2 + \left\|\frac{\mathbf{h}(\tau_m) - \bar{\mathbf{h}}}{\max(|\bar{\mathbf{h}}|, h_0)}\right\|_2^2\right]$$
   *(Add a trivial-solution guard / orbit-scale sanity check ensuring non-degenerate $\mathbf{h}$ during early warmup.)*

4. **Non-Triviality Note & Training Curriculum:**
   - Warmup Phase A: Fit kinematic + rough periodic amplitude (`data`-dominated) to avoid collapsing $\mathbf{r}_1 \to \mathbf{0}$.
   - Physics Ramp Phase B: Gradually anneal $\lambda_{\text{phys}}$ and $\lambda_{\text{cons}}$ with AdamW + CosineAnnealingLR, followed by optional L-BFGS fine-tuning (critical for stiff high-eccentricity PINN convergence in `float64`).

### 3.4 Uncertainty Quantification (UQ)
- Primary UQ: **Deep Ensemble** (5–10 independently initialized PINNs trained on bootstrap-perturbed epoch weights / Gaussian measurement noise resampling) to produce posterior distributions for $M_{\text{BH}}$, $P$, $e$, $i$, and 3D orbital ribbons.
- Secondary Diagnostic: Include external $M_*$ uncertainty propagation by sampling $M_* \sim \mathcal{N}(\hat{M}_*, \sigma_{M_*}^2)$ across ensemble members.

---

## 4. Target Systems and Evaluation Regimes

### Benchmark Systems (Published Literature Ground Truth)
Approximate literature reference parameters (verify exact updated DR4 parameters directly against the live Gaia DR4 Archive upon ingestion):
1. **Gaia BH1-like (Multi-orbit regime):** $P \approx 185.6\text{ d}$, $e \approx 0.45$, $M_* \approx 0.93\,M_\odot$, $M_{\text{BH}} \approx 9.6\,M_\odot$, $d \approx 480\text{ pc}$ (~10.8 orbits in 66 months).
2. **Gaia BH2-like (Intermediate regime):** $P \approx 1,277\text{ d}$, $e \approx 0.52$, $M_* \approx 1.07\,M_\odot$, $M_{\text{BH}} \approx 8.9\,M_\odot$, $d \approx 1.16\text{ kpc}$ (~1.57 orbits in 66 months).
3. **Gaia BH3-like (Partial-arc regime):** $P \approx 4,253\text{ d}$, $e \approx 0.73$, $M_* \approx 0.76\,M_\odot$, $M_{\text{BH}} \approx 32.7\,M_\odot$, $d \approx 590\text{ pc}$ (~0.47 orbit in 66 months).

### DR4 Candidate Cohort (Phase 2 Expansion)
- Select top 10–25 high-significance dormant black hole candidates (and optionally 3–5 flagged ambiguous / non-BH control binaries or spurious-signal systems for false-positive stress testing) from the official Gaia DR4 catalogs.

---

## 5. Baselines and Ablation Matrix

To maintain publication-grade scientific rigor, every benchmark system must be compared against:
1. **Pure Data-Driven NN Baseline:** Identical architecture with $\lambda_{\text{phys}} = 0, \lambda_{\text{cons}} = 0$ (measures interpolation/extrapolation overfitting).
2. **Classical Nonlinear Orbital Fit Baseline:** `scipy.optimize.least_squares` (or Thiele-Innes / Campbell Keplerian solver) on identical data splits (benchmark runtime, convergence sensitivity to initialization, and parameter accuracy).
3. **PINN Architecture Ablations:**
   - Standard `Tanh` MLP vs. Fourier-Feature MLP vs. SIREN.
   - Without conservation loss ($\lambda_{\text{cons}} = 0$) vs. with conservation loss ($\lambda_{\text{cons}} > 0$).
   - `float32` vs. `float64` precision (especially on BH3-like high-$e$ orbits).
   - Weighting sensitivity sweep: $\lambda_{\text{phys}} \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$ and adaptive loss balancing (e.g., GradNorm / NTK-inspired weighting).
   - Noise & cadence stress tests: 0.5x, 1x, 2x, 5x realistic Gaia AL error; 20% and 50% random epoch dropout.
   - Real DR4 astrometry-only vs. astrometry + RV (where archival RV is available).

---

## 6. Evaluation Metrics and Acceptance Criteria

| Phase | Metric | Target / Gate Criterion |
| :--- | :--- | :--- |
| **Phase 1 (Synthetic BH1-like)** | Relative error on $M_{\text{BH}}$ | $< 5\%$ at realistic Gaia-like AL noise |
| **Phase 1 (Synthetic BH1/BH2)** | Out-of-sample (20% held-out epochs) sky-plane RMS | Strictly lower than pure NN ($\lambda=0$), within $1.5\times$ noise floor |
| **Phase 1 (Physics Fidelity)** | Max fractional energy drift $\|\Delta\varepsilon / \varepsilon_0\|$ | $< 10^{-2}$ (lower with $\lambda_{\text{cons}} > 0$) |
| **Phase 1 (Synthetic BH3-like)** | Partial-arc extrapolation stability | Demonstrate qualitative and quantitative reduction in mass/orbit variance vs. $\lambda=0$ |
| **Phase 2 (Real DR4 Benchmarks)** | Inferred $M_{\text{BH}}$ vs. DR4 reference | Consistent within $2\sigma$ combined uncertainty on Gaia BH1, BH2, and BH3 (document RV-free degeneracy transparently) |
| **Phase 2 (Export Readiness)** | JSON validation | `black_holes_dr4.json` passes Pydantic (Python) and Zod (TS) schema validation with zero NaNs/Infs |
| **Phase 3 (Web Visualizer)** | Interactive performance & UX | Smooth 60 FPS desktop 3D rendering on standard laptop GPU; instant object switching; clear scientific disclaimers distinguishing observed vs. reconstructed values |

---

## 7. Phased Roadmap and Deliverables

### Phase 0 — Repository & Schema Verification (Week 1)
- Create monorepo scaffolding, `.gitignore`, `requirements.txt` / `pyproject.toml`, and `AGENTS.md` / `PRD.md` / `RESEARCH_LOG.md`.
- Build `00_inspect_schema.py` to inspect live Gaia DR4 table and DataLink names.
- Deliverable: Verified DR4 table mapping documented in `research/DATA_SCHEMA.md`.

### Phase 1 — Synthetic Kepler Testbed (Weeks 2–3)
- Implement exact Keplerian forward generator (supporting arbitrary orbital elements, irregular 66-month cadence, realistic scan angles $\psi_k$, 1D AL noise, parallax factors).
- Build `src/physics.py`, `src/models.py`, `02_synthetic_test.py`, `03_baselines.py`, and unit tests.
- Run ablations across BH1-, BH2-, and BH3-like regimes.
- Deliverable: Passed acceptance gates + clean diagnostic plots (no interior grid lines) logged in `RESEARCH_LOG.md`.

### Phase 2 — Gaia DR4 Real Data Pipeline & Candidate Inference (Weeks 4–6)
- Implement `01_fetch_dr4.py` using authenticated `Gaia.login()`, server-side upload cross-matching, and batched DataLink extraction.
- Validate on confirmed benchmarks (Gaia BH1, BH2, BH3), then run ensemble PINN inference on top 10–25 DR4 dormant BH candidates plus control binaries.
- Execute `export_to_web.py` to write validated `web/public/data/black_holes_dr4.json`.
- Deliverable: Processed catalog, ensemble posteriors, publication figures (`05_evaluate_plots.py`).

### Phase 3 — Interactive 3D Web Visualizer (`web/`, Weeks 7–8)
Minimalist, high-contrast scientific web application (no gratuitous neon sci-fi clutter), built with Next.js App Router, TypeScript, Tailwind CSS, and `@react-three/fiber`:
1. **3D Binary Orbit Explorer:** Interactive orbital view of each selected black hole system showing the luminous companion star orbiting the dark barycenter, semi-transparent ensemble uncertainty tube, and toggleable overlay of raw Gaia epoch observations vs. smooth PINN trajectory vs. pure-NN baseline ($\lambda=0$).
2. **Physics & Diagnostic Inspector Panel:** Displays inferred $M_{\text{BH}} \pm \sigma$ vs. DR4 reference, $M_*$, $P$, $e$, $i$, distance, orbital coverage ratio ($T_{\text{obs}} / P$), energy/angular-momentum conservation drift curves, AL residuals vs. time, and loss curves.
3. **Interactive $\lambda_{\text{phys}}$ Comparison Toggle:** Precomputed sweep selector (e.g., $\lambda = 0$, $10^{-2}$, $1.0$) allowing visitors to visually see how physics regularization suppresses unphysical oscillations on sparse epochs.
4. **Catalog Table & Comparison View:** Filterable summary of all evaluated systems comparing mass against the Chandrasekhar (~$1.4\,M_\odot$) and TOV (~$2.1\text{–}3.0\,M_\odot$) compact-object thresholds.

### Phase 4 — Manuscript, Portfolio Packaging & Future Extensions (Weeks 9–10+)
- Write arXiv/Zenodo-ready LaTeX preprint (A&A / ApJ / MNRAS style) + record DOI on Zenodo.
- Clean public README, release demo video/GIF, deploy `web/` on Vercel.
- **Documented Future Extensions (Out of Scope for Phase 1–3):**
  - *Extension I — Galactic Potential PINN:* Integrate 3D positions/proper motions/RVs backward in a Milky Way potential $\Phi_{\text{MW}}$ to infer $|Z_{\max}|$ and natal-kick histories, adding a 3D Milky Way time-slider to `web/`.
  - *Extension J — Relativistic Surrogate PINN:* Train a lightweight Schwarzschild/Kerr null-geodesic PINN exported via ONNX Runtime Web for real-time gravitational lensing visualization parameterized by Phase 2 $M_{\text{BH}}$ values.

---

## 8. Key Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Partial-arc degeneracy on long-period binaries (e.g., BH3-like) | Large $M_{\text{BH}}$ variance without RV data | Document astrometry-only vs. astrometry + RV results separately; apply explicit `M_*` and physically bounded priors; highlight degeneracy in paper & UI |
| High-eccentricity stiffness causing periastron gradient explosion | Training divergence or NaN loss | Use `float64` for ODE loss, softening $\epsilon$, warmup curriculum + L-BFGS finish, and adaptive collocation resampling near rapid velocity changes |
| Gaia DR4 DataLink timeouts or schema mismatches | Blocked ingestion | Run `00_inspect_schema.py` first; cache every fetched batch to `.parquet`; honor 5-concurrent-job cap |
| Spurious astrometric artifacts mimicking orbital wobble | False-positive BH candidates | Cross-check `spurious_signal` flags/tables in DR4 and test explicitly on flagged control binaries |
| Trivial zero-orbit collapse under heavy $\lambda_{\text{phys}}$ | Flat line fit with zero ODE residual | Use Phase A kinematic/data warmup before ramping $\lambda_{\text{phys}}$; normalize $\mathcal{L}_{\text{data}}$ by measurement variance |
| Scope creep into Phase 3 UI or Phase 4 extensions | Delayed core research completion | Enforce hard `AGENTS.md` phase lock on `web/` until Phase 1–2 acceptance criteria are met |
