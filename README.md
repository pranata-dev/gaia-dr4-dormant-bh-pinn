# Gaia Data Release 4 Dormant Black Hole PINN

**Physics-Informed Neural Networks for Orbital Reconstruction and Mass Inference of Dormant Black Hole Binaries Using Gaia DR4**

A per-system barycentric PINN research framework benchmarking physics-constrained deep learning against classical Keplerian optimization, Bayesian posterior sampling, and unconstrained neural networks on Gaia DR4 epoch astrometry—paired with an interactive 3D scientific web explorer.

**Author:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Current Status:** Phase 1 — **CLOSED / FROZEN** (Waves 1–3D validated across `SYN-BH1`, `SYN-BH2`, `SYN-BH3`, `25%–150%` partial-arc sweep, noise/dropout/outlier stress tests, Deep Ensemble vs. `emcee` UQ, and Web JSON `v1.1.0`; Phase 2a live Gaia DR4 ingestion next)  
**Deliverables:** Independent astrophysics research preprint (arXiv / Zenodo) and public 3D web visualizer (`Next.js` + `React Three Fiber`)

---

## Scientific Overview

In dormant stellar-mass black hole binaries discovered by Gaia (such as Gaia BH1, BH2, BH3, and newly identified DR4 systems), the black hole emits no light. Instead, Gaia measures the 1D along-scan (`AL`) astrometric wobble of its luminous stellar companion across irregular scanning angles over a 66-month baseline.

Each binary system is solved as an independent **per-system direct-coordinate barycentric inverse problem**. A PyTorch network maps normalized epoch time $\tau \in [-1, 1]$ to the luminous star's 3D barycentric trajectory $\mathbf{r}_1(t)$ while optimizing the effective mass parameter $\mu_{\text{eff}}$ (equivalent to the astrometric mass function $f_{M,a}$ under dark-companion flux ratio $\beta = 0$) directly under Newton–Kepler dynamics:

$$\frac{d^2\mathbf{r}_1}{dt^2} + \frac{G\,\mu_{\text{eff}}}{\left(|\mathbf{r}_1|^2 + \epsilon^2\right)^{3/2}}\mathbf{r}_1 = \mathbf{0}, \qquad \mu_{\text{eff}} = \frac{M_{\text{BH}}^3}{(M_* + M_{\text{BH}})^2}$$

The composite objective couples heteroscedastic or robust 1D along-scan observation likelihood (with learnable excess jitter $s$ or MAD-warmed Huber/Student-$t$ M-estimation) with second-order automatic-differentiation ODE residuals and mean-centered orbital conservation penalties ($\bar{\varepsilon}, \bar{\mathbf{h}}$):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{obs}} + \lambda_{\text{phys}}\,\mathcal{L}_{\text{ODE}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}} + \lambda_{\text{prior}}\,\mathcal{L}_{\text{prior}}$$

Companion mass $M_{\text{BH}}$ is recovered by propagating inferred $\mu_{\text{eff}}$ uncertainty against an external stellar-mass prior $P(M_*)$. Uncertainty quantification pairs stratified Deep Ensembles (with leak-free `train+val` convergence gating) against low-dimensional classical Bayesian reference posteriors (`emcee` with an isotropic $\sin i$ inclination prior).

---

## Phase 1 Benchmark Summary (Waves 2–3D, `SEED = 42`, `float64`)

| System / Regime | Split | Classical LSQ ($M_{\text{BH}}$, Err / Test RMS) | Pure Data NN (Test RMS) | Barycentric PINN ($M_{\text{BH}}$, Err / Test RMS) | PINN 3D RMS ($\pm z$) / Max $\|\Delta\varepsilon/\bar{\varepsilon}\|$ |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `SYN-BH1` ($T/P=10.82$, $e=0.45$, true `9.6`) | Random | `10.099` (`5.19%` / `0.0516 mas`) | `0.5476 mas` (`Fourier`) | `10.046` (`4.65%` / `0.0513 mas`) | `0.0244 AU` / `7.37e-3` |
| `SYN-BH2` ($T/P=1.57$, $e=0.52$, true `8.9`) | Random | `8.942` (`0.47%` / `0.0927 mas`) | `0.4953 mas` | `9.058` (`1.78%` / `0.0945 mas`) | `0.0709 AU` / `7.06e-3` |
| `SYN-BH2` ($T/P=1.57$, $e=0.52$, true `8.9`) | Chronological | `8.772` (`1.44%` / `0.1433 mas`) | `0.8228 mas` | `8.833` (`0.76%` / `0.1424 mas`) | `0.0666 AU` / `3.76e-3` |
| `SYN-BH3` ($T/P=0.47$, $e=0.73$, true `32.7`) | Random | `35.231` (`7.74%` / `0.0603 mas`) | `1.0401 mas` | `32.864` (`0.50%` / `0.0586 mas`) | `0.0191 AU` / `1.76e-3` |
| `SYN-BH3` ($T/P=0.47$, apastron-only) | Chronological | `11.053` (`66.20%` / `5.0504 mas`) | `6.9603 mas` | `6.137` (`81.23%` / `6.5346 mas`) | Non-identifiable without periastron/RV |

Additional Phase 1 validation highlights (`EXP-100-MC20` through `EXP-109`; full tables in [RESEARCH_LOG.md](RESEARCH_LOG.md)):
- **Zero projection bias (`EXP-100-MC20`):** 20-seed LSQ mean on `SYN-BH1` is `9.5677 ± 0.2265 M_sun` (`-0.34%` bias, `z = -0.64`).
- **Periodic inductive bias (`EXP-102B`, `EXP-103-SIREN`):** Under matched `float64 + AdamW + L-BFGS`, both `TanhMLP` (`85.81%` err) and `SIREN` (`55.62%` err) fail on sparse 10.82-cycle astrometry, confirming the requirement for strict integer-harmonic periodicity (`FourierMLP`).
- **Outlier resilience (`EXP-108`):** Under 10% $\pm 5\sigma$ training contamination, MAD-warmed 2-stage `Student-t (nu=4)` recovers the clean-data MLE within `0.04%` (`10.042` vs `10.046 M_sun`, `test RMS = 0.0533 mas`, `z`-RMS `0.0332 AU` vs `0.0700 AU` for Gaussian, `max|dE| = 6.24e-3`).
- **Uncertainty calibration (`EXP-109`):** Stratified `K = 8` Deep Ensembles achieve `8/8` convergence (`0` retries) on both systems, matching `emcee` standard deviation on `SYN-BH1` (`9.967 ± 0.249` vs `10.097 ± 0.245 M_sun`, `1.02x` std ratio; ensemble-mean `test RMS = 0.0510 mas`) and showing mild smoothness-prior narrowing on partial-arc `SYN-BH3` (`32.044 ± 1.180` vs `35.214 ± 1.833 M_sun`, `0.64x` std ratio; ensemble-mean `test RMS = 0.0576 mas`, truth inside 68% and 95% CIs).

---

## Repository Structure

```text
gaia-bh-pinn/
├── AGENTS.md                           # Physics, coding, plotting, and phase-lock guardrails
├── PRD.md                              # Scientific specification, math model, cohorts, gates
├── RESEARCH_LOG.md                     # Chronological experiment metrics, failure modes, ADRs
├── README.md                           # Project overview and quickstart
├── research/
│   ├── DATA_SCHEMA.md                  # Gaia DR4 CCD/catalog schema + Web JSON v1.1 contract
│   ├── notebooks/
│   │   ├── 00_dr4_schema_and_fetch.ipynb        # Phase 2a: Live TAP check & DR4 DataLink fetch
│   │   ├── 01_phase1_synthetic_pinn.ipynb       # Phase 1: Synthetic testbed (Waves 1-3D)
│   │   └── 02_phase2_dr4_train_and_export.ipynb # Phase 2b: DR4 inference, UQ, JSON export
│   ├── src/                            # Reusable modules (refactored as pipeline stabilizes)
│   └── tests/                          # Unit tests (Kepler, autograd, int64 time, JSON schema)
├── data/                               # Local/cached raw & processed datasets (gitignored)
├── artifacts/                          # Model checkpoints & MCMC chains (gitignored)
├── figures/                            # Publication-ready PNG (300 DPI) & vector PDF plots
├── docs/                               # LaTeX preprint draft and technical notes
└── web/                                # Phase 3: Next.js + React Three Fiber 3D visualizer
```

---

## Milestones

- [x] **Phase 0:** Repository scaffolding, specifications (`AGENTS.md`, `PRD.md`, `RESEARCH_LOG.md`, `DATA_SCHEMA.md`), Git + `.gitignore`
- [x] **Phase 1 — Wave 1 (`b0adc07`):** Barycentric physics & autograd verification (`01_phase1_synthetic_pinn.ipynb` Cells 0–3)
- [x] **Phase 1 — Wave 2 (`b138745`, `a100546`):** `SYN-BH1` classical LSQ, Pure NN controls, Fourier PINN, and Phase 1 gate verification (Cells 4–7)
- [x] **Phase 1 — Wave 3D (CLOSED):** Multi-regime `SYN-BH2`/`SYN-BH3` (random + chrono), `25%–150%` partial-arc sweep, `Tanh`/`SIREN` & $\lambda_{\text{cons}}/\lambda_{\text{phys}}$ ablations, noise/dropout/outlier suite, `8/8` Deep Ensemble vs. `emcee` UQ, `fig03`–`fig06`, and validated Web JSON `v1.1.0` dry run (Cells 8–13)
- [ ] **Phase 2a:** Live Gaia DR4 TAP inspection (`00_dr4_schema_and_fetch.ipynb`) + **Gaia BH1** CCD-level pilot validation
- [ ] **Phase 2b:** Gaia BH2, BH3, BH15 & DR4 Cohort A/B/C evaluation (`02_phase2_dr4_train_and_export.ipynb`) + validated `web/public/data/black_holes_dr4.json`
- [ ] **Phase 3:** Interactive 3D Web MVP (`Gaia Black Hole Research Explorer`, Next.js + R3F, Vercel)
- [ ] **Phase 4:** LaTeX preprint, public code/artifact release, and Zenodo DOI archival

### Planned Post-Core Extensions (Out of Scope for Paper #1)
- **Extension I — Galactic Dynamics & Natal Kicks:** 6D Milky Way orbit integration benchmarked first with `galpy`, axisymmetric $(E, L_z)$ Galactic Potential PINN, and 3D Milky Way explorer with time slider.
- **Extension J — Relativistic Lensing Surrogate PINN:** Schwarzschild/Kerr null-geodesic PINN exported to ONNX Runtime Web for interactive shadow visualization driven by Phase 2 $M_{\text{BH}}$ estimates.

---

## Quickstart (Research Environment)

### Windows PowerShell (Local Dev)
```powershell
git clone https://github.com/pranata-dev/gaia-bh-pinn.git
cd gaia-bh-pinn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch numpy scipy pandas pyarrow matplotlib astroquery astropy emcee dynesty corner optuna pydantic pytest python-dotenv jupyter
```

### Linux / Google Colab Pro / Kaggle
```bash
git clone https://github.com/pranata-dev/gaia-bh-pinn.git
cd gaia-bh-pinn
pip install torch numpy scipy pandas pyarrow matplotlib astroquery astropy emcee dynesty corner optuna pydantic pytest python-dotenv
```

### Optional ESA Gaia Archive Credentials (`.env`, gitignored)
```text
GAIA_USER=your_esa_cosmos_username
GAIA_PASS=your_esa_cosmos_password
```

---

## Compute Workflow

| Stage | Platform | Rationale |
| :--- | :--- | :--- |
| Dev, unit tests, single-system `f64` L-BFGS, Phase 3 UI | Local Windows (ThinkPad T14 Gen 1, Antigravity IDE) | Low-overhead CPU runs (`SYN-BH1` PINN finishes in ~67s) and clean frontend dev |
| DR4 TAP/DataLink ingestion, multi-seed LSQ & `emcee`/`dynesty` | Kaggle CPU / Colab CPU | Keeps GPU quota free; caches `.parquet` directly to Drive / Kaggle Dataset |
| Large partial-arc sweeps & multi-seed Deep Ensembles | Kaggle GPU / Google Colab Pro (L4 / A100) | High-throughput sweeps (`1625s` full Wave 3D run) with per-`run_id` caching |

---

## Background and Data Attribution

This project builds on the author's B.S. Physics undergraduate thesis at IPB University (2026), which benchmarked tabular neural networks (Baseline MLP, Pre-Norm ResNet-MLP, Baseline Transformer, and Pre-Norm FT-Transformer) on 1.35M Gaia DR3 stars for stellar evolution classification and mass regression. `gaia-bh-pinn` transitions from catalog-level emulation to physics-constrained inverse modeling of Gaia DR4 time-series astrometry.

- **Data Attribution:** This research makes use of data from the European Space Agency (ESA) mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC).
- **License:** MIT License (code); CC-BY-4.0 (planned for derived figures and catalog artifacts on Zenodo).

---

## Contact

Dzulfiqar Yudha Pranata  
GitHub: `https://github.com/pranata-dev`
