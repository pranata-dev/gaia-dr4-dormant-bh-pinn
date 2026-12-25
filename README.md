# gaia-bh-pinn

Physics-Informed Neural Networks (PINNs) for reconstructing 3D binary orbits and inferring unseen dormant black hole masses from Gaia DR4 epoch astrometry, paired with an interactive 3D web visualizer.

**Author:** Dzulfiqar Yudha Pranata (`pranata-dev`)  
**Status:** Phase 0 (Repository scaffolding and specification complete; schema verification and synthetic testbed next)  
**Target:** Independent astrophysics research preprint (arXiv / Zenodo) and public web portfolio showcase

---

## Overview

In dormant stellar-mass black hole binaries discovered via astrometry (such as Gaia BH1, BH2, and BH3), the black hole is invisible; its presence is encoded in the periodic wobble of its luminous companion star across irregularly sampled scanning epochs.

This project formulates orbital reconstruction and companion-mass inference as a physics-informed inverse problem. A PyTorch neural network maps normalized observation time $\tau \in [-1, 1]$ to the star's 3D barycentric trajectory $\mathbf{r}_1(t)$ while optimizing a trainable black hole mass parameter $M_{\text{BH}}$ directly under Newton–Kepler gravitational dynamics:

$$\frac{d^2 \mathbf{r}_1}{dt^2} + \frac{G \, \mu_{\text{eff}}}{\left(|\mathbf{r}_1|^2 + \epsilon^2\right)^{3/2}} \mathbf{r}_1 = \mathbf{0}, \qquad \mu_{\text{eff}} = \frac{M_{\text{BH}}^3}{(M_* + M_{\text{BH}})^2}$$

The composite training objective couples uncertainty-weighted astrometric observations (Gaia 1D along-scan abscissae $w_{\text{AL}}$ and optional radial velocities) with second-order automatic-differentiation ODE residuals and orbital conservation-law penalties:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}}\,\mathcal{L}_{\text{ODE}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}$$

All outputs are exported through a validated JSON contract into a Phase 3 interactive 3D explorer built with Next.js and React Three Fiber, allowing visitors to inspect raw Gaia epoch data, PINN-reconstructed orbits, ensemble uncertainty bands, and the effect of $\lambda_{\text{phys}}$ relative to pure data-driven neural networks.

---

## Repository Structure

```text
gaia-bh-pinn/
├── AGENTS.md                   # Coding, physics, plotting, and phase-lock guardrails
├── PRD.md                      # Technical specification, math model, acceptance gates
├── RESEARCH_LOG.md             # Chronological experiment and ablation tracker
├── README.md                   # Project overview and quickstart
├── research/
│   ├── DATA_SCHEMA.md          # Gaia DR4 ingestion notes and web JSON contract
│   ├── notebooks/              # Primary interactive execution (Local / Kaggle / Colab)
│   │   ├── 00_dr4_schema_and_fetch.ipynb      # DR4 TAP schema check & epoch ingestion
│   │   ├── 01_phase1_synthetic_pinn.ipynb     # Phase 1 synthetic testbed & PINN
│   │   └── 02_phase2_dr4_train_and_export.ipynb # Phase 2 DR4 training & JSON export
│   ├── 00_inspect_schema.py    # Live ESA Gaia DR4 TAP schema verification
│   ├── 01_fetch_dr4.py         # Authenticated Gaia DR4 query & DataLink fetcher
│   ├── 02_synthetic_test.py    # Kepler synthetic orbit validation suite
│   ├── 03_baselines.py         # Pure NN (lambda=0) & classical LSQ baselines
│   ├── 04_train_pinn.py        # Ensemble PINN training and ablation sweeps
│   ├── 05_evaluate_plots.py    # Publication-ready residual and diagnostic figures
│   ├── export_to_web.py        # Validated JSON exporter for frontend visualization
│   └── src/                    # Core physics, models, IO, and plotting utilities
├── data/                       # Local/cached raw and processed datasets (gitignored)
├── artifacts/                  # Checkpoints, scalers, Optuna studies (gitignored)
├── figures/                    # Final exported PNG/PDF plots
├── docs/                       # Preprint draft (LaTeX/Markdown)
└── web/                        # Phase 3: Next.js + React Three Fiber visualizer
```

---

## Milestones

- [x] **Phase 0a:** Repository specifications (`AGENTS.md`, `PRD.md`, `RESEARCH_LOG.md`, `DATA_SCHEMA.md`)
- [ ] **Phase 0b:** Live Gaia DR4 TAP schema inspection (`00_inspect_schema.py`)
- [ ] **Phase 1:** Synthetic orbit testbed passing acceptance gates across BH1/BH2/BH3 regimes (`02_synthetic_test.py`, `03_baselines.py`)
- [ ] **Phase 2:** Real Gaia DR4 benchmark validation (BH1, BH2, BH3) and ensemble inference on top DR4 dormant black hole candidates
- [ ] **Phase 3:** Interactive 3D web visualizer deployed on Vercel (`web/`)
- [ ] **Phase 4:** LaTeX preprint draft, reproducible GitHub release, and Zenodo DOI archival

### Planned Post-Release Extensions
- **Extension I (Galactic Potential PINN):** Backward orbit integration in a Milky Way potential $\Phi_{\text{MW}}$ to analyze $|Z_{\max}|$ and natal-kick kinematics.
- **Extension J (Relativistic Surrogate PINN):** Lightweight Schwarzschild/Kerr null-geodesic surrogate exported to ONNX Runtime Web for real-time lensing visualization driven by inferred $M_{\text{BH}}$ values.

---

## Quickstart (Research Environment)

### 1. Clone and Setup (Windows PowerShell)
```powershell
git clone https://github.com/pranata-dev/gaia-bh-pinn.git
cd gaia-bh-pinn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch numpy scipy pandas pyarrow matplotlib astroquery astropy optuna pydantic pytest python-dotenv
```

### 2. Clone and Setup (Linux / Google Colab Pro / Kaggle)
```bash
git clone https://github.com/pranata-dev/gaia-bh-pinn.git
cd gaia-bh-pinn
pip install torch numpy scipy pandas pyarrow matplotlib astroquery astropy optuna pydantic pytest python-dotenv
```

### 3. Optional Gaia Archive Credentials (`.env`, never committed)
```text
GAIA_USER=your_esa_cosmos_username
GAIA_PASS=your_esa_cosmos_password
```

### 4. Planned Execution Order

Primary interactive execution (Local / Kaggle / Google Colab) lives in `research/notebooks/`:
1. `research/notebooks/00_dr4_schema_and_fetch.ipynb` — Live DR4 TAP schema verification and epoch ingestion
2. `research/notebooks/01_phase1_synthetic_pinn.ipynb` — Phase 1 synthetic Kepler testbed, baselines, and PINN validation
3. `research/notebooks/02_phase2_dr4_train_and_export.ipynb` — Phase 2 real DR4 training, ensemble UQ, and web JSON export

Optional script equivalents:
```bash
python research/00_inspect_schema.py          # Verify live DR4 table/column names
python research/02_synthetic_test.py          # Verify PINN vs NN baseline on synthetic data
python research/01_fetch_dr4.py               # Download benchmark + candidate epoch data
python research/03_baselines.py               # Run classical LSQ and lambda=0 NN baselines
python research/04_train_pinn.py              # Train ensemble PINN and ablations
python research/05_evaluate_plots.py          # Generate publication plots
python research/export_to_web.py              # Export validated JSON to web/public/data/
```

---

## Compute Workflow

| Stage | Platform | Purpose |
| :--- | :--- | :--- |
| Development, unit tests, UI | Local (Windows ThinkPad T14 Gen 1, Antigravity IDE) | Code architecture, dry runs, Next.js + R3F frontend |
| ADQL ingestion & classical baselines | Kaggle CPU / Colab CPU | Fast batch extraction and `scipy.optimize` sweeps |
| Ensemble PINNs & `float64` ablations | Google Colab Pro (L4 / A100) or Kaggle GPU | High-throughput autograd sweeps with Drive checkpointing |

---

## Background and Lineage

This work builds on the author's B.S. Physics undergraduate thesis at IPB University (2026), which benchmarked tabular neural networks (Baseline MLP, Pre-Norm ResNet-MLP, Baseline Transformer, and Pre-Norm FT-Transformer) on 1.35M Gaia DR3 stars for stellar evolutionary phase classification and mass regression. `gaia-bh-pinn` transitions away from static catalog emulation toward physics-constrained modeling of raw time-series astrometry from Gaia DR4.

---

## License and Data Attribution

- Source code: MIT License (to be added in repository root).
- Derived figures and catalog artifacts: CC-BY-4.0 (planned upon Zenodo archive).
- Astronomical data attribution: This research makes use of data from the European Space Agency (ESA) mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC).

---

## Contact

Dzulfiqar Yudha Pranata  
GitHub: `https://github.com/pranata-dev`
