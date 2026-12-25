# AGENTS.md — Operational Guardrails for `gaia-bh-pinn`

This file defines mandatory technical rules, physics invariants, architectural boundaries, and workflow standards for AI coding agents (Google Antigravity IDE / CLI `agy`) operating inside the `pranata-dev/gaia-bh-pinn` monorepo.

Author / Owner: Dzulfiqar Yudha Pranata (`pranata-dev`)  
Project Scope: Independent astrophysics research (Gaia DR4 Orbital Dynamics PINN for dormant stellar-mass black holes) and interactive 3D web visualizer.

---

## 1. Repository Architecture and Phase Locks

```text
gaia-bh-pinn/
├── AGENTS.md                   # This file: mandatory agent guardrails
├── PRD.md                      # Technical specification, math formulation, acceptance criteria
├── RESEARCH_LOG.md             # Chronological experiment tracker and ablation log
├── README.md                   # Public portfolio entry point
├── research/
│   ├── DATA_SCHEMA.md          # Gaia DR4 ingestion contract + web JSON contract
│   ├── notebooks/              # Primary interactive execution (Kaggle/Colab/Local)
│   │   ├── 00_dr4_schema_and_fetch.ipynb      # Live DR4 TAP schema check & ingestion
│   │   ├── 01_phase1_synthetic_pinn.ipynb     # Phase 1 synthetic Kepler testbed & PINN
│   │   └── 02_phase2_dr4_train_and_export.ipynb # Phase 2 DR4 training & web export
│   ├── 00_inspect_schema.py    # Live ESA Gaia DR4 TAP schema inspector (run before ADQL)
│   ├── 01_fetch_dr4.py         # ADQL / DataLink ingestion and server-side cross-matching
│   ├── 02_synthetic_test.py    # Synthetic Kepler orbit verification (BH1/BH2/BH3 regimes)
│   ├── 03_baselines.py         # Pure data NN (lambda=0) + classical orbital fit baselines
│   ├── 04_train_pinn.py        # PyTorch PINN training, ablations, and ensemble UQ
│   ├── 05_evaluate_plots.py    # Publication-grade diagnostics and physics residual plots
│   ├── export_to_web.py        # Generates validated JSON artifacts for Phase 3 frontend
│   └── src/                    # Reusable modules (physics.py, models.py, data_io.py, utils.py)
├── data/                       # Gitignored raw and processed .parquet / .h5 / .npz files
├── artifacts/                  # Gitignored model checkpoints (.pt), scalers, Optuna DBs
├── figures/                    # Final exported publication PNG/PDF plots
├── docs/                       # Draft manuscript (LaTeX/Markdown) and architecture notes
└── web/                        # Phase 3 ONLY: Next.js App Router + R3F 3D visualizer
    └── public/data/            # Target destination for black_holes_dr4.json
```

### Hard Phase-Lock Rules
1. Do not initialize, scaffold, or modify anything under `web/` until Phase 1 (`02_synthetic_test.py`) and Phase 2 benchmark evaluation (`Gaia BH1`, `Gaia BH2`, `Gaia BH3`) pass the acceptance criteria in `PRD.md`.
2. Keep `data/`, `artifacts/`, API keys, ESA archive credentials, and `.env*` files strictly in `.gitignore`.
3. Never commit raw astronomy catalogs or large model weights to Git.

---

## 2. Approved Technology Stack

### Research Engine (`research/`)
- Python 3.11+
- PyTorch 2.x (mandatory for second-order automatic differentiation via `torch.autograd.grad(..., create_graph=True)`). Do not migrate PINN training back to Keras/TensorFlow unless explicitly requested.
- NumPy, SciPy (`scipy.optimize` for classical Kepler/Thiele-Innes baselines), Pandas, PyArrow (`.parquet`), h5py (optional `.h5`).
- Astroquery (`astroquery.gaia`, `astroquery.vizier`), Astropy (`astropy.coordinates`, `astropy.time`, `astropy.units`).
- Optuna (hyperparameter search on subsampled/synthetic sweeps only; avoid brute-force grid searches on full multi-system runs).
- Matplotlib (Seaborn optional only where it does not conflict with plot formatting rules).

### Web Visualizer (`web/` — Phase 3 Only)
- Next.js (App Router), React, TypeScript (strict mode).
- Tailwind CSS, Framer Motion (subtle scientific transitions only).
- Three.js, `@react-three/fiber`, `@react-three/drei`, Zustand.
- Zod (runtime validation of `black_holes_dr4.json` against `research/DATA_SCHEMA.md`).
- Deployment target: Vercel (static JSON bundle; no heavy backend required for Phase 3).

---

## 3. Physics and Mathematical Invariants (Do Not Violate)

Agents must preserve the exact astrophysics formulation below. Do not replace barycentric dynamics with simplified single-body approximations unless explicitly labeled as a toy sanity test.

1. **Barycentric Equation of Motion for the Luminous Star (`r_1(t)`):**
   Gaia observes only the luminous companion star of mass $M_*$ orbiting the center of mass with an unseen compact companion of mass $M_{\text{BH}}$. The exact 3D barycentric ODE is:
   $$\frac{d^2 \mathbf{r}_1}{dt^2} = -\frac{G \, \mu_{\text{eff}}}{|\mathbf{r}_1|^3} \mathbf{r}_1, \qquad \mu_{\text{eff}} = \frac{M_{\text{BH}}^3}{(M_* + M_{\text{BH}})^2}$$
   where $\mu_{\text{eff}}$ equals the astrophysical binary mass function $f(M)$. Never confuse $|\mathbf{r}_1|$ (barycentric star radius) with $|\mathbf{r}| = |\mathbf{r}_1 - \mathbf{r}_2|$ (total binary separation).

2. **Recovering Companion Mass ($M_{\text{BH}}$):**
   Given inferred $\mu_{\text{eff}} > 0$ and external spectroscopic/isochrone primary mass $M_* > 0$, solve the exact cubic equation:
   $$M_{\text{BH}}^3 - \mu_{\text{eff}} M_{\text{BH}}^2 - 2\mu_{\text{eff}} M_* M_{\text{BH}} - \mu_{\text{eff}} M_*^2 = 0$$
   (single positive real root) using differentiable root finding or parameterize `log_M_bh` directly as a learnable `nn.Parameter` and compute $\mu_{\text{eff}}(M_*, M_{\text{BH}})$ analytically inside the loss. The latter is preferred for gradient stability.

3. **Coordinate and Unit Consistency:**
   - Internal physics solver units: Length in AU, Mass in $M_\odot$, Time in Julian years (`yr`, `1 yr = 365.25 days`), so $G = 4\pi^2 \approx 39.4784176\ \text{AU}^3\,M_\odot^{-1}\,\text{yr}^{-2}$.
   - Sky-plane projection: $+x$ East ($\Delta\alpha^* = \Delta\alpha \cos\delta$), $+y$ North ($\Delta\delta$), $+z$ away from observer along the line of sight.
   - Astrometric angular conversion (small-angle): $\Delta\alpha^*_{\text{orb}}(t) = \varpi \cdot x_1(t)$ [mas], $\Delta\delta_{\text{orb}}(t) = \varpi \cdot y_1(t)$ [mas], where $\varpi$ is parallax in mas and $x_1, y_1$ are in AU.
   - Gaia 1D Along-Scan (AL) projection when fitting real epoch AL abscissae:
     $$w_{\text{AL}}(t) = \Delta\alpha^*(t)\sin\psi(t) + \Delta\delta(t)\cos\psi(t)$$
     where $\psi(t)$ is the scan position angle measured East of North.

4. **Time Normalization and Exact Chain Rule:**
   Map observation timestamps $t \in [t_{\min}, t_{\max}]$ to $\tau = \frac{2(t - t_{\min})}{T} - 1 \in [-1, 1]$, where $T = t_{\max} - t_{\min}$. Always apply exact chain-rule factors in autograd:
   $$\frac{d\mathbf{r}_1}{dt} = \frac{2}{T}\frac{d\mathbf{r}_1}{d\tau}, \qquad \frac{d^2\mathbf{r}_1}{dt^2} = \frac{4}{T^2}\frac{d^2\mathbf{r}_1}{d\tau^2}$$

5. **Numerical Safeguards:**
   - Protect denominator singularity: $(|\mathbf{r}_1|^2 + \epsilon^2)^{3/2}$ with $\epsilon \approx 10^{-6}\ \text{AU}$ (or dimensionless scaled equivalent), and log any system approaching periastron clamping.
   - Avoid pure `Tanh` MLPs without periodic encoding for multi-orbit signals (e.g., Gaia BH1 completes ~10.8 orbits across 66 months). Default to Random Fourier Features + SiLU/Tanh or SIREN (`sin` with proper $\omega_0$ initialization).
   - Never fit global scalers, imputers, or hyperparameters using held-out test epochs or test labels.

6. **Anti-Leakage and Pure-Observable Integrity:**
   - Do not repeat the circularity of earlier Gaia DR3 catalog-emulation workflows (do not feed derived Gaia FLAME/GSP-Phot evolutionary targets as inputs to predict derived labels from the same pipeline).
   - Use class-agnostic or strictly train-fold-only imputation and scaling.
   - For real DR4 epoch fits, evaluate out-of-sample forecasting/interpolation via **chronological split** and **leave-k-out epoch masking** per system, not only in-sample residual error.

---

## 4. Gaia DR4 Archive and Data Safety Rules

1. **Never Hallucinate DR4 Table or Column Names:** Gaia DR4 introduced structural changes relative to DR3 (including `all_source_*` tables, `spurious_signal`, and updated DataLink product tags). Always verify exact table and column identifiers against the live ESA Archive using `research/00_inspect_schema.py` before modifying `01_fetch_dr4.py`.
2. **Respect ESA Archive Quotas:**
   - Authenticate via `Gaia.login()` using environment variables (`GAIA_USER`, `GAIA_PASS`) loaded from `.env` (never hardcoded).
   - Stay within ESA Archive limits (at most 5 concurrent queries and 50 queued jobs per user).
   - Prefer server-side table upload cross-matching (`upload_resource` in `launch_job_async`) over client-side `OR` coordinate chains.
   - Use proper spherical separation (`DISTANCE(POINT(...), POINT(...))` in ADQL or `astropy.coordinates.SkyCoord.separation`), never flat Euclidean $\sqrt{\Delta\alpha^2 + \Delta\delta^2}$.
3. **Dust & Distance Discipline:** When using auxiliary photometry or magnitudes for primary-star checks ($M_*$), apply extinction corrections before labeling derived quantities with subscript `0`, and account for parallax uncertainty bias rather than naive `1000 / parallax` on low-S/N sources.

---

## 5. Compute Environment Split

Design scripts to run cleanly with automatic device selection (`cuda` > `mps` > `cpu`) and resumable checkpointing:
- **Local Dev (Windows, Lenovo ThinkPad T14 Gen 1, Antigravity IDE `agy`):** Architecture edits, unit tests, schema inspection, synthetic dry runs, Git commits, Phase 3 web development.
- **Kaggle GPU (T4 x2 / P100) & CPU:** ADQL ingestion jobs, baseline classical fits (`scipy.optimize`), initial synthetic sweeps.
- **Google Colab Pro (L4 / A100 + High-RAM):** Multi-seed PINN ensembles, Fourier/SIREN hyperparameter ablations, batch DR4 candidate inference. Save checkpoints directly to mounted Google Drive or exportable archive.
- **Precision Note:** Use `float64` or mixed careful scaling when computing orbital ODE residuals if `float32` causes stiff-orbit gradient jitter (especially high eccentricity $e > 0.7$, e.g., Gaia BH3-like regimes). Explicitly benchmark `float32` vs `float64` on `02_synthetic_test.py`.

---

## 6. Coding, Plotting, and Documentation Standards

### Python & TypeScript Style
- Fixed random seed helper (`set_seed(42)`) across `random`, `numpy`, and `torch`.
- Modular code: shared physics equations live in `research/src/physics.py`, architectures in `research/src/models.py`; primary interactive execution lives in `research/notebooks/` (`00_dr4_schema_and_fetch.ipynb`, `01_phase1_synthetic_pinn.ipynb`, `02_phase2_dr4_train_and_export.ipynb`), while numbered `.py` scripts orchestrate CLI execution via `argparse` flags rather than hardcoded paths.
- Type hints and concise NumPy-style docstrings on all public functions and classes.
- Unit tests (`pytest` under `research/tests/`) required for coordinate transforms, Kepler solver, chain-rule derivatives, and JSON export schema validation.

### Publication Plot Rules (Mandatory)
- **No interior grid lines** (`ax.grid(False)` explicitly on every axis).
- White publication background, high-contrast enlarged typography (titles >= 16 pt, axis labels >= 14 pt, ticks >= 12 pt, readable legend).
- Save both PNG (`dpi=300`, `bbox_inches='tight'`) and vector PDF for manuscript figures.
- Always show units on axes (AU, mas, $M_\odot$, yr, Gyr, Myr) and mark physical error bars or uncertainty bands clearly.

### Documentation, UI, and Git Rules
- **Strictly zero emojis** anywhere in code comments, logs, commit messages, READMEs, Markdown docs, or UI copy.
- **No AI-slop filler**: avoid generic marketing superlatives, placeholder text, unverified claims, or gratuitous neon sci-fi UI clichés in Phase 3 web design. Favor minimalist scientific aesthetics, clear visual hierarchy, and crisp typography.
- **Atomic Git Commits**: one logical change per commit using Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `exp:`, `test:`), pushed sequentially to `pranata-dev/gaia-bh-pinn`.
- Log every meaningful training run, ablation, and failure mode in `RESEARCH_LOG.md` immediately after completion.

---

## 7. Agent Verification Checklist Before Completing Any Task

- [ ] No hardcoded secrets, usernames, or absolute local machine paths leaking into committed scripts.
- [ ] All numerical units and chain-rule time scaling checked with analytical test case.
- [ ] `pytest` passes for touched modules.
- [ ] Any generated Matplotlib plot has `ax.grid(False)` and enlarged legible fonts.
- [ ] No emojis in any modified file.
- [ ] `web/` untouched during Phase 0–2 tasks.
- [ ] `RESEARCH_LOG.md` updated if an experiment or architectural decision occurred.
