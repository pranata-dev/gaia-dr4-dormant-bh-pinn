# DATA_SCHEMA.md — Gaia DR4 Ingestion and Web Export Contract

This document defines (1) ESA Gaia DR4 archive constraints and verification requirements, (2) internal canonical `.parquet` schemas for `research/`, and (3) the strict JSON contract consumed by the Phase 3 Next.js + React Three Fiber visualizer (`web/public/data/black_holes_dr4.json`).

**Important:** Exact Gaia DR4 table and column identifiers for epoch astrometry, NSS orbital solutions, and `spurious_signal` must be confirmed programmatically against the live ESA Gaia Archive TAP schema using `research/00_inspect_schema.py` before executing production queries. Items marked `[VERIFY-LIVE]` below are expected logical fields, not guaranteed final DR4 column spellings.

---

## 1. ESA Gaia DR4 Archive Constraints

- **Mission Coverage:** 66 months (July 2014 – January 2020), released December 2, 2026.
- **Query Quotas:** Maximum 5 concurrent queries and 50 queued jobs per authenticated user. Always run `Gaia.login()` (credentials via `.env`) and prefer `launch_job_async`.
- **Cross-Matching:** Upload external catalogs (e.g., Gaia BH1/BH2/BH3 literature IDs, archival RV lists) via `upload_resource` and `JOIN` server-side rather than chaining client-side spatial `OR` blocks.
- **DataLink Product Keys:** DR4 replaces legacy product identifiers (`RAW` -> `DATAMODEL_GAIA`, `INDIVIDUAL` -> `DATAMODEL_STANDARD`). Verify exact `retrieval_type` tags for epoch astrometry inside `00_inspect_schema.py`.

### Logical Gaia DR4 Table Mapping

| Role | Expected Table Name / Prefix | Status | Notes |
| :--- | :--- | :--- | :--- |
| Primary Consolidated Catalog | `gaiadr4.gaia_source` | `[VERIFY-LIVE]` | Consolidated astrometry/photometry (~2B high-quality sources) |
| Extended Source Tables | `gaiadr4.all_source_astrometry`, `all_source_photometry`, `all_source_rvs`, `all_source_flags`, `all_source_match` | `[VERIFY-LIVE]` | Full ~2.79B source coverage split by modality |
| Scan-Angle Artifact Diagnostics | `gaiadr4.spurious_signal` | `[VERIFY-LIVE]` | Crucial for rejecting false-positive orbital wobble |
| Orbital / Non-Single Star Solutions | `gaiadr4.nss_*` (or DR4 orbital solution table) | `[VERIFY-LIVE]` | Reference $P, e, i, \omega, \Omega, T_0, a_0$ and mass estimates for benchmark comparison |
| Epoch Astrometry (Time-Series) | DataLink `EPOCH_ASTROMETRY` (`DATAMODEL_STANDARD`) | `[VERIFY-LIVE]` | Irregular 1D along-scan (AL) abscissae, scan angles, uncertainties |
| Epoch RV / RVS Spectra (Optional) | DataLink `EPOCH_RADIAL_VELOCITY` / RVS | `[VERIFY-LIVE]` | Optional constraint to break $\pm z$ degeneracy on partial-arc orbits |

---

## 2. Internal Canonical Schemas (`data/processed/`)

### 2.1 System Metadata Table: `data/processed/systems_meta.parquet`

One row per target binary system (`system_id`).

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `system_id` | `string` | — | Slug identifier (e.g., `gaia-bh1`, `dr4-cand-001`) |
| `source_id` | `int64` | — | Official Gaia DR4 `source_id` (store as string in JSON to avoid JS 53-bit int precision loss) |
| `display_name` | `string` | — | Human-readable label |
| `category` | `string` | — | `benchmark_bh`, `dr4_candidate`, `synthetic`, `control_non_bh` |
| `ra_deg`, `dec_deg` | `float64` | deg | ICRS reference coordinates |
| `parallax_mas` | `float64` | mas | Catalog parallax $\varpi$ |
| `parallax_err_mas` | `float64` | mas | Standard error $\sigma_\varpi$ |
| `distance_pc` | `float64` | pc | Distance estimate (document estimator method: inverse vs. geometric prior) |
| `pmra_mas_yr`, `pmdec_mas_yr` | `float64` | mas/yr | Reference proper motions ($\mu_\alpha^*, \mu_\delta$) |
| `m_star_msun` | `float64` | $M_\odot$ | Primary luminous star mass prior $M_*$ |
| `m_star_err_msun` | `float64` | $M_\odot$ | Uncertainty $\sigma_{M_*}$ |
| `m_star_source` | `string` | — | Literature/catalog reference for $M_*$ |
| `ref_period_days` | `float64` | days | Published/DR4 reference orbital period $P$ (nullable for blind test) |
| `ref_ecc` | `float64` | — | Published/DR4 reference eccentricity $e$ |
| `ref_inc_deg` | `float64` | deg | Published/DR4 reference inclination $i$ |
| `ref_m_bh_msun` | `float64` | $M_\odot$ | Published/DR4 reference companion mass |
| `ref_m_bh_err_msun` | `float64` | $M_\odot$ | Published/DR4 reference companion mass error |
| `has_rv` | `bool` | — | Whether radial velocity epochs are bundled |
| `spurious_flag` | `string` | — | Clean / warning / flagged from `spurious_signal` audit |
| `n_epochs_al` | `int32` | — | Number of valid AL astrometric epochs used |
| `baseline_days` | `float64` | days | $t_{\max} - t_{\min}$ |
| `orbit_coverage_ratio` | `float64` | — | `baseline_days / ref_period_days` (if known) |

### 2.2 Astrometric Epoch Table: `data/processed/epochs_al.parquet`

Long-format table containing every valid astrometric transit for each system.

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `system_id` | `string` | — | Foreign key matching `systems_meta.parquet` |
| `source_id` | `int64` | — | Gaia DR4 `source_id` |
| `epoch_bjd_tcb` | `float64` | days | Observation timestamp in BJD/TCB |
| `t_yr` | `float64` | yr | Relative time from `t_ref` in Julian years (`(epoch - t_ref) / 365.25`) |
| `tau` | `float64` | — | Normalized solver time mapped to `[-1, 1]` |
| `w_al_obs_mas` | `float64` | mas | Observed 1D along-scan position/abscissa relative to reference origin |
| `w_al_err_mas` | `float64` | mas | Formal 1D along-scan uncertainty $\sigma_k$ |
| `scan_angle_rad` | `float64` | rad | Scan position angle $\psi_k$ (East of North) |
| `parallax_factor_al` | `float64` | — | Projected parallax factor along scan direction (or separate `f_alpha`, `f_delta`) |
| `is_outlier_flag` | `bool` | — | Quality/centroid outlier flag (kept for audit, excluded from primary loss) |
| `split_role` | `string` | — | `train`, `val`, or `test` (per-system holdout mask for out-of-sample evaluation) |

### 2.3 Optional Radial Velocity Table: `data/processed/epochs_rv.parquet`

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `system_id` | `string` | — | Foreign key |
| `epoch_bjd_tcb` | `float64` | days | Timestamp in BJD/TCB |
| `t_yr` | `float64` | yr | Relative time in Julian years |
| `rv_kms` | `float64` | km/s | Observed heliocentric/barycentric radial velocity |
| `rv_err_kms` | `float64` | km/s | Formal RV uncertainty |
| `rv_source` | `string` | — | `gaia_dr4_rvs` or external archival survey name |

---

## 3. Coordinate Convention for Frontend Export

- Store `source_id` strictly as a **string** in JSON (JavaScript `Number` loses precision on 64-bit Gaia `source_id` values).
- Orbital trajectory vectors `[x_au, y_au, z_au]` represent the **luminous star position relative to the barycenter** in AU:
  - `+x`: East ($\Delta\alpha^*$)
  - `+y`: North ($\Delta\delta$)
  - `+z`: Away from observer along line of sight
- Note for Three.js / React Three Fiber rendering: Three.js uses a right-handed Y-up viewport. Keep raw astronomical `[x_au, y_au, z_au]` untouched in JSON and apply the visual mapping/scaling transform strictly inside the R3F scene component.

---

## 4. Web JSON Contract (`web/public/data/black_holes_dr4.json`)

Generated by `research/export_to_web.py` (validated with Pydantic) and parsed in Phase 3 with Zod. No `NaN` or `Infinity` values permitted (use `null` for missing optional fields).

```json
{
  "schema_version": "1.0.0",
  "generated_at_utc": "2027-01-15T12:00:00Z",
  "model_commit": "a1b2c3d",
  "data_release": "Gaia DR4",
  "physical_constants": {
    "G_au3_msun_yr2": 39.4784176,
    "chandrasekhar_limit_msun": 1.4,
    "tov_limit_range_msun": [2.1, 3.0]
  },
  "systems": [
    {
      "system_id": "gaia-bh1",
      "source_id": "4373465352415301632",
      "display_name": "Gaia BH1",
      "category": "benchmark_bh",
      "sky_coords": {
        "ra_deg": 262.1712,
        "dec_deg": -0.5811,
        "distance_pc": 480.0,
        "parallax_mas": 2.08,
        "parallax_err_mas": 0.02
      },
      "stellar_primary": {
        "m_star_msun": 0.93,
        "m_star_err_msun": 0.05,
        "source": "El-Badry et al. 2023 (update to DR4 ref)"
      },
      "reference_solution": {
        "m_bh_msun": 9.62,
        "m_bh_err_msun": 0.18,
        "period_days": 185.59,
        "eccentricity": 0.451,
        "inclination_deg": 126.6,
        "source": "Published reference (update to DR4)"
      },
      "metadata": {
        "n_epochs_al": 45,
        "has_rv": true,
        "baseline_days": 2008.0,
        "orbit_coverage_ratio": 10.82,
        "spurious_signal_status": "clean",
        "degeneracy_note": null
      },
      "pinn_inference": {
        "best_lambda_phys": 1.0,
        "best_lambda_cons": 0.1,
        "encoding": "fourier_mlp",
        "ensemble_size": 10,
        "m_bh_mean_msun": 9.55,
        "m_bh_std_msun": 0.24,
        "m_bh_ci90_msun": [9.15, 9.94],
        "mu_eff_msun": 7.93,
        "holdout_al_rms_mas": 0.14,
        "pure_nn_holdout_al_rms_mas": 0.61,
        "reduced_chi2": 1.08,
        "max_rel_energy_drift": 0.0021
      },
      "raw_epochs": [
        {
          "t_days": 0.0,
          "w_al_obs_mas": 0.42,
          "w_al_err_mas": 0.08,
          "scan_angle_rad": 1.24,
          "split_role": "train",
          "pinn_residual_mas": 0.03,
          "pure_nn_residual_mas": 0.01
        }
      ],
      "lambda_sweeps": [
        {
          "lambda_phys": 0.0,
          "label": "Pure Data NN",
          "m_bh_msun": null,
          "holdout_al_rms_mas": 0.61,
          "trajectory_au": [
            { "t_days": 0.0, "x": 1.02, "y": -0.45, "z": 0.21 }
          ]
        },
        {
          "lambda_phys": 1.0,
          "label": "Optimal PINN",
          "m_bh_msun": 9.55,
          "holdout_al_rms_mas": 0.14,
          "trajectory_au": [
            { "t_days": 0.0, "x": 1.01, "y": -0.44, "z": 0.20 }
          ],
          "trajectory_std_au": [
            { "sx": 0.02, "sy": 0.02, "sz": 0.04 }
          ]
        }
      ],
      "diagnostics": {
        "loss_history": {
          "epoch": [1, 100, 200],
          "data_loss": [12.4, 1.3, 1.04],
          "ode_loss": [8.1, 0.05, 0.004],
          "cons_loss": [2.0, 0.02, 0.001]
        },
        "conservation_profile": {
          "t_days": [0.0, 10.0],
          "rel_energy_drift": [0.0, 0.0004],
          "rel_ang_mom_drift": [0.0, 0.0002]
        }
      }
    }
  ]
}
```
*(Numeric example values above are illustrative mock placeholders showing formatting, precision, and field types only; `export_to_web.py` overwrites them strictly with verified DR4 data and trained model outputs.)*

### Downsampling Rule for Web Performance
- Sample `trajectory_au` smoothly at 200–400 points per orbital cycle (capped at ~1,200 points per system for multi-orbit systems like Gaia BH1) so the JSON payload stays lightweight (< 2–4 MB total gzipped) for fast Vercel loads.
- Store `loss_history` sampled logarithmically or every 25–50 epochs (~100 points max per system).
