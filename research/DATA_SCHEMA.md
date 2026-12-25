# DATA_SCHEMA.md — Gaia DR4 Ingestion, CCD Preprocessing, and Web JSON Contract

**Schema Version:** 1.1.0 (Synchronized with Gaia DR4 catalog/CCD model + Blueprint 1/2 audit)

This document defines:
1. ESA Gaia DR4 archive constraints, catalog tables, and 10-CCD `epoch_astrometry` structure.
2. Internal canonical `.parquet` schemas (`data/processed/` and `data/synthetic/`).
3. The strict JSON contract (`web/public/data/black_holes_dr4.json`) validated by Pydantic v2 (Python) and Zod (TypeScript) for the Phase 3 Next.js + React Three Fiber visualizer.

**Live Verification Rule:** Exact column spellings, data types, and DataLink retrieval keys marked `[VERIFY-LIVE]` must be programmatically verified against the live ESA Gaia DR4 Archive using `research/notebooks/00_dr4_schema_and_fetch.ipynb` before running production ingestion.

---

## 1. ESA Gaia DR4 Archive Constraints and Table Mapping

- **Mission Coverage:** 66 months (July 2014 – January 2020), released December 2, 2026.
- **Query Quotas:** Maximum 5 concurrent queries and 50 queued jobs per authenticated user. Authenticate via `Gaia.login()` (`.env` credentials) and prefer `launch_job_async` + server-side `upload_resource` joins.
- **DataLink Product Keys:** DR4 replaces legacy product identifiers (`RAW` -> `DATAMODEL_GAIA`, `INDIVIDUAL` -> `DATAMODEL_STANDARD`). Retrieve `epoch_astrometry` via DataLink / Massive Data Service (`retrieval_type='EPOCH_ASTROMETRY'` `[VERIFY-LIVE]`), not standard TAP queries.

### 1.1 Gaia DR4 Catalog Mapping

| Role | Table / DataLink Key | Status | Notes & Join Precautions |
| :--- | :--- | :---: | :--- |
| Dedicated BH Binary Catalog | `gaiadr4.bh_two_body_orbit` | `[VERIFY-LIVE]` | 126 binary entries: 26 Level 1 solid (BH1–BH3 + 23 new), 29 Level 2 uncertain, 71 Level 3 refuted. Exclude 11 isolated microlensing BH candidates from binary orbital modeling. |
| Standard NSS Orbital Solutions | `gaiadr4.nss_two_body_orbit` | `[VERIFY-LIVE]` | General astrometric/spectroscopic binaries. Never join on `source_id` alone—check `solution_type` and `special_solution_flag`. |
| Supplementary NSS Orbits | `gaiadr4.nss_two_body_orbit_supp` | `[VERIFY-LIVE]` | Supplementary orbital solutions that can supersede primary rows for specific sources; reconcile systematically rather than blind concatenation. |
| NSS Companion Masses | `gaiadr4.nss_masses`, `gaiadr4.nss_masses_supp` | `[VERIFY-LIVE]` | Derived reference masses for cross-validation. |
| Primary Consolidated Catalog | `gaiadr4.gaia_source` | `[VERIFY-LIVE]` | ~2B high-quality consolidated sources (astrometry, photometry). |
| Extended Modality Tables | `gaiadr4.all_source_astrometry`, `all_source_photometry`, `all_source_rvs`, `all_source_flags`, `all_source_match` | `[VERIFY-LIVE]` | Full ~2.79B source coverage split by modality. |
| Scan-Angle Artifact Audit | `gaiadr4.spurious_signal` | `[VERIFY-LIVE]` | Essential for auditing false-positive orbital wobble and scan-angle harmonics. |
| Epoch Astrometry (CCD-Level) | DataLink `EPOCH_ASTROMETRY` (`DATAMODEL_STANDARD`) | `[VERIFY-LIVE]` | One row per `(source_id, transit_id)` with 10-element CCD arrays (`SM` + `AF1..AF9`). |
| Epoch RV & Photometry (Optional) | DataLink `EPOCH_RADIAL_VELOCITY`, `EPOCH_PHOTOMETRY` | `[VERIFY-LIVE]` | Cohort B RV validation & eclipsing/variability checks. |

### 1.2 Priority Columns in `gaiadr4.bh_two_body_orbit` (`[VERIFY-LIVE]`)
`source_id`, `gaia_black_hole_candidate_id`, `gaia_black_hole_name`, `confidence_level` (1 / 2 / 3), `refute_reason`, `special_solution_flag`, `solution_type` (`Orbital`, `AstroSpectroSB1`, `SB1`), `period`, `eccentricity`, `inclination`, `arg_periastron`, `pos_ascending_node`, `parallax`, `mass_function_astro`.

---

## 2. Gaia DR4 `epoch_astrometry` 10-CCD Structure & Preprocessing Rules

Each row in `gaiadr4.epoch_astrometry` represents one `(source_id, transit_id)` transit, with per-CCD fields stored as 10-element arrays (`SM` and `AF1`–`AF9`; note `AF9` can be null on CCD row 4).

| Field (`[VERIFY-LIVE]`) | Structure | Unit / Type | Preprocessing Rule |
| :--- | :--- | :--- | :--- |
| `source_id` | Scalar | `int64` | Store as `string` in JSON (avoid JS 53-bit precision loss). |
| `transit_id` | Scalar | `int64` | **Mandatory grouping key** for `train/val/test` splitting. |
| `obs_time_tcb` | `Array[10]` | `int64` ns since J2010.0 TCB | Mask nulls first; never cast absolute ns directly to `float64`! |
| `obs_time_bary_corr` | Scalar | `int64` ns | Apply barycentric time correction in `int64` before subtracting `t_ref_ns` and dividing by `8.64e13` (days). |
| `centroid_pos_al` | `Array[10]` | `float64` mas | 1D along-scan centroid abscissa. |
| `centroid_pos_error_al` | `Array[10]` | `float64` mas | Formal AL uncertainty (includes IPD/calibration excess noise). |
| `scan_pos_angle` | `Array[10]` | `float64` deg | Convert to radians (`np.deg2rad`); varies slightly across CCDs. |
| `colour_factor_al` | `Array[10]` | `float64` | Chromatic centroid correction factor; log and verify applicability. |
| `parallax_factor_al` | Scalar | `float64` | Transit-level along-scan parallax factor $\Pi_{\text{AL}}$. |
| `used_by_agis_al` | `Array[10]` | `bool` | **Do NOT blindly filter `False`!** AGIS single-star solver can reject real binary periastron excursions. Keep flag for Clean vs. All sensitivity tests. |
| `multipeak`, `blended` | Scalar | `bool` | Transit-level flags. Route into Clean vs. Robustness samples (test with Student-$t$ likelihood). |
| `agis_source_excess_noise` | Scalar | `float64` mas | **Do NOT blindly add in quadrature** to $\sigma_{\text{centroid,AL}}$ during binary fitting (absorbs binary wobble). Estimate a learnable jitter $s$ instead. |

### Int64 Timestamp Conversion Rule (Mandatory)
```python
# Mask nulls before int64 conversion; preserve nanosecond precision
valid = np.isfinite(obs_time_tcb) & np.isfinite(centroid_pos_al) & (centroid_pos_error_al > 0)
t_ns = np.asarray(obs_time_tcb[valid], dtype=np.int64) + np.int64(obs_time_bary_corr)
t_days = (t_ns - t_ref_ns) / 8.64e13
t_yr = t_days / 365.25
```

### Intra-Transit Correlation Policy
Because ~9–10 CCD observations in one `transit_id` span tens of seconds and share satellite attitude errors, Phase 2 stores **both**:
1. Exploded CCD-level rows (`epochs_al_ccd.parquet`) for CCD-level NLL + learnable jitter $s$.
2. Transit-level inverse-variance weighted normal points (`epochs_al_transit.parquet`) as an independent correlation-free sensitivity check.

---

## 3. Internal Canonical Schemas (`data/synthetic/` and `data/processed/`)

Generated by `research/notebooks/01_phase1_synthetic_pinn.ipynb` (synthetic testbed) and `research/notebooks/00_dr4_schema_and_fetch.ipynb` (live Gaia DR4 ingestion).

### 3.1 System Metadata: `systems_meta.parquet`

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `system_id` | `string` | — | Canonical slug (e.g., `syn-bh1`, `gaia-bh1`, `dr4-cand-001`) |
| `source_id` | `int64` | — | Official Gaia DR4 `source_id` (synthetic sentinel negative or zero) |
| `display_name` | `string` | — | Human-readable label |
| `category` | `string` | — | `synthetic`, `benchmark_bh`, `dr4_candidate`, `control_non_bh` |
| `cohort` | `string` | — | `A_astrometry_only`, `B_astro_spectro`, `C_rv_control` |
| `confidence_level` | `int8` | — | `1` (solid), `2` (uncertain), `3` (refuted), `0` (synthetic) |
| `solution_type` | `string` | — | `Orbital`, `AstroSpectroSB1`, `SB1`, `Synthetic` |
| `special_solution_flag` | `bool` | — | Whether `bh_two_body_orbit` uses a specialized solution |
| `ra_deg`, `dec_deg` | `float64` | deg | ICRS coordinates |
| `parallax_mas`, `parallax_err_mas` | `float64` | mas | Catalog parallax $\varpi$ and formal error $\sigma_\varpi$ |
| `distance_pc`, `distance_method` | `float64`, `string` | pc | Distance estimate & estimator (`geometric_prior` vs `inverse_plx`) |
| `pmra_mas_yr`, `pmdec_mas_yr` | `float64` | mas/yr | Reference proper motions ($\mu_\alpha^*, \mu_\delta$) |
| `m_star_msun`, `m_star_err_msun`, `m_star_source` | `float64`, `float64`, `string` | $M_\odot$ | Primary luminous star mass prior $M_*$, error, and provenance |
| `ref_period_days`, `ref_ecc`, `ref_inc_deg` | `float64` | d, —, deg | Published/DR4 reference elements (post-hoc comparison only) |
| `ref_m_bh_msun`, `ref_m_bh_err_msun`, `ref_mass_func_msun` | `float64` | $M_\odot$ | Reference companion mass, error, and astrometric mass function |
| `has_rv` | `bool` | — | Whether RV epochs exist in `epochs_rv.parquet` |
| `spurious_flag` | `string` | — | `clean`, `warning`, or `flagged` from `spurious_signal` audit |
| `n_transits_al`, `n_ccds_al` | `int32` | — | Counts of unique transits and valid CCD measurements |
| `baseline_days`, `orbit_coverage_ratio` | `float64` | d, — | $t_{\max} - t_{\min}$ and `baseline_days / ref_period_days` |

### 3.2 Astrometric Epochs: `epochs_al_ccd.parquet` (and `epochs_al_transit.parquet` / `data/synthetic/epochs_al.parquet`)

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `system_id` | `string` | — | Foreign key matching `systems_meta.parquet` |
| `source_id` | `int64` | — | Gaia DR4 `source_id` |
| `transit_id` | `int64` | — | Unique transit identifier (grouping key for splits) |
| `ccd_index` | `int8` | — | `0..9` (`SM`, `AF1..AF9`), or `-1` for transit normal point / synthetic |
| `t_ns_rel` | `int64` | ns | Barycentric-corrected relative timestamp $t_{\text{ns}} - t_{\text{ref,ns}}$ |
| `t_yr` | `float64` | yr | Relative Julian years (`t_ns_rel / (8.64e13 * 365.25)`) |
| `tau` | `float64` | — | Normalized solver time mapped to `[-1, 1]` |
| `w_al_obs_mas`, `w_al_err_mas` | `float64` | mas | Observed 1D AL position and formal centroid error $\sigma_k$ |
| `scan_angle_rad` | `float64` | rad | Scan position angle $\psi_k$ (East of North) |
| `parallax_factor_al` | `float64` | — | Along-scan parallax factor $\Pi_{\text{AL}}$ |
| `colour_factor_al` | `float64` | — | Chromatic factor (nullable in synthetic mode) |
| `used_by_agis_al`, `multipeak`, `blended` | `bool` | — | Gaia quality flags (preserved for sensitivity audits) |
| `split_role_random`, `split_role_chrono` | `string` | — | `train`, `val`, or `test` assigned strictly at `transit_id` level |

### 3.3 Optional Radial Velocity Epochs: `epochs_rv.parquet`

`system_id` (`string`), `epoch_bjd_tcb` (`float64`, d), `t_yr` (`float64`, yr), `rv_kms` (`float64`, km/s), `rv_err_kms` (`float64`, km/s), `rv_source` (`string`).

---

## 4. Coordinate Convention for Frontend Export

- Always serialize `source_id` and `transit_id` as **strings** in JSON (JavaScript `Number` loses precision beyond $2^{53} - 1$).
- Trajectory vectors `[x, y, z]` represent the **luminous companion star position relative to the barycenter in AU**: `+x` East ($\Delta\alpha^*$), `+y` North ($\Delta\delta$), `+z` away from observer.
- Keep raw astronomical `[x, y, z]` untouched in JSON; apply Three.js Y-up viewport mapping strictly inside React Three Fiber components.
- UI must label 3D `z` coordinates explicitly as **model-reconstructed** (not directly measured by 1D Gaia astrometry).

---

## 5. Web JSON Contract (`web/public/data/black_holes_dr4.json`, Schema `1.1.0`)

Exported by `research/notebooks/02_phase2_dr4_train_and_export.ipynb`, validated with Pydantic v2 before writing, and parsed with Zod in Phase 3. Strictly zero `NaN` or `Infinity` values (use `null` for missing optional fields). Numeric values below are illustrative schema examples only.

```json
{
  "schema_version": "1.1.0",
  "generated_at_utc": "2027-01-20T12:00:00Z",
  "model_commit": "b138745",
  "data_release": "Gaia DR4",
  "physical_constants": {
    "G_au3_msun_yr2": 39.478417604357,
    "chandrasekhar_limit_msun": 1.4,
    "tov_limit_range_msun": [2.1, 3.0]
  },
  "systems": [
    {
      "system_id": "gaia-bh1",
      "source_id": "4373465352415301632",
      "display_name": "Gaia BH1",
      "category": "benchmark_bh",
      "cohort": "A_astrometry_only",
      "confidence_level": 1,
      "solution_type": "Orbital",
      "special_solution_flag": false,
      "sky_coords": {
        "ra_deg": 262.1712,
        "dec_deg": -0.5811,
        "distance_pc": 480.0,
        "distance_method": "geometric_prior",
        "parallax_mas": 2.08,
        "parallax_err_mas": 0.02
      },
      "stellar_primary": {
        "m_star_msun": 0.93,
        "m_star_err_msun": 0.05,
        "flux_ratio_beta_assumed": 0.0,
        "source": "DR4 / spectroscopic prior"
      },
      "reference_solution": {
        "m_bh_msun": 8.9,
        "m_bh_err_msun": 0.3,
        "period_days": 185.4,
        "eccentricity": 0.45,
        "inclination_deg": 126.6,
        "source": "gaiadr4.bh_two_body_orbit (verify live)"
      },
      "metadata": {
        "n_transits_al": 52,
        "n_ccds_al": 468,
        "has_rv": true,
        "rv_used_in_primary_fit": false,
        "baseline_days": 2008.9,
        "orbit_coverage_ratio": 10.82,
        "spurious_signal_status": "clean",
        "degeneracy_note": "1D AL astrometry without RV is invariant under z -> -z reflection."
      },
      "classical_baseline": {
        "method": "TRF_LSQ_plus_emcee",
        "m_bh_mean_msun": 9.12,
        "m_bh_std_msun": 0.25,
        "holdout_al_rms_mas": 0.052,
        "reduced_chi2": 1.15,
        "dof_mode": "physical_dof"
      },
      "pinn_inference": {
        "encoding": "fourier_mlp",
        "precision": "float64",
        "optimizer": "AdamW+LBFGS",
        "observation_granularity": "ccd_nll_jitter",
        "learned_jitter_s_mas": 0.015,
        "best_lambda_phys": 1.0,
        "best_lambda_cons": 0.0,
        "ensemble_size": 5,
        "m_bh_mean_msun": 9.08,
        "m_bh_std_msun": 0.28,
        "m_bh_ci90_msun": [8.62, 9.54],
        "mu_eff_msun": 7.47,
        "holdout_al_rms_mas": 0.051,
        "pure_nn_holdout_al_rms_mas": 0.548,
        "reduced_chi2": 1.09,
        "dof_mode": "physical_dof",
        "max_rel_energy_drift_mean": 0.0074,
        "max_rel_ang_mom_drift_mean": 0.0092
      },
      "raw_transits": [
        {
          "transit_id": "12345678901234567",
          "t_days": 0.0,
          "w_al_obs_mas": 0.42,
          "w_al_err_mas": 0.07,
          "scan_angle_rad": 1.24,
          "n_ccds_used": 9,
          "used_by_agis_fraction": 1.0,
          "multipeak": false,
          "blended": false,
          "split_role": "train",
          "pinn_residual_mas": 0.03,
          "pure_nn_residual_mas": 0.01
        }
      ],
      "lambda_sweeps": [
        {
          "lambda_phys": 0.0,
          "label": "Pure Data NN (Fourier)",
          "m_bh_msun": null,
          "holdout_al_rms_mas": 0.548,
          "trajectory_au": [
            { "t_days": 0.0, "x": 1.02, "y": -0.45, "z": 0.21 }
          ]
        },
        {
          "lambda_phys": 1.0,
          "label": "Barycentric PINN (Optimal)",
          "m_bh_msun": 9.08,
          "holdout_al_rms_mas": 0.051,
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
          "iter": [1, 150, 800, 1050],
          "data_loss": [180.0, 1.5, 5.2, 0.94],
          "ode_loss": [null, 9500.0, 4.8, 0.06],
          "cons_loss": [null, null, 0.02, 0.0001],
          "m_bh_msun": [5.0, 5.0, 6.1, 9.08]
        },
        "conservation_profile": {
          "tau": [-1.0, 0.0, 1.0],
          "rel_energy_drift_mean": [0.001, 0.004, 0.002],
          "rel_ang_mom_drift_mean": [0.002, 0.005, 0.003]
        }
      }
    }
  ]
}
```

### Downsampling & Payload Budget
- Cap `trajectory_au` at ~300–1,200 points per system (200–400 points/cycle for single-orbit systems; one clean representative cycle + full-baseline residual summary for multi-orbit BH1) so the total bundle stays `< 2–4 MB` gzipped for fast Vercel loads.
- Store transit-level normal points inside `raw_transits` for web rendering while retaining full CCD arrays locally in `data/processed/epochs_al_ccd.parquet`.
