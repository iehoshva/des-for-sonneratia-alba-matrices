# Predictive Thermodynamic Screening of Deep Eutectic Solvents for Sonneratia alba Bioactives

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19659236.svg)](https://doi.org/10.5281/zenodo.19659236)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

Use this Python pipeline to compute infinite-dilution activity coefficients ($\ln \gamma^\infty$), solubility capacities ($C^\infty$), and thermodynamic selectivities ($S^\infty$) for 12 *Sonneratia alba* solutes. The grid spans 31,857 state points: 105 conventional-solvent points (5 solvents across 21 temperatures from 0 to 100 °C in 5 °C steps) and 31,752 binary DES points (8 HBAs, 21 HBDs, 9 molar ratios from 1:5 to 5:1, and 21 temperatures).

Ionic HBAs (`Betaine_Chloride`, `Choline_Chloride`, `N4444Br`, `Sodium_Propionate`) use electroneutral stoichiometric dissociation ($n_{\text{cat}} = n_{\text{an}} = n_{\text{HBA}}$) with solutes at $x_i = 0$. Each worker solves COSMOspace on active solvent segments, subtracts precomputed pure-solute reference potentials, and writes systems in deterministic order across `ProcessPoolExecutor` processes.

**Published winning system (2026 Zenodo dataset):** Sodium propionate:1,3-butanediol (3:1 molar ratio, 60 °C).

## Parameterization Choices

Select a COSMO-RS parameterization with `--parameterization`:

- `24a` (default): Use `openCOSMORS24a()` with ORCA 6.0 `DFT_BP86_def2-TZVPD_SP` `.orcacosmo` files.
- `default_orca`: Use `Parameterization("default_orca")` with `BP86/def2-TZVP` `.orcacosmo` files to reproduce the 2026 paper and Zenodo dataset.

## Data Availability

Download the raw datasets and quantum chemical $\sigma$-profiles under open access on Zenodo:

https://zenodo.org/records/19659236

## Requirements

Install Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Install ORCA 6.0 if you regenerate `.orcacosmo` files.

## Usage

Run the full screening against a directory containing the 58 `.orcacosmo` files:

```bash
python HTS_Screening_Sonneratia_Alba_Matrices.py \
  --cosmo-dir /path/to/orcacosmo \
  --output Coffenova_HTS_Master_Dataset.csv \
  --parameterization 24a
```

Reproduce the 2026 Zenodo parameterization:

```bash
python HTS_Screening_Sonneratia_Alba_Matrices.py \
  --cosmo-dir /path/to/orcacosmo \
  --output Coffenova_HTS_default_orca.csv \
  --parameterization default_orca
```

CLI options:

| Flag | Default | Purpose |
|------|---------|---------|
| `--cosmo-dir` | `.` | Directory containing the `.orcacosmo` files |
| `--output` | `Coffenova_HTS_Master_Dataset.csv` | Destination CSV path |
| `--parameterization` | `24a` | `24a` (`openCOSMORS24a`) or `default_orca` |
| `--target` | `quercetin` | Reference target solute for $S^\infty$ |
| `--workers` | CPU count | Worker process count for `ProcessPoolExecutor` |
| `--hba` | all 8 HBAs | Optional HBA subset for Phase 2 |
| `--hbd` | all 21 HBDs | Optional HBD subset for Phase 2 |
| `--overwrite` | off | Replace an existing CSV |
| `--no-resume` | off | Ignore existing rows and recompute all systems |

Restart an interrupted run to resume at the `(HBA, HBD)` pair boundary. On restart, the pipeline drops any partial pair before recomputing missing systems.

## Output Schema

Phase 1 (conventional solvents, `HBD = None`) and Phase 2 (binary DES) share one 40-column CSV layout:

1. Five state columns: `HBA`, `HBD`, `HBA_Ratio`, `HBD_Ratio`, `Temperature_C`.
2. Twelve activity coefficient columns: `ln_gamma_<solute>`.
3. Twelve capacity columns: `C_inf_<solute>` where $C^\infty_i = \exp(-\ln \gamma^\infty_i)$.
4. Eleven selectivity columns: `S_inf_<solute>_vs_<target>` where $S^\infty_{i/\text{target}} = \exp(\ln \gamma^\infty_i - \ln \gamma^\infty_{\text{target}})$.

## Testing

Run the test suite with `unittest` or `pytest`:

```bash
python -m unittest discover -s tests -v
```

## Citation

Cite the paper if you use this repository or the Zenodo dataset:

> Wyldanta, Y. W., & Oktaviani, P. Y. (2026). *A High-Throughput Quantum Chemical and Open-Source COSMO-RS Appraisal of 144 Deep Eutectic Solvents for the Selective Isolation of Sonneratia alba Bioactives*. Journal of Molecular Liquids.

## License

MIT License. See [LICENSE](LICENSE).
