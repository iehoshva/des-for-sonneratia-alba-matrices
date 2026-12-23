"""High-throughput COSMO-RS screening for Sonneratia alba bioactives in DES."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Sequence

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
import scipy.constants as spcon
from opencosmorspy.cosmors import COSMORS
from opencosmorspy.parameterization import Parameterization, openCOSMORS24a

CONVENTIONAL_SOLVENTS: tuple[str, ...] = (
    "hexane",
    "water",
    "methanol",
    "ethanol",
    "chloroform",
)

HBA_CATALOG: dict[str, dict[str, object]] = {
    "Betaine": {
        "type": "neutral",
        "files": ("betaine_spe.solute.orcacosmo",),
    },
    "Betaine_Chloride": {
        "type": "ionic",
        "files": (
            "betaine_cation_spe.solute.orcacosmo",
            "betaine_anion_spe.solute.orcacosmo",
        ),
    },
    "Choline_Chloride": {
        "type": "ionic",
        "files": (
            "choline_cation_spe.solute.orcacosmo",
            "choline_anion_spe.solute.orcacosmo",
        ),
    },
    "L-proline": {
        "type": "neutral",
        "files": ("proline_spe.solute.orcacosmo",),
    },
    "Menthol": {
        "type": "neutral",
        "files": ("menthol_spe.solute.orcacosmo",),
    },
    "N4444Br": {
        "type": "ionic",
        "files": (
            "n4444_cation_spe.solute.orcacosmo",
            "n4444_anion_spe.solute.orcacosmo",
        ),
    },
    "Sodium_Propionate": {
        "type": "ionic",
        "files": (
            "propionate_cation_spe.solute.orcacosmo",
            "propionate_anion_spe.solute.orcacosmo",
        ),
    },
    "Thymol": {
        "type": "neutral",
        "files": ("thymol_spe.solute.orcacosmo",),
    },
}

HBD_LIST: tuple[str, ...] = (
    "urea",
    "glycerol",
    "ethylene_glycol",
    "12_butanediol",
    "13_butanediol",
    "14_butanediol",
    "16_hexanediol",
    "23_butanediol",
    "malic_acid",
    "malonic_acid",
    "citric_acid",
    "levulinic_acid",
    "lactic_acid",
    "oxalic_acid",
    "fructose",
    "glucose",
    "sucrose",
    "sorbitol",
    "lauric_acid",
    "dodecanol",
    "octanoic_acid",
)

TARGET_SOLUTES: tuple[str, ...] = (
    "b_sitosterol",
    "cellobiose",
    "gallic_acid",
    "glucose",
    "lignin",
    "lupeol",
    "oxalic_acid",
    "palmitic_acid",
    "phytol",
    "quercetin",
    "squalene",
    "sucrose",
)

MOLAR_RATIOS: tuple[tuple[int, int], ...] = (
    (1, 5),
    (1, 4),
    (1, 3),
    (1, 2),
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (5, 1),
)

TEMPERATURE_CELSIUS: tuple[int, ...] = tuple(range(0, 105, 5))
TEMPERATURE_KELVIN: tuple[float, ...] = tuple(t + 273.15 for t in TEMPERATURE_CELSIUS)
PARAMETERIZATION_CHOICES: tuple[str, ...] = ("24a", "default_orca")
KEY_COLUMNS: tuple[str, ...] = (
    "HBA",
    "HBD",
    "HBA_Ratio",
    "HBD_Ratio",
    "Temperature_C",
)
COSMOSPACE_CONV_THRESH: float = 1e-12

_WORKER_MOL_CACHE: dict[tuple[str, ...], object] = {}


def build_csv_columns(target: str = "quercetin") -> list[str]:
    """Return the 40-column schema shared by conventional solvents and DES."""
    if target not in TARGET_SOLUTES:
        raise ValueError(f"Unknown target solute: {target}")
    ln_gamma_cols = [f"ln_gamma_{solute}" for solute in TARGET_SOLUTES]
    capacity_cols = [f"C_inf_{solute}" for solute in TARGET_SOLUTES]
    selectivity_cols = [
        f"S_inf_{solute}_vs_{target}"
        for solute in TARGET_SOLUTES
        if solute != target
    ]
    return list(KEY_COLUMNS) + ln_gamma_cols + capacity_cols + selectivity_cols


def build_parameterization(name: str):
    """Instantiate the chosen openCOSMO-RS parameterization."""
    if name == "24a":
        par = openCOSMORS24a()
    elif name == "default_orca":
        par = Parameterization("default_orca")
    else:
        raise ValueError(f"Unsupported parameterization: {name}")
    par.cosmospace_conv_thresh = COSMOSPACE_CONV_THRESH
    return par


def normalize_mole_fraction(composition: Sequence[float] | np.ndarray) -> np.ndarray:
    """Scale a non-negative 1D composition vector to unit sum in float64."""
    arr = np.asarray(composition, dtype=np.float64).copy()
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Composition must be a non-empty 1D sequence")
    if np.any(arr < 0.0):
        raise ValueError("Composition entries must be non-negative")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Total composition must be positive")
    arr /= total
    max_idx = int(np.argmax(arr))
    arr[max_idx] += 1.0 - float(arr.sum())
    return arr


def safe_exp(value: float) -> float:
    """Evaluate exp(value) in float64 and return inf on overflow."""
    with np.errstate(over="ignore", under="ignore"):
        return float(np.exp(np.float64(value)))


def resolve_cosmo_path(cosmo_dir: Path, filename: str) -> str:
    """Resolve an .orcacosmo file path inside cosmo_dir."""
    path = cosmo_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing COSMO file: {path}")
    return str(path)


def evaluate_active_cosmospace(
    system: COSMORS,
    compositions: Sequence[np.ndarray],
    temperatures_k: Sequence[float],
    active_mol_indices: Sequence[int],
) -> np.ndarray:
    """Solve COSMO-RS across compositions and temperatures on active segments.

    Returns an array of shape (len(compositions), len(temperatures_k), n_mol)
    containing total ln_gamma values relative to the COSMO reference state.
    """
    enth = system.enth
    par = system.par
    segtp = enth.segtp_collection.get_segtps_as_array_dct()
    sigma = segtp["sigma"]
    elmnt_nr = segtp["elmnt_nr"]
    hbd_sw = segtp["hbd_sw"]
    hba_sw = segtp["hba_sw"]

    active_set: set[int] = set()
    for mol_idx in active_mol_indices:
        active_set.update(enth.mol_lst[mol_idx].get_segtp_area_dct().keys())
    active = np.array(sorted(active_set), dtype=np.intp)

    # Misfit and hydrogen-bond geometry terms do not depend on temperature.
    mf_pref = par.mf_alpha * par.a_eff * 0.5
    sigma_mf = sigma[active].reshape(-1, 1) + sigma.reshape(1, -1)
    if par.mf_use_sigma_orth:
        sigma_orth = segtp["sigma_orth"]
        orth_sum = sigma_orth[active].reshape(-1, 1) + sigma_orth.reshape(1, -1)
        a_mf_act = mf_pref * sigma_mf * (sigma_mf + par.mf_f_corr * orth_sum)
    else:
        a_mf_act = mf_pref * sigma_mf * sigma_mf

    seg_hb_pref = np.zeros_like(elmnt_nr, dtype=np.float64)
    hb_elements = set(par.hb_don_elmnt_nr_arr).union(par.hb_acc_elmnt_nr_arr)
    for elem in hb_elements:
        seg_hb_pref[elmnt_nr == elem] = par.hb_pref_arr[elem]

    del_hbd = seg_hb_pref * hbd_sw * (sigma + par.hb_sigma_thresh)
    del_hbd[del_hbd > 0.0] = 0.0
    del_hba = seg_hb_pref * hba_sw * (sigma - par.hb_sigma_thresh)
    del_hba[del_hba < 0.0] = 0.0
    del_hb_act = (
        del_hbd[active].reshape(-1, 1) * del_hba.reshape(1, -1)
        + del_hba[active].reshape(-1, 1) * del_hbd.reshape(1, -1)
    )

    x_active_list = [enth._calculate_X(x)[active] for x in compositions]
    comb_list = [
        np.asarray(system.comb.calculate(x, 298.15)["lng"], dtype=np.float64)
        for x in compositions
    ]
    mol_nseg = [
        (
            np.fromiter(mol.get_segtp_nseg_dct(par.a_eff).keys(), dtype=np.intp),
            np.fromiter(mol.get_segtp_nseg_dct(par.a_eff).values(), dtype=np.float64),
        )
        for mol in enth.mol_lst
    ]

    n_comp = len(compositions)
    n_temp = len(temperatures_k)
    n_mol = len(enth.mol_lst)
    out = np.empty((n_comp, n_temp, n_mol), dtype=np.float64)
    thresh = par.cosmospace_conv_thresh
    max_iter = par.cosmospace_max_iter

    for temp_idx, temp_k in enumerate(temperatures_k):
        temp_val = float(temp_k)
        buff = 1.0 - par.hb_c_T + par.hb_c_T * (298.15 / temp_val)
        hb_c_at_t = par.hb_c * buff if buff > 0.0 else 0.0
        a_int_act = a_mf_act + (hb_c_at_t * par.a_eff) * del_hb_act
        tau_act = np.exp(-a_int_act / (spcon.R * temp_val))
        tau_aa = tau_act[:, active]

        for comp_idx, x_active in enumerate(x_active_list):
            gamma_active = np.ones(active.size, dtype=np.float64)
            converged = False
            for _ in range(max_iter):
                gamma_new = 1.0 / ((x_active * gamma_active) @ tau_aa)
                if np.all(np.abs(gamma_new - gamma_active) / gamma_active < thresh):
                    gamma_active = gamma_new
                    converged = True
                    break
                gamma_active = 0.7 * (gamma_new - gamma_active) + gamma_active
            if not converged:
                raise ValueError("COSMOspace did not converge")

            gamma_all = 1.0 / ((x_active * gamma_active) @ tau_act)
            ln_gamma_all = np.log(gamma_all)
            lng_enth = np.array(
                [float(nseg @ ln_gamma_all[idxs]) for idxs, nseg in mol_nseg],
                dtype=np.float64,
            )
            out[comp_idx, temp_idx] = lng_enth + comb_list[comp_idx]

    return out


def precompute_pure_solute_references(
    cosmo_dir: Path,
    parameterization_name: str = "24a",
    temperatures_k: Sequence[float] = TEMPERATURE_KELVIN,
) -> dict[str, np.ndarray]:
    """Compute pure-component COSMO reference potentials for all solutes."""
    par = build_parameterization(parameterization_name)
    pure_x = [np.array([1.0], dtype=np.float64)]
    references: dict[str, np.ndarray] = {}

    for solute in TARGET_SOLUTES:
        system = COSMORS(par=par)
        system.enth.molecules_cache = _WORKER_MOL_CACHE
        system.add_molecule(
            [resolve_cosmo_path(cosmo_dir, f"{solute}_spe.solute.orcacosmo")]
        )
        lng_grid = evaluate_active_cosmospace(
            system=system,
            compositions=pure_x,
            temperatures_k=temperatures_k,
            active_mol_indices=(0,),
        )
        references[solute] = lng_grid[0, :, 0].copy()

    return references


def build_record(
    hba: str,
    hbd: str,
    hba_ratio: float,
    hbd_ratio: float,
    temp_c: int,
    lng_by_solute: dict[str, float],
    target: str,
) -> dict[str, object]:
    """Assemble one 40-column row with ln_gamma, C_inf, and S_inf values."""
    record: dict[str, object] = {
        "HBA": hba,
        "HBD": hbd,
        "HBA_Ratio": hba_ratio,
        "HBD_Ratio": hbd_ratio,
        "Temperature_C": temp_c,
    }
    for solute in TARGET_SOLUTES:
        lng_val = lng_by_solute[solute]
        record[f"ln_gamma_{solute}"] = lng_val
        record[f"C_inf_{solute}"] = safe_exp(-lng_val)

    lng_target = lng_by_solute[target]
    for solute in TARGET_SOLUTES:
        if solute != target:
            record[f"S_inf_{solute}_vs_{target}"] = safe_exp(
                lng_by_solute[solute] - lng_target
            )

    return record


def build_solvent_system(
    solvent: str,
    cosmo_dir: Path,
    par,
    mol_cache: dict[tuple[str, ...], object] | None = None,
) -> tuple[COSMORS, dict[str, int], int]:
    """Register one conventional solvent and deduplicated target solutes."""
    system = COSMORS(par=par)
    if mol_cache is not None:
        system.enth.molecules_cache = mol_cache
    system.add_molecule(
        [resolve_cosmo_path(cosmo_dir, f"{solvent}_spe.solute.orcacosmo")]
    )
    solute_indices: dict[str, int] = {}
    next_idx = 1
    for solute in TARGET_SOLUTES:
        if solute == solvent:
            solute_indices[solute] = 0
        else:
            system.add_molecule(
                [resolve_cosmo_path(cosmo_dir, f"{solute}_spe.solute.orcacosmo")]
            )
            solute_indices[solute] = next_idx
            next_idx += 1
    return system, solute_indices, next_idx


def build_des_system(
    hba_name: str,
    hbd_name: str,
    cosmo_dir: Path,
    par,
    mol_cache: dict[tuple[str, ...], object] | None = None,
) -> tuple[COSMORS, dict[str, int], int, str]:
    """Register one DES pair and deduplicate HBD overlap with target solutes."""
    hba_props = HBA_CATALOG[hba_name]
    hba_type = str(hba_props["type"])
    hba_files = tuple(hba_props["files"])

    system = COSMORS(par=par)
    if mol_cache is not None:
        system.enth.molecules_cache = mol_cache
    for hba_file in hba_files:
        system.add_molecule([resolve_cosmo_path(cosmo_dir, hba_file)])

    hbd_idx = len(hba_files)
    system.add_molecule(
        [resolve_cosmo_path(cosmo_dir, f"{hbd_name}_spe.solute.orcacosmo")]
    )

    solute_indices: dict[str, int] = {}
    next_idx = hbd_idx + 1
    for solute in TARGET_SOLUTES:
        if solute == hbd_name:
            solute_indices[solute] = hbd_idx
        else:
            system.add_molecule(
                [resolve_cosmo_path(cosmo_dir, f"{solute}_spe.solute.orcacosmo")]
            )
            solute_indices[solute] = next_idx
            next_idx += 1

    return system, solute_indices, next_idx, hba_type


def screen_conventional_solvent(
    solvent: str,
    cosmo_dir: Path,
    parameterization_name: str,
    pure_refs: dict[str, np.ndarray],
    target: str = "quercetin",
    temperatures_c: Sequence[int] = TEMPERATURE_CELSIUS,
) -> list[dict[str, object]]:
    """Evaluate all temperatures for one conventional solvent in one batch."""
    par = build_parameterization(parameterization_name)
    system, solute_indices, n_molecules = build_solvent_system(
        solvent, cosmo_dir, par, mol_cache=_WORKER_MOL_CACHE
    )

    x_total = np.zeros(n_molecules, dtype=np.float64)
    x_total[0] = 1.0
    x_total = normalize_mole_fraction(x_total)
    temperatures_k = [float(temp_c) + 273.15 for temp_c in temperatures_c]

    lng_grid = evaluate_active_cosmospace(
        system=system,
        compositions=[x_total],
        temperatures_k=temperatures_k,
        active_mol_indices=(0,),
    )
    rows: list[dict[str, object]] = []
    for temp_idx, temp_c in enumerate(temperatures_c):
        lng_by_solute = {
            solute: float(
                lng_grid[0, temp_idx, solute_indices[solute]]
                - pure_refs[solute][temp_idx]
            )
            for solute in TARGET_SOLUTES
        }
        rows.append(
            build_record(
                hba=solvent,
                hbd="None",
                hba_ratio=1.0,
                hbd_ratio=0.0,
                temp_c=int(temp_c),
                lng_by_solute=lng_by_solute,
                target=target,
            )
        )
    return rows


def screen_des_pair(
    hba_name: str,
    hbd_name: str,
    cosmo_dir: Path,
    parameterization_name: str,
    pure_refs: dict[str, np.ndarray],
    target: str = "quercetin",
    molar_ratios: Sequence[tuple[int, int]] = MOLAR_RATIOS,
    temperatures_c: Sequence[int] = TEMPERATURE_CELSIUS,
) -> list[dict[str, object]]:
    """Evaluate all ratio and temperature jobs for one DES pair in one batch."""
    par = build_parameterization(parameterization_name)
    system, solute_indices, n_molecules, hba_type = build_des_system(
        hba_name, hbd_name, cosmo_dir, par, mol_cache=_WORKER_MOL_CACHE
    )

    compositions: list[np.ndarray] = []
    for mol_hba, mol_hbd in molar_ratios:
        x_total = np.zeros(n_molecules, dtype=np.float64)
        if hba_type == "ionic":
            x_total[0] = float(mol_hba)
            x_total[1] = float(mol_hba)
            x_total[2] = float(mol_hbd)
        else:
            x_total[0] = float(mol_hba)
            x_total[1] = float(mol_hbd)
        compositions.append(normalize_mole_fraction(x_total))

    active_mol_indices = (0, 1, 2) if hba_type == "ionic" else (0, 1)
    temperatures_k = [float(temp_c) + 273.15 for temp_c in temperatures_c]

    lng_grid = evaluate_active_cosmospace(
        system=system,
        compositions=compositions,
        temperatures_k=temperatures_k,
        active_mol_indices=active_mol_indices,
    )

    rows: list[dict[str, object]] = []
    for ratio_idx, (mol_hba, mol_hbd) in enumerate(molar_ratios):
        for temp_idx, temp_c in enumerate(temperatures_c):
            lng_by_solute = {
                solute: float(
                    lng_grid[ratio_idx, temp_idx, solute_indices[solute]]
                    - pure_refs[solute][temp_idx]
                )
                for solute in TARGET_SOLUTES
            }
            rows.append(
                build_record(
                    hba=hba_name,
                    hbd=hbd_name,
                    hba_ratio=mol_hba,
                    hbd_ratio=mol_hbd,
                    temp_c=int(temp_c),
                    lng_by_solute=lng_by_solute,
                    target=target,
                )
            )
    return rows


def _worker_conventional(
    task: tuple[str, str, str, dict[str, np.ndarray], str],
) -> tuple[str, list[dict[str, object]]]:
    solvent, cosmo_dir_str, parameterization_name, pure_refs, target = task
    rows = screen_conventional_solvent(
        solvent=solvent,
        cosmo_dir=Path(cosmo_dir_str),
        parameterization_name=parameterization_name,
        pure_refs=pure_refs,
        target=target,
    )
    return solvent, rows


def _worker_des(
    task: tuple[str, str, str, str, dict[str, np.ndarray], str],
) -> tuple[str, str, list[dict[str, object]]]:
    hba_name, hbd_name, cosmo_dir_str, parameterization_name, pure_refs, target = task
    rows = screen_des_pair(
        hba_name=hba_name,
        hbd_name=hbd_name,
        cosmo_dir=Path(cosmo_dir_str),
        parameterization_name=parameterization_name,
        pure_refs=pure_refs,
        target=target,
    )
    return hba_name, hbd_name, rows


def write_header(output_path: Path, csv_columns: list[str]) -> None:
    """Write an empty CSV containing the 40-column header."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=csv_columns).to_csv(output_path, index=False)


def append_rows(
    output_path: Path,
    rows: list[dict[str, object]],
    csv_columns: list[str],
) -> None:
    """Append ordered rows to output_path without a header."""
    if not rows:
        return
    pd.DataFrame(rows, columns=csv_columns).to_csv(
        output_path, mode="a", header=False, index=False
    )


def prepare_output_and_resume(
    output_path: Path,
    csv_columns: list[str],
    overwrite: bool = False,
    no_resume: bool = False,
    expected_phase1_rows: int = len(TEMPERATURE_CELSIUS),
    expected_phase2_rows: int = len(MOLAR_RATIOS) * len(TEMPERATURE_CELSIUS),
) -> set[tuple[str, str]]:
    """Inspect an existing CSV, drop partial pairs, and return completed keys."""
    if (
        overwrite
        or no_resume
        or not output_path.is_file()
        or output_path.stat().st_size == 0
    ):
        write_header(output_path, csv_columns)
        return set()

    existing_df = pd.read_csv(output_path, keep_default_na=False)
    if list(existing_df.columns) != csv_columns:
        raise ValueError(
            f"Existing CSV columns in {output_path} do not match expected schema. "
            "Pass --overwrite to regenerate the file."
        )
    if existing_df.empty:
        return set()

    completed_pairs: set[tuple[str, str]] = set()
    keep_mask = np.zeros(len(existing_df), dtype=bool)
    has_incomplete = False

    grouped = existing_df.groupby(["HBA", "HBD"], sort=False)
    for (hba, hbd), group in grouped:
        hba_str = str(hba)
        hbd_str = str(hbd)
        expected_rows = (
            expected_phase1_rows if hbd_str == "None" else expected_phase2_rows
        )
        has_empty_cells = bool((group.astype(str) == "").any().any())
        unique_keys = len(group.drop_duplicates(subset=list(KEY_COLUMNS)))
        if (
            not has_empty_cells
            and len(group) == expected_rows
            and unique_keys == expected_rows
        ):
            completed_pairs.add((hba_str, hbd_str))
            keep_mask[group.index.to_numpy()] = True
        else:
            has_incomplete = True

    if has_incomplete:
        cleaned_df = existing_df.loc[keep_mask, csv_columns]
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        cleaned_df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, output_path)

    return completed_pairs


def run_screening(
    cosmo_dir: Path,
    output_path: Path,
    parameterization_name: str = "24a",
    target: str = "quercetin",
    workers: int | None = None,
    overwrite: bool = False,
    no_resume: bool = False,
    hba_filter: Sequence[str] | None = None,
    hbd_filter: Sequence[str] | None = None,
) -> Path:
    """Execute Phase 1 and Phase 2 screening and write results to output_path."""
    selected_hbas = list(hba_filter) if hba_filter else list(HBA_CATALOG.keys())
    selected_hbds = list(hbd_filter) if hbd_filter else list(HBD_LIST)

    for hba_name in selected_hbas:
        if hba_name not in HBA_CATALOG:
            raise ValueError(f"Unknown HBA: {hba_name}")
    for hbd_name in selected_hbds:
        if hbd_name not in HBD_LIST:
            raise ValueError(f"Unknown HBD: {hbd_name}")

    csv_columns = build_csv_columns(target)
    completed_pairs = prepare_output_and_resume(
        output_path=output_path,
        csv_columns=csv_columns,
        overwrite=overwrite,
        no_resume=no_resume,
    )

    pending_solvents = [
        solvent
        for solvent in CONVENTIONAL_SOLVENTS
        if (solvent, "None") not in completed_pairs
    ]
    pending_des = [
        (hba_name, hbd_name)
        for hba_name in selected_hbas
        for hbd_name in selected_hbds
        if (hba_name, hbd_name) not in completed_pairs
    ]

    if not pending_solvents and not pending_des:
        print(f"[DONE] All requested systems exist in {output_path}.")
        return output_path

    worker_count = max(1, workers if workers is not None else (os.cpu_count() or 1))
    print(
        f"[START] parameterization={parameterization_name} target={target} "
        f"workers={worker_count} pending_solvents={len(pending_solvents)} "
        f"pending_des={len(pending_des)}"
    )

    pure_refs = precompute_pure_solute_references(
        cosmo_dir=cosmo_dir,
        parameterization_name=parameterization_name,
    )

    cosmo_dir_str = str(cosmo_dir)
    if worker_count == 1:
        for solvent in pending_solvents:
            rows = screen_conventional_solvent(
                solvent=solvent,
                cosmo_dir=cosmo_dir,
                parameterization_name=parameterization_name,
                pure_refs=pure_refs,
                target=target,
            )
            append_rows(output_path, rows, csv_columns)
            print(f"[PHASE 1] {solvent}: wrote {len(rows)} rows.")

        for idx, (hba_name, hbd_name) in enumerate(pending_des, start=1):
            rows = screen_des_pair(
                hba_name=hba_name,
                hbd_name=hbd_name,
                cosmo_dir=cosmo_dir,
                parameterization_name=parameterization_name,
                pure_refs=pure_refs,
                target=target,
            )
            append_rows(output_path, rows, csv_columns)
            print(
                f"[PHASE 2] [{idx}/{len(pending_des)}] {hba_name} + {hbd_name}: "
                f"wrote {len(rows)} rows."
            )
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            solvent_futures = [
                executor.submit(
                    _worker_conventional,
                    (solvent, cosmo_dir_str, parameterization_name, pure_refs, target),
                )
                for solvent in pending_solvents
            ]
            des_futures = [
                executor.submit(
                    _worker_des,
                    (
                        hba_name,
                        hbd_name,
                        cosmo_dir_str,
                        parameterization_name,
                        pure_refs,
                        target,
                    ),
                )
                for hba_name, hbd_name in pending_des
            ]

            for future in solvent_futures:
                solvent, rows = future.result()
                append_rows(output_path, rows, csv_columns)
                print(f"[PHASE 1] {solvent}: wrote {len(rows)} rows.")

            for idx, future in enumerate(des_futures, start=1):
                hba_name, hbd_name, rows = future.result()
                append_rows(output_path, rows, csv_columns)
                print(
                    f"[PHASE 2] [{idx}/{len(pending_des)}] {hba_name} + {hbd_name}: "
                    f"wrote {len(rows)} rows."
                )

    print(f"[DONE] Saved screening dataset to {output_path}.")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the screening pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Run openCOSMO-RS high-throughput screening for Sonneratia alba "
            "bioactives in conventional solvents and binary DES."
        )
    )
    parser.add_argument(
        "--cosmo-dir",
        type=Path,
        default=Path("."),
        help="Directory holding the 58 .orcacosmo files (default: .).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Coffenova_HTS_Master_Dataset.csv"),
        help="Output CSV path (default: Coffenova_HTS_Master_Dataset.csv).",
    )
    parser.add_argument(
        "--parameterization",
        choices=PARAMETERIZATION_CHOICES,
        default="24a",
        help=(
            "COSMO-RS parameterization: 24a (openCOSMORS24a for BP86/def2-TZVPD, "
            "default) or default_orca (BP86/def2-TZVP for the 2026 Zenodo dataset)."
        ),
    )
    parser.add_argument(
        "--target",
        choices=TARGET_SOLUTES,
        default="quercetin",
        help="Reference target solute for selectivity S_inf (default: quercetin).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker process count (default: detected CPU count).",
    )
    parser.add_argument(
        "--hba",
        nargs="+",
        choices=tuple(HBA_CATALOG.keys()),
        default=None,
        help="Optional HBA subset to screen in Phase 2.",
    )
    parser.add_argument(
        "--hbd",
        nargs="+",
        choices=HBD_LIST,
        default=None,
        help="Optional HBD subset to screen in Phase 2.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output CSV.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore prior output rows and recompute all systems.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    run_screening(
        cosmo_dir=args.cosmo_dir,
        output_path=args.output,
        parameterization_name=args.parameterization,
        target=args.target,
        workers=args.workers,
        overwrite=args.overwrite,
        no_resume=args.no_resume,
        hba_filter=args.hba,
        hbd_filter=args.hbd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
