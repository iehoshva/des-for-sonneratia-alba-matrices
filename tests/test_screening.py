"""Unit and thermodynamic equivalence tests for the DES screening pipeline."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from opencosmorspy.cosmors import COSMORS

import HTS_Screening_Sonneratia_Alba_Matrices as screening

SPE_DIR = Path("/home/ieshva/Komputasi/SPE")
HAS_SPE_FILES = SPE_DIR.is_dir() and any(SPE_DIR.glob("*.orcacosmo"))


class TestNormalizationAndMetrics(unittest.TestCase):
    def test_normalize_mole_fraction_float64_closure(self) -> None:
        vec = screening.normalize_mole_fraction([1.0, 1.0, 1.0, 0.0])
        self.assertEqual(vec.dtype, np.float64)
        self.assertEqual(vec.sum(), 1.0)
        self.assertEqual(vec[3], 0.0)

    def test_normalize_mole_fraction_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            screening.normalize_mole_fraction([])
        with self.assertRaises(ValueError):
            screening.normalize_mole_fraction([0.0, 0.0])
        with self.assertRaises(ValueError):
            screening.normalize_mole_fraction([1.0, -0.1])

    def test_safe_exp_overflow_and_underflow(self) -> None:
        self.assertTrue(math.isinf(screening.safe_exp(1000.0)))
        self.assertEqual(screening.safe_exp(-1000.0), 0.0)
        self.assertAlmostEqual(screening.safe_exp(0.0), 1.0, places=12)

    def test_uniform_40_column_schema(self) -> None:
        cols = screening.build_csv_columns("quercetin")
        self.assertEqual(len(cols), 40)
        self.assertEqual(
            cols[:5],
            ["HBA", "HBD", "HBA_Ratio", "HBD_Ratio", "Temperature_C"],
        )
        self.assertEqual(sum(c.startswith("ln_gamma_") for c in cols), 12)
        self.assertEqual(sum(c.startswith("C_inf_") for c in cols), 12)
        self.assertEqual(sum(c.startswith("S_inf_") for c in cols), 11)
        self.assertNotIn("S_inf_quercetin_vs_quercetin", cols)

    def test_build_record_populates_all_40_columns(self) -> None:
        cols = screening.build_csv_columns("quercetin")
        lng_map = {solute: float(idx) - 5.0 for idx, solute in enumerate(screening.TARGET_SOLUTES)}
        record = screening.build_record(
            hba="water",
            hbd="None",
            hba_ratio=1.0,
            hbd_ratio=0.0,
            temp_c=25,
            lng_by_solute=lng_map,
            target="quercetin",
        )
        self.assertEqual(set(record.keys()), set(cols))
        self.assertAlmostEqual(
            record["C_inf_quercetin"],
            math.exp(-lng_map["quercetin"]),
            places=12,
        )
        self.assertAlmostEqual(
            record["S_inf_squalene_vs_quercetin"],
            math.exp(lng_map["squalene"] - lng_map["quercetin"]),
            places=12,
        )


class TestResumeLogic(unittest.TestCase):
    def _make_dummy_rows(self, hba: str, hbd: str, count: int) -> list[dict[str, object]]:
        lng_map = {solute: 0.1 * idx for idx, solute in enumerate(screening.TARGET_SOLUTES)}
        rows: list[dict[str, object]] = []
        for idx in range(count):
            rows.append(
                screening.build_record(
                    hba=hba,
                    hbd=hbd,
                    hba_ratio=1.0,
                    hbd_ratio=0.0 if hbd == "None" else 1.0,
                    temp_c=idx,
                    lng_by_solute=lng_map,
                    target="quercetin",
                )
            )
        return rows

    def test_resume_preserves_none_hbd_and_drops_partial_pairs(self) -> None:
        cols = screening.build_csv_columns("quercetin")
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "resume_test.csv"
            screening.write_header(csv_path, cols)

            # Complete Phase 1 solvent (3 rows) and incomplete Phase 2 DES (2 of 4 rows)
            phase1_rows = self._make_dummy_rows("water", "None", 3)
            partial_des_rows = self._make_dummy_rows("Betaine", "urea", 2)
            screening.append_rows(csv_path, phase1_rows + partial_des_rows, cols)

            completed = screening.prepare_output_and_resume(
                output_path=csv_path,
                csv_columns=cols,
                expected_phase1_rows=3,
                expected_phase2_rows=4,
            )

            self.assertEqual(completed, {("water", "None")})
            cleaned = pd.read_csv(csv_path, keep_default_na=False)
            self.assertEqual(len(cleaned), 3)
            self.assertTrue((cleaned["HBD"] == "None").all())

    def test_resume_rejects_mismatched_schema(self) -> None:
        cols = screening.build_csv_columns("quercetin")
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad_schema.csv"
            pd.DataFrame(columns=["HBA", "HBD"]).to_csv(csv_path, index=False)
            with self.assertRaises(ValueError):
                screening.prepare_output_and_resume(csv_path, cols)


@unittest.skipUnless(HAS_SPE_FILES, "Local .orcacosmo files unavailable")
class TestThermodynamicEquivalence(unittest.TestCase):
    def test_hbd_solute_deduplication_and_equivalence(self) -> None:
        par = screening.build_parameterization("24a")
        system, solute_indices, n_molecules, hba_type = screening.build_des_system(
            hba_name="Choline_Chloride",
            hbd_name="glucose",
            cosmo_dir=SPE_DIR,
            par=par,
        )
        self.assertEqual(hba_type, "ionic")
        # 2 ions + 1 HBD + 11 non-overlapping solutes = 14 unique molecules
        self.assertEqual(n_molecules, 14)
        self.assertEqual(solute_indices["glucose"], 2)

        temp_c = 60
        temp_k = temp_c + 273.15
        pure_refs = screening.precompute_pure_solute_references(
            cosmo_dir=SPE_DIR,
            parameterization_name="24a",
            temperatures_k=[temp_k],
        )
        batched_rows = screening.screen_des_pair(
            hba_name="Choline_Chloride",
            hbd_name="glucose",
            cosmo_dir=SPE_DIR,
            parameterization_name="24a",
            pure_refs=pure_refs,
            molar_ratios=[(1, 2)],
            temperatures_c=[temp_c],
        )
        self.assertEqual(len(batched_rows), 1)
        row = batched_rows[0]

        # Compare against direct refst="pure_component"
        x_vec = np.zeros(n_molecules, dtype=np.float64)
        x_vec[0] = 1.0
        x_vec[1] = 1.0
        x_vec[2] = 2.0
        x_vec = screening.normalize_mole_fraction(x_vec)
        system.add_job(x_vec, temp_k, refst="pure_component")
        direct_lng = system.calculate()["tot"]["lng"][0]

        for solute in screening.TARGET_SOLUTES:
            expected = float(direct_lng[solute_indices[solute]])
            actual = float(row[f"ln_gamma_{solute}"])
            self.assertLess(
                abs(actual - expected),
                1e-10,
                f"Mismatch for {solute}: {actual} vs {expected}",
            )

    def test_conventional_solvent_40_columns_and_equivalence(self) -> None:
        temp_c = 25
        temp_k = temp_c + 273.15
        pure_refs = screening.precompute_pure_solute_references(
            cosmo_dir=SPE_DIR,
            parameterization_name="24a",
            temperatures_k=[temp_k],
        )
        rows = screening.screen_conventional_solvent(
            solvent="water",
            cosmo_dir=SPE_DIR,
            parameterization_name="24a",
            pure_refs=pure_refs,
            temperatures_c=[temp_c],
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(len(row), 40)
        self.assertEqual(row["HBD"], "None")

        par = screening.build_parameterization("24a")
        system, solute_indices, n_molecules = screening.build_solvent_system(
            "water", SPE_DIR, par
        )
        x_vec = np.zeros(n_molecules, dtype=np.float64)
        x_vec[0] = 1.0
        system.add_job(x_vec, temp_k, refst="pure_component")
        direct_lng = system.calculate()["tot"]["lng"][0]

        for solute in screening.TARGET_SOLUTES:
            expected = float(direct_lng[solute_indices[solute]])
            actual = float(row[f"ln_gamma_{solute}"])
            self.assertLess(abs(actual - expected), 1e-10)


if __name__ == "__main__":
    unittest.main()
