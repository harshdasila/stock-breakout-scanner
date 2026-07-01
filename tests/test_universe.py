import csv
import tempfile
import unittest
from pathlib import Path

from app.services.universe import UniverseValidationError, load_stock_universe


class LoadStockUniverseTests(unittest.TestCase):
    def test_loads_single_column_csv(self) -> None:
        path = self._write_csv([["RELIANCE"], ["sbin"], ["TCS"]])

        self.assertEqual(load_stock_universe(path), ["RELIANCE", "SBIN", "TCS"])

    def test_loads_symbol_column(self) -> None:
        path = self._write_csv(
            [
                ["name", "symbol"],
                ["Reliance Industries", "RELIANCE"],
                ["State Bank of India", "SBIN"],
            ]
        )

        self.assertEqual(load_stock_universe(path), ["RELIANCE", "SBIN"])

    def test_rejects_duplicate_symbols_after_normalization(self) -> None:
        path = self._write_csv([["RELIANCE"], ["reliance"]])

        with self.assertRaises(UniverseValidationError) as context:
            load_stock_universe(path)

        self.assertIn("duplicate symbol: RELIANCE", str(context.exception))

    def test_rejects_empty_rows(self) -> None:
        path = self._write_csv([["RELIANCE"], [""], ["TCS"]])

        with self.assertRaises(UniverseValidationError) as context:
            load_stock_universe(path)

        self.assertIn("Row 2 is empty", str(context.exception))

    def test_rejects_invalid_symbols(self) -> None:
        path = self._write_csv([["RELIANCE"], ["TCS!"]])

        with self.assertRaises(UniverseValidationError) as context:
            load_stock_universe(path)

        self.assertIn("invalid symbol: TCS!", str(context.exception))

    def _write_csv(self, rows: list[list[str]]) -> Path:
        csv_file = tempfile.NamedTemporaryFile("w", newline="", delete=False)
        with csv_file:
            writer = csv.writer(csv_file)
            writer.writerows(rows)
        return Path(csv_file.name)


if __name__ == "__main__":
    unittest.main()
