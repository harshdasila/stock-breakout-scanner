import csv
import re
from pathlib import Path

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.&-]{0,31}$")
SYMBOL_HEADER = "symbol"


class UniverseValidationError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("Invalid stock universe: " + "; ".join(errors))


def load_stock_universe(file_path: str | Path | None = None) -> list[str]:
    path = Path(file_path) if file_path is not None else settings.universe_file

    if not path.exists():
        raise FileNotFoundError(f"Universe file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Universe path is not a file: {path}")

    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.reader(csv_file))

    symbols = _parse_symbols(rows)
    logger.info("Loaded %s symbols from %s", len(symbols), path)
    return symbols


def _parse_symbols(rows: list[list[str]]) -> list[str]:
    if not rows:
        raise UniverseValidationError(["CSV file is empty"])

    symbol_column_index = _symbol_column_index(rows[0])
    data_rows = rows[1:] if symbol_column_index is not None else rows
    symbol_column_index = symbol_column_index or 0

    errors: list[str] = []
    symbols: list[str] = []
    seen_symbols: set[str] = set()

    for row_offset, row in enumerate(data_rows, start=2 if data_rows is not rows else 1):
        if _is_empty_row(row):
            errors.append(f"Row {row_offset} is empty")
            continue

        raw_symbol = row[symbol_column_index].strip() if len(row) > symbol_column_index else ""
        symbol = raw_symbol.upper()

        if not symbol:
            errors.append(f"Row {row_offset} has an empty symbol")
            continue

        if not SYMBOL_PATTERN.fullmatch(symbol):
            errors.append(f"Row {row_offset} has invalid symbol: {raw_symbol}")
            continue

        if symbol in seen_symbols:
            errors.append(f"Row {row_offset} has duplicate symbol: {symbol}")
            continue

        seen_symbols.add(symbol)
        symbols.append(symbol)

    if errors:
        raise UniverseValidationError(errors)
    if not symbols:
        raise UniverseValidationError(["CSV file does not contain any symbols"])

    return symbols


def _symbol_column_index(header_row: list[str]) -> int | None:
    normalized_headers = [column.strip().lower() for column in header_row]
    try:
        return normalized_headers.index(SYMBOL_HEADER)
    except ValueError:
        return None


def _is_empty_row(row: list[str]) -> bool:
    return not row or all(column.strip() == "" for column in row)
