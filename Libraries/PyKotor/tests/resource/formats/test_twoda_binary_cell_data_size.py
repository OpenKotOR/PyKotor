"""Regression tests for the binary 2DA ``cell_data_size`` field.

The ``uint16`` that precedes the cell string table in ``2DA V2.b`` is advisory: the original game engine, xoreos,
reone and ``_load_twoda_legacy`` all ignore it and read each cell at ``string_table_start + offset``. Files written by
some tools (for example the TSLRCM / TSLPatcher output seen in the wild) store ``0`` there while the table is fully
populated. The Kaitai-based reader used to slice the string table by that value, so every cell of such a file read as
``""`` without any error.

All fixtures are synthesised in memory; no game data is used.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import unittest

THIS_SCRIPT_PATH = pathlib.Path(__file__).resolve()
PYKOTOR_PATH = THIS_SCRIPT_PATH.parents[3].joinpath("src")


def add_sys_path(p: pathlib.Path):
    working_dir = str(p)
    if working_dir not in sys.path:
        sys.path.append(working_dir)


if PYKOTOR_PATH.joinpath("pykotor").exists():
    add_sys_path(PYKOTOR_PATH)

from pykotor.common.stream import BinaryReader
from pykotor.resource.formats.twoda import TwoDA, bytes_2da, read_2da
from pykotor.resource.formats.twoda.io_twoda import _load_twoda_from_kaitai, _load_twoda_legacy

COLUMNS = ["label", "num", "tag"]
ROWS = [
    ["alpha", "1", "x"],
    ["", "2", "y"],  # empty string cell
    ["gamma", "3", "****"],  # explicit "no value" marker
    ["alpha", "4", "x"],  # repeated strings share one offset in the string table
]


def build_binary_2da(
    columns: list[str],
    rows: list[list[str]],
    *,
    size_field: int | None = None,
    trailing: bytes = b"",
) -> bytes:
    """Write a ``2DA V2.b`` file by hand. ``size_field=None`` stores the correct cell data size."""
    blob = bytearray()
    offsets: dict[str, int] = {}

    def offset_of(value: str) -> int:
        if value not in offsets:
            offsets[value] = len(blob)
            blob.extend(value.encode("ascii") + b"\0")
        return offsets[value]

    cell_offsets = [offset_of(value) for row in rows for value in row]
    out = bytearray(b"2DA V2.b\n")
    out += b"".join(column.encode("ascii") + b"\t" for column in columns) + b"\0"
    out += struct.pack("<I", len(rows))
    out += b"".join(str(index).encode("ascii") + b"\t" for index in range(len(rows)))
    out += b"".join(struct.pack("<H", offset) for offset in cell_offsets)
    out += struct.pack("<H", len(blob) if size_field is None else size_field)
    out += bytes(blob) + trailing
    return bytes(out)


def _load_twoda_from_legacy_bytes(data: bytes) -> TwoDA:
    return _load_twoda_legacy(BinaryReader.from_bytes(data, 0))


def table_values(twoda: TwoDA, columns: list[str]) -> list[list[str]]:
    return [[row.get_string(column) for column in columns] for row in twoda]


class TestBinaryTwoDACellDataSize(unittest.TestCase):
    def assert_rows(self, data: bytes, rows: list[list[str]] = ROWS, columns: list[str] = COLUMNS):
        twoda = read_2da(data)
        self.assertEqual(twoda.get_headers(), columns)
        self.assertEqual(twoda.get_height(), len(rows))
        self.assertEqual(table_values(twoda, columns), rows)

    def test_correct_size_field(self):
        self.assert_rows(build_binary_2da(COLUMNS, ROWS))

    def test_zero_size_field_with_populated_data(self):
        """The reported bug: size 0, data present -> every cell used to read as ''."""
        self.assert_rows(build_binary_2da(COLUMNS, ROWS, size_field=0))

    def test_zero_size_field_row_labels_survive(self):
        twoda = read_2da(build_binary_2da(COLUMNS, ROWS, size_field=0))
        self.assertEqual([str(label) for label in twoda.get_labels()], ["0", "1", "2", "3"])

    def test_size_field_smaller_than_data(self):
        """A size that is non-zero but too small used to silently truncate cells."""
        self.assert_rows(build_binary_2da(COLUMNS, ROWS, size_field=3))

    def test_size_field_larger_than_data(self):
        self.assert_rows(build_binary_2da(COLUMNS, ROWS, size_field=60000))

    def test_trailing_bytes_after_string_table(self):
        self.assert_rows(build_binary_2da(COLUMNS, ROWS, size_field=0, trailing=b"unused\0"))

    def test_legacy_reader_ignores_size_field(self):
        for size_field in (None, 0, 3, 60000):
            data = build_binary_2da(COLUMNS, ROWS, size_field=size_field)
            legacy = _load_twoda_from_legacy_bytes(data)
            self.assertEqual(table_values(legacy, COLUMNS), ROWS)

    def test_kaitai_reader_rejects_inconsistent_size_instead_of_reading_blank(self):
        """The Kaitai path must raise (so the caller falls back) rather than return blank or truncated cells."""
        self.assertEqual(
            table_values(_load_twoda_from_kaitai(build_binary_2da(COLUMNS, ROWS)), COLUMNS), ROWS
        )
        for size_field in (0, 3):
            with self.subTest(size_field=size_field), self.assertRaises(ValueError):
                _load_twoda_from_kaitai(build_binary_2da(COLUMNS, ROWS, size_field=size_field))

    def test_empty_table_zero_size(self):
        """A table with columns but no rows (valid, size field 0 is then the correct value)."""
        twoda = read_2da(build_binary_2da(COLUMNS, [], size_field=0))
        self.assertEqual(twoda.get_headers(), COLUMNS)
        self.assertEqual(twoda.get_height(), 0)

    def test_empty_table_round_trip(self):
        twoda = read_2da(build_binary_2da(COLUMNS, [], size_field=0))
        again = read_2da(bytes_2da(twoda))
        self.assertEqual(again.get_headers(), COLUMNS)
        self.assertEqual(again.get_height(), 0)

    def test_round_trip_from_zero_size_file(self):
        """Read a size-0 table, write it, read it back: lossless, and the writer stores the real size."""
        original = read_2da(build_binary_2da(COLUMNS, ROWS, size_field=0))
        written = bytes_2da(original)
        self.assertEqual(table_values(read_2da(written), COLUMNS), ROWS)
        self.assertEqual(
            written, build_binary_2da(COLUMNS, ROWS), "writer output should equal a canonical file"
        )

    def test_round_trip_from_in_memory_table(self):
        twoda = TwoDA(COLUMNS)
        for index, row in enumerate(ROWS):
            twoda.add_row(str(index), dict(zip(COLUMNS, row)))
        self.assert_rows(bytes_2da(twoda))

    def test_malformed_inputs_still_raise(self):
        good = build_binary_2da(COLUMNS, ROWS, size_field=0)
        string_table_start = good.index(b"alpha\0")
        cases = {
            "bad magic": b"BAD" + good[3:],
            "header only": b"2DA V2.b\n",
            "truncated inside the offsets": good[: string_table_start - 5],
            "truncated before the size field": good[: string_table_start - 2],
        }
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                read_2da(data)


if __name__ == "__main__":
    unittest.main()
