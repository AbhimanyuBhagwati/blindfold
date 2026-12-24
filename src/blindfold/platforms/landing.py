"""File landing zone: suppliers drop CSV files into ``.blindfold/landing/<entity>/``.

Files are read with every column as text (schema-on-read). Typing and parsing
happen in the silver transform rules, which is where format drift shows up.
Processed files move to ``_processed/``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv


class LandingZone:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, entity: str) -> Path:
        p = self.root / entity
        p.mkdir(parents=True, exist_ok=True)
        return p

    def pending(self, entity: str) -> list[Path]:
        return sorted(p for p in self.folder(entity).glob("*.csv") if p.is_file())

    def read(self, path: Path) -> pa.Table:
        # Read the header first so every column can be forced to string.
        header = pacsv.read_csv(path, read_options=pacsv.ReadOptions(block_size=1 << 20)).column_names
        table = pacsv.read_csv(
            path,
            convert_options=pacsv.ConvertOptions(
                column_types={name: pa.string() for name in header},
                strings_can_be_null=True,
                null_values=[""],
            ),
        )
        return table.rename_columns([c.strip().lower() for c in table.column_names])

    def mark_processed(self, path: Path) -> Path:
        done = path.parent / "_processed"
        done.mkdir(exist_ok=True)
        target = done / path.name
        shutil.move(str(path), target)
        return target
