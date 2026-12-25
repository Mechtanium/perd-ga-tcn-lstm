"""Turn a CSV file into the JSON that PERD's file manager takes.

    python tools/to_json.py wells.csv            # writes wells.json
    python tools/to_json.py wells.csv data.json

The result is a list of records with the names of the columns. Numbers become JSON numbers, and empty cells become ``null``. The script needs Python alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from user_files import json_text, records_of  # noqa: E402


def main(arguments: list[str]) -> None:
    if not 1 <= len(arguments) <= 2:
        raise SystemExit(__doc__)
    source = Path(arguments[0])
    target = Path(arguments[1]) if len(arguments) > 1 else source.with_suffix(".json")
    if target.resolve() == source.resolve():
        raise SystemExit("The result needs another name than the source.")
    try:
        records = records_of(source.read_text(encoding="utf-8-sig", errors="replace"))
    except ValueError as error:
        raise SystemExit(f"{source}: {error}") from None
    target.write_text(json_text(records), encoding="utf-8")
    print(f"{target}: {len(records):,} records with the fields {', '.join(records[0]) if records else 'none'}")


if __name__ == "__main__":
    main(sys.argv[1:])
