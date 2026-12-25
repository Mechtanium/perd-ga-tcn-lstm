"""Tables from PERD's file manager.

The file manager keeps a table as JSON, a list of records with the names of its columns, such as ``[{"depth": 2100.0, "rop": 18.2}, {"depth": 2100.5, "rop": 17.9}]``. The readers of this workflow check CSV text, so :func:`csv_text` writes that text from the records. A file of the user's therefore passes the same checks as a table in a call from Python. ``tools/to_json.py`` turns a CSV file into such a JSON file.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Callable
from typing import Any

#: The most records read as one table. The checks of the workflow set lower limits of their own.
MAX_RECORDS = 1_000_000

HINT = "tools/to_json.py in this workflow's repository makes one from a CSV file."


def csv_text(data: Any, max_records: int = MAX_RECORDS) -> str:
    """The records of a file as CSV text, with one line per record.

    ``data`` is the ``WorkflowData`` behind a file. The header names all columns that occur, and a missing value or ``null`` leaves its cell empty. A ``ValueError`` names the first problem of the file.
    """
    if not data.is_records:
        raise ValueError(f"{data.name} is one JSON document, and the workflow needs a list of records with named columns. {HINT}")
    if len(data) > max_records:
        raise ValueError(f"{data.name} holds {len(data):,} records, and the workflow reads {max_records:,} at most.")
    columns = list(data.columns)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns, restval="", lineterminator="\n")
    writer.writeheader()
    for number, record in enumerate(data.records(), 1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {number} of {data.name} is no object with named columns. {HINT}")
        try:
            writer.writerow(record)
        except ValueError:
            # A column that the file's index does not name: a very wide or uneven table.
            extra = [name for name in record if name not in columns]
            raise ValueError(f"Record {number} of {data.name} has the unexpected column {extra[0]!r}.") from None
        for value in record.values():
            if isinstance(value, (dict, list)):
                raise ValueError(f"Record {number} of {data.name} holds a nested value. A table has one number or text per column.")
    if not columns:
        raise ValueError(f"{data.name} holds no records with named columns. {HINT}")
    return out.getvalue()


def value_of(cell: str | None) -> float | int | str | None:
    """A cell of a CSV table as a JSON value."""
    text = (cell or "").strip()
    if not text or text.lower() in ("nan", "null", "none"):
        return None
    # A number with a leading zero, such as 007, is a name.
    digits = text.lstrip("+-")
    if len(digits) > 1 and digits[0] == "0" and digits[1].isdigit():
        return text
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return text
    return number if math.isfinite(number) else None


def records_of(table: str) -> list[dict]:
    """The records of CSV text. The separator may be a comma, a semicolon or a tab."""
    lines = table.lstrip("\ufeff").splitlines()
    first = next((line for line in lines if line.strip()), "")
    reader = csv.DictReader(lines, delimiter=max(",;\t", key=first.count), skipinitialspace=True)
    if not reader.fieldnames:
        raise ValueError("The table is empty.")
    names = [str(name).strip() for name in reader.fieldnames]
    if len(set(names)) < len(names) or "" in names:
        raise ValueError("The first line must give each column a name of its own.")
    return [{name: value_of(row.get(key)) for name, key in zip(names, reader.fieldnames)} for row in reader]


def json_text(records: list) -> str:
    """Records as a JSON list with one record per line, which the file manager reads piece by piece."""
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in records) + "\n]\n"


def read_once(state: Any, data: Any, read: Callable[[str], Any], key: str = "own file") -> tuple[Any, str | None]:
    """``(what read makes of the file's table, None)``, or ``(None, the problem)`` for the file's owner.

    A page runs again on all interactions, so ``state``, its session state, keeps the answer until another file is chosen. A file that cannot be reached for now is asked for again on the next run.
    """
    kept = state.get(key)
    if kept is None or kept[0] is not data:
        try:
            kept = (data, read(csv_text(data)), None)
        except ValueError as error:
            kept = (data, None, str(error))
        except RuntimeError as error:  # DataError, from the file manager
            return None, str(error)
        state[key] = kept
    return kept[1], kept[2]


def table_of(table: str, data: Any) -> str:
    """The text of a call: that of the user's file if one came with it, else ``table``."""
    return table if data is None else csv_text(data)
