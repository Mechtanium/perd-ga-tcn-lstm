"""Files of the user's reach the operations as the tables that they check."""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from perd_worker import WorkflowData

from user_files import csv_text, read_once, table_of

ROOT = Path(__file__).resolve().parents[1]


def test_records_become_csv_text_with_all_columns():
    data = WorkflowData.from_records([{"a": 1.5, "b": "x, y"}, {"a": None, "b": "z", "c": 3}])
    rows = list(csv.DictReader(io.StringIO(csv_text(data))))
    assert rows == [{"a": "1.5", "b": "x, y", "c": ""}, {"a": "", "b": "z", "c": "3"}]
    assert table_of("typed", None) == "typed"
    assert table_of("typed", data) == csv_text(data)


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        ({"a": [1, 2]}, "one JSON document"),
        ([[1, 2], [3, 4]], "no object with named columns"),
        ([{"a": {"b": 1}}], "nested value"),
        ([], "no records"),
    ],
)
def test_a_file_that_is_no_table_is_named_with_its_problem(content, problem):
    data = WorkflowData.from_bytes(json.dumps(content).encode(), name="mine.json")
    with pytest.raises(ValueError, match=problem) as error:
        csv_text(data)
    assert "mine.json" in str(error.value)


def test_a_page_reads_a_file_once_and_keeps_its_problem():
    state, calls = {}, []

    def read(text):
        calls.append(text)
        if "bad" in text:
            raise ValueError("no such column")
        return len(text.splitlines())

    first, second = WorkflowData.from_records([{"a": 1}]), WorkflowData.from_records([{"bad": 1}])
    assert read_once(state, first, read) == read_once(state, first, read) == (2, None)
    assert read_once(state, second, read) == read_once(state, second, read) == (None, "no such column")
    assert len(calls) == 2


def test_a_long_file_is_refused_before_it_is_read():
    data = WorkflowData.from_records([{"a": i} for i in range(11)])
    with pytest.raises(ValueError, match="holds 11 records"):
        csv_text(data, max_records=10)


def test_the_script_makes_a_file_that_reads_as_the_csv_file_did(tmp_path):
    source = tmp_path / "wells.csv"
    source.write_text("\ufeffwell;depth;note\nA-1;12.5;\n007;3;ok\n", encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "tools/to_json.py"), str(source)], check=True, capture_output=True)
    records = json.loads((tmp_path / "wells.json").read_text())
    assert records == [{"well": "A-1", "depth": 12.5, "note": None}, {"well": "007", "depth": 3, "note": "ok"}]
    data = WorkflowData.from_file(tmp_path / "wells.json")
    assert csv_text(data) == "well,depth,note\nA-1,12.5,\n007,3,ok\n"
