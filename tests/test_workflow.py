"""The operations and PERD's pre-publish checks, run locally."""

import asyncio
import json
import tomllib
from pathlib import Path

import pytest
from perd_worker.compiler import compile_contract
from test_gatcnlstm import table

import gatcnlstm as g
import workflow

ROOT = Path(__file__).resolve().parents[1]


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


SMALL = dict(table=table(), lstm_neurons=4, epochs=3, lstm_window=5, tcn_window=4)


def test_the_operations_compile_as_on_perd():
    assert compile_contract("ga_tcn_lstm_forecast", workflow.workflow) is not None
    assert sorted(workflow.workflow.ops) == ["search", "train"]


@pytest.mark.parametrize("upstream", [False, True])
def test_train_streams_losses_scores_and_days(upstream):
    rows = collect(workflow.train(**SMALL, upstream_protocol=upstream))
    types = workflow.workflow.ops["train"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    kinds = [row[0] for row in rows]
    assert kinds.count("loss") == 6 and kinds.count("fitted") == 2
    scores = {row[7]: row for row in rows if row[0] == "score"}
    assert set(scores) == {g.ENSEMBLE, g.LSTM_NAME, g.TCN_NAME, g.NAIVE}
    assert scores[g.LSTM_NAME][6] + scores[g.TCN_NAME][6] == pytest.approx(1)
    days = [row for row in rows if row[0] == "day"]
    split = g.split_days(150, 5, upstream)
    assert [row[1] for row in days] == list(range(split.start, split.end))
    assert {row[7] for row in days} == ({"fit", "test"} if upstream else {"fit", "validation", "test"})
    assert days[0][2] == 1000.0 - 3 * 5 and days[0][8] == "2020-01-06"


def test_train_repeats_itself_for_one_seed():
    assert collect(workflow.train(**SMALL)) == collect(workflow.train(**SMALL))


@pytest.mark.parametrize("network", ["tcn", "lstm"])
def test_search_streams_candidates(network):
    rows = collect(workflow.search(network=network, table=table(), population=3, generations=2, epochs=1))
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert [row[1] for row in rows] == [1, 1, 1, 2, 2, 2]
    best = [row[3] for row in rows]
    assert best == sorted(best, reverse=True) and best[-1] == min(row[2] for row in rows)
    assert set(json.loads(rows[-1][5])) == set(g.BOUNDS[network])


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.train(epochs=0), "epochs"),
        (lambda: workflow.train(learning_rate=float("nan")), "learning_rate"),
        (lambda: workflow.train(tcn_window=1), "TCN window"),
        (lambda: workflow.train(table="a,b\n1,2"), "no column"),
        (lambda: workflow.search(network="gru"), "network"),
        (lambda: workflow.search(mutation_rate=2), "mutation_rate"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        collect(call())


def test_an_error_in_the_thread_reaches_the_caller():
    def failing():
        yield 1
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        collect(workflow._from_thread(failing()))


def test_perd_toml_passes_the_build_schema():
    data = tomllib.loads((ROOT / "perd.toml").read_text())
    assert set(data) == {"compute", "workflow"} and data["compute"] == {"class": "small"}
    meta = data["workflow"]
    assert set(meta) <= {"summary", "tags", "category", "license", "homepage"}
    assert len(meta["summary"]) <= 500
    assert len(meta["tags"]) <= 12 and all(len(tag) <= 32 for tag in meta["tags"])


def test_the_icon_is_within_the_limit():
    data = (ROOT / "favicon.ico").read_bytes()
    assert data[:4] == b"\x00\x00\x01\x00" and len(data) <= 256 * 1024


def test_the_page_renders():
    from perdlit._script import check_page

    summary = check_page("page", "workflow")
    assert [button["label"] for button in summary["buttons"]] == ["Train and forecast", "Search"]
