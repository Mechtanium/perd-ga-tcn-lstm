"""GA-TCN-LSTM oil rate forecasting as a PERD workflow.

Two operations serve the method of Ashraf Alaghbari's GA-TCN-LSTM notebook.
``train`` fits the TCN and the LSTM on the daily history of one well and
scores their one-day-ahead forecasts. ``search`` runs the genetic algorithm
over the hyperparameters of one network. The method itself lives in
``gatcnlstm.py``.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from dataclasses import asdict
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamOutput, workflow

import gatcnlstm as g
from user_files import table_of


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _train(
    history: g.History,
    lstm: g.LstmSettings,
    tcn: g.TcnSettings,
    epochs: int,
    patience: int,
    learning_rate: float,
    seed: int,
    upstream_protocol: bool,
) -> Iterator[tuple]:
    split = g.split_days(len(history), max(lstm.window, tcn.window), upstream_protocol)
    forecasts = {}
    for name, settings in ((g.LSTM_NAME, lstm), (g.TCN_NAME, tcn)):
        data = g.make_windows(history, settings.window, split, upstream_protocol)
        for item in g.fit_network(
            settings, data, epochs=epochs, patience=patience, learning_rate=learning_rate, seed=seed
        ):
            if isinstance(item, g.Fitted):
                forecasts[name] = data.barrels(item.scaled)
                yield "fitted", item.epochs, item.loss, 0.0, 0.0, 0.0, 0.0, name, ""
            else:
                epoch, fit_loss, stopping_loss = item
                yield "loss", epoch, fit_loss, stopping_loss, 0.0, 0.0, 0.0, name, ""

    actual = history.oil[split.start : split.end]
    test = slice(split.test - split.start, None)
    weighing = test if upstream_protocol else slice(split.validation - split.start, split.test - split.start)
    tcn_days, lstm_days = forecasts[g.TCN_NAME], forecasts[g.LSTM_NAME]
    weight = g.ensemble_weight(actual[weighing], tcn_days[weighing], lstm_days[weighing])
    forecasts[g.ENSEMBLE] = weight * tcn_days + (1 - weight) * lstm_days
    forecasts[g.NAIVE] = g.naive_forecast(history)[split.start : split.end]
    shares = {g.ENSEMBLE: 1.0, g.TCN_NAME: weight, g.LSTM_NAME: 1 - weight, g.NAIVE: 0.0}
    for rank, name in enumerate(shares, 1):
        s = g.score(actual[test], forecasts[name][test])
        yield "score", rank, s.rmse, s.mae, s.wmape, s.r2, shares[name], name, ""
    order = (g.ENSEMBLE, g.LSTM_NAME, g.TCN_NAME, g.NAIVE)
    for index, day in enumerate(range(split.start, split.end)):
        values = [float(forecasts[name][index]) for name in order]
        yield "day", day, float(actual[index]), *values, split.name_of(day), history.dates[day]


@workflow.output_stream
async def train(
    table: str = "",
    lstm_layers: int = 1,
    lstm_neurons: int = 68,
    lstm_batch: int = 8,
    lstm_window: int = 10,
    tcn_filters_1: int = 7,
    tcn_filters_2: int = 8,
    tcn_filters_3: int = 6,
    tcn_batch: int = 3,
    tcn_window: int = 9,
    epochs: int = 500,
    patience: int = 20,
    learning_rate: float = 0.0001,
    seed: int = 1234,
    upstream_protocol: bool = False,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, float, float, float, str, str]:
    """Train the TCN and LSTM ensemble on one well and score its one-day-ahead oil forecasts.

    ``table`` is a CSV text with the columns DATEPRD, ON_STREAM_HRS,
    AVG_CHOKE_SIZE_P, BORE_GAS_VOL and BORE_OIL_VOL, one row per day. Empty,
    it stands for the bundled history of Volve well 15/9-F-14. The last 20 %
    of the days test the forecasts. With ``upstream_protocol`` those test days
    also choose the epoch and the ensemble weight, as in the original
    notebook, and the scores come out better than on unseen days.

    The answers are rows of nine fields, and field 0 names their kind.

    - ``("loss", epoch, fit loss, stopping loss, 0, 0, 0, network, "")``
    - ``("fitted", best epoch, stopping loss, 0, 0, 0, 0, network, "")``
    - ``("score", rank, RMSE, MAE, wMAPE, R2, ensemble weight, model, "")``
    - ``("day", day, actual, ensemble, LSTM, TCN, naive, split, date)``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("epochs", epochs, 1, 2000)
    _check("patience", patience, 1, 2000)
    _check("learning_rate", learning_rate, 1e-6, 0.1)
    _check("seed", seed, 0, 2**31 - 1)
    lstm = g.LstmSettings(lstm_layers, lstm_neurons, lstm_batch, lstm_window)
    tcn = g.TcnSettings(tcn_filters_1, tcn_filters_2, tcn_filters_3, tcn_batch, tcn_window)
    lstm.check()
    tcn.check()
    history = await asyncio.to_thread(g.history_of, table)
    rows = _train(history, lstm, tcn, epochs, patience, learning_rate, seed, upstream_protocol)
    async for row in _from_thread(rows):
        yield row


@workflow.output_stream
async def search(
    network: str = "tcn",
    table: str = "",
    population: int = 6,
    generations: int = 3,
    epochs: int = 60,
    patience: int = 10,
    learning_rate: float = 0.0001,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.1,
    seed: int = 1234,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[int, int, float, float, str, str]:
    """Search the hyperparameters of one network with the genetic algorithm.

    ``network`` is ``"tcn"`` or ``"lstm"``, and ``table`` is the CSV text of
    ``train``. Candidates are ranked by their validation loss, and the test
    days stay unseen. The answers are ``(candidate, generation, loss, best
    loss, settings, best settings)``, with the settings as JSON text.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    if network not in g.BOUNDS:
        raise ValueError(f"network must be 'tcn' or 'lstm', not {network!r}.")
    _check("population", population, 2, 100)
    _check("generations", generations, 1, 100)
    _check("epochs", epochs, 1, 2000)
    _check("patience", patience, 1, 2000)
    _check("learning_rate", learning_rate, 1e-6, 0.1)
    _check("crossover_rate", crossover_rate, 0, 1)
    _check("mutation_rate", mutation_rate, 0, 1)
    _check("seed", seed, 0, 2**31 - 1)
    history = await asyncio.to_thread(g.history_of, table)
    candidates = g.genetic_search(
        history,
        network,
        population=population,
        generations=generations,
        epochs=epochs,
        patience=patience,
        learning_rate=learning_rate,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        seed=seed,
    )
    async for c in _from_thread(candidates):
        yield c.number, c.generation, c.loss, c.best_loss, json.dumps(asdict(c.settings)), json.dumps(asdict(c.best))
