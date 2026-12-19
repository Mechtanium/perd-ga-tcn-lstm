r"""One-day-ahead oil rate forecasting with a TCN and LSTM ensemble.

This module ports the GA-TCN-LSTM notebook of Ashraf Alaghbari
(``modeling/proposed_model/GA_TCN_LSTM_model.ipynb``, MIT licence) from
TensorFlow 2.12 to PyTorch. The forecast of day :math:`t` combines the two
networks:

.. math::

    \hat q_t = w\,\hat q_t^{\mathrm{TCN}} + (1 - w)\,\hat q_t^{\mathrm{LSTM}}

where:

- :math:`\hat q_t`: the forecast oil volume of day :math:`t`, in barrels
- :math:`\hat q_t^{\mathrm{TCN}}`, :math:`\hat q_t^{\mathrm{LSTM}}`: the forecasts of the individual networks
- :math:`w`: the ensemble weight, fitted on the validation days

PyTorch is imported inside the functions that need it, so the page can read
tables without loading it.
"""

from __future__ import annotations

import csv
import io
import math
import threading
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np

#: The cleaned history of Volve well 15/9-F-14, as upstream ships it.
SAMPLE = Path(__file__).resolve().parent / "datasets" / "cleaned_F_14.csv"

DATE = "DATEPRD"
HOURS = "ON_STREAM_HRS"
CHOKE = "AVG_CHOKE_SIZE_P"
GAS = "BORE_GAS_VOL"
OIL = "BORE_OIL_VOL"
COLUMNS = (DATE, HOURS, CHOKE, GAS, OIL)

MIN_DAYS = 120
MAX_DAYS = 20_000
MAX_WINDOW = 60

#: Upstream's shares: 80 % of the days train the networks and 20 % test them.
#: The validation share is taken from the end of the training days.
TRAIN_SHARE = 0.8
#: The longer window of upstream's final models, the origin of the shares.
REFERENCE_WINDOW = 10

ENSEMBLE, LSTM_NAME, TCN_NAME, NAIVE = "GA-TCN-LSTM", "LSTM", "TCN", "Naive"


# ------------------------------------------------------------------------ data
@dataclass(frozen=True)
class History:
    """The daily history of one well, one array entry per day."""

    dates: tuple[str, ...]
    hours: np.ndarray
    choke: np.ndarray
    gas: np.ndarray
    oil: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)


def read_history(text: str) -> History:
    """Read a CSV table with the columns in :data:`COLUMNS`, in any order.

    Other columns are ignored. A ``ValueError`` names the first problem with
    its line number.
    """
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    header = [name.strip() for name in reader.fieldnames or []]
    missing = [name for name in COLUMNS if name not in header]
    if missing:
        raise ValueError(f"The table has no column {', '.join(missing)}. It needs {', '.join(COLUMNS)}.")
    reader.fieldnames = header
    days: list[str] = []
    values: list[list[float]] = []
    previous: date | None = None
    for row in reader:
        line = reader.line_num
        try:
            day = date.fromisoformat((row[DATE] or "").strip()[:10])
        except ValueError:
            raise ValueError(f"Line {line}: {DATE} must be a date such as 2010-01-31.") from None
        if previous is not None and day <= previous:
            raise ValueError(f"Line {line}: the dates must increase, and {day} follows {previous}.")
        previous = day
        numbers = []
        for name in COLUMNS[1:]:
            try:
                number = float(row[name] or "")
            except ValueError:
                number = math.nan
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"Line {line}: {name} must be a number of zero or more.")
            numbers.append(number)
        days.append(day.isoformat())
        values.append(numbers)
        if len(days) > MAX_DAYS:
            raise ValueError(f"The table has more than {MAX_DAYS:,} days.")
    if len(days) < MIN_DAYS:
        raise ValueError(f"The table has {len(days)} days, and the networks need at least {MIN_DAYS}.")
    columns = np.asarray(values, dtype=np.float64).T
    if not columns[3].any():
        raise ValueError(f"{OIL} is zero on all days.")
    return History(tuple(days), *columns)


@lru_cache(maxsize=1)
def sample_history() -> History:
    """The bundled history of Volve well 15/9-F-14."""
    return read_history(SAMPLE.read_text())


def history_of(table: str) -> History:
    """The history in ``table``, or the bundled one if ``table`` is empty."""
    return read_history(table) if table.strip() else sample_history()


def features(history: History) -> np.ndarray:
    r"""The model inputs, one row per day except the last day.

    .. math::

        \mathbf x_i = \bigl(h_{i+1}\,c_{i+1}\,d_{i+1},\; g_i,\; q_i\bigr), \qquad d_i = N - i

    where:

    - :math:`h_{i+1}`, :math:`c_{i+1}`: the on-stream hours and the choke opening of the next day, known in advance as the operating plan
    - :math:`d_i`: the countdown of days to the end of the history, for day :math:`i` counted from zero
    - :math:`g_i`, :math:`q_i`: the gas and oil volumes of day :math:`i`
    - :math:`N`: the number of days in the history
    """
    countdown = np.arange(len(history), 0, -1, dtype=np.float64)
    plan = history.hours * history.choke * countdown
    return np.column_stack([plan[1:], history.gas[:-1], history.oil[:-1]])


def naive_forecast(history: History) -> np.ndarray:
    r"""The benchmark without learning, the last hourly rate times the planned hours.

    .. math::

        \hat q_t^{\mathrm{naive}} = \frac{q_s}{h_s}\,h_t, \qquad s = \max\{i < t : h_i > 0\}

    where:

    - :math:`q_s`, :math:`h_s`: the oil volume and on-stream hours of the latest producing day before day :math:`t`
    - :math:`h_t`: the planned on-stream hours of day :math:`t`
    """
    out = np.zeros(len(history))
    rate = 0.0
    for day in range(len(history)):
        out[day] = rate * history.hours[day]
        if history.hours[day] > 0:
            rate = history.oil[day] / history.hours[day]
    return out


@dataclass(frozen=True)
class Split:
    """The first day index of the fit, validation and test targets, and the end."""

    start: int
    validation: int
    test: int
    end: int

    def name_of(self, day: int) -> str:
        return "fit" if day < self.validation else "validation" if day < self.test else "test"


def split_days(days: int, longest_window: int, upstream_protocol: bool = False) -> Split:
    """Divide the target days in time order.

    The test days are upstream's, the last 20 % of the targets. By default
    the last 20 % of the remaining days form the validation set. Upstream's
    protocol has no validation days of its own, and its fit set runs up to
    the test days. The boundaries do not depend on the window, so the search
    and the training hold out the same test days.
    """
    end = days - 1  # upstream drops the last row with the shifted plan
    test = REFERENCE_WINDOW + int((end - REFERENCE_WINDOW) * TRAIN_SHARE)
    validation = REFERENCE_WINDOW + int((test - REFERENCE_WINDOW) * TRAIN_SHARE)
    return Split(longest_window, test if upstream_protocol else validation, test, end)


@dataclass(frozen=True)
class Windows:
    """Scaled samples of one network for one split."""

    fit_x: np.ndarray
    fit_y: np.ndarray
    stop_x: np.ndarray
    stop_y: np.ndarray
    all_x: np.ndarray
    oil_min: float
    oil_span: float

    def barrels(self, scaled: np.ndarray) -> np.ndarray:
        return scaled * self.oil_span + self.oil_min


def make_windows(history: History, window: int, split: Split, upstream_protocol: bool = False) -> Windows:
    r"""Cut the features into sliding windows, scaled to the fit days.

    .. math::

        x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}

    where:

    - :math:`x_{\min}`, :math:`x_{\max}`: the extremes of the feature over the fit days, so no later day influences the scale
    """
    rows = features(history)
    seen = rows[: split.validation]
    low, span = seen.min(axis=0), np.ptp(seen, axis=0)
    span = np.where(span > 0, span, 1.0)
    scaled = ((rows - low) / span).astype(np.float32)
    samples = np.stack([scaled[day - window : day] for day in range(split.start, split.end)])
    target = scaled[split.start : split.end, 2]
    fit = split.validation - split.start
    test = split.test - split.start
    stop = slice(test, None) if upstream_protocol else slice(fit, test)
    return Windows(samples[:fit], target[:fit], samples[stop], target[stop], samples, float(low[2]), float(span[2]))


# -------------------------------------------------------------------- networks
@dataclass(frozen=True)
class LstmSettings:
    """Hyperparameters of the LSTM. The defaults are upstream's GA optimum."""

    layers: int = 1
    neurons: int = 68
    batch: int = 8
    window: int = 10

    def check(self) -> None:
        _within("LSTM layers", self.layers, 1, 4)
        _within("LSTM neurons", self.neurons, 1, 512)
        _within("LSTM batch size", self.batch, 1, 1024)
        _within("LSTM window", self.window, 2, MAX_WINDOW)


@dataclass(frozen=True)
class TcnSettings:
    """Hyperparameters of the TCN. The defaults are upstream's GA optimum."""

    filters_1: int = 7
    filters_2: int = 8
    filters_3: int = 6
    batch: int = 3
    window: int = 9

    def check(self) -> None:
        for index, filters in enumerate((self.filters_1, self.filters_2, self.filters_3), 1):
            _within(f"TCN filters {index}", filters, 1, 256)
        _within("TCN batch size", self.batch, 1, 1024)
        _within("TCN window", self.window, 2, MAX_WINDOW)


Settings = LstmSettings | TcnSettings

#: Guards PyTorch's global random state while a network draws its weights.
_SEEDING = threading.Lock()


def _within(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def build_network(settings: Settings) -> Any:
    """The network of ``settings``, with the layer shapes and initial weights of Keras."""
    import torch
    from torch import nn

    class Lstm(nn.Module):
        def __init__(self, s: LstmSettings) -> None:
            super().__init__()
            self.lstm = nn.LSTM(3, s.neurons, num_layers=s.layers, batch_first=True)
            self.out = nn.Linear(s.neurons, 1)
            for name, weight in self.lstm.named_parameters():
                if name.startswith("weight_ih"):
                    for gate in weight.chunk(4):
                        nn.init.xavier_uniform_(gate)
                elif name.startswith("weight_hh"):
                    for gate in weight.chunk(4):
                        nn.init.orthogonal_(gate)
                else:
                    nn.init.zeros_(weight)
                    if name.startswith("bias_ih"):  # forget gate bias of one
                        weight.data[s.neurons : 2 * s.neurons] = 1.0
                    else:  # Keras has a single bias per gate
                        weight.requires_grad_(False)

        def forward(self, x: Any) -> Any:
            return self.out(self.lstm(x)[0][:, -1]).squeeze(-1)

    class Tcn(nn.Module):
        def __init__(self, s: TcnSettings) -> None:
            super().__init__()
            self.pad = s.window - 1
            self.conv1 = nn.Conv1d(3, s.filters_1, 1)
            self.conv2 = nn.Conv1d(s.filters_1, s.filters_2, 1)
            self.conv3 = nn.Conv1d(s.filters_2, s.filters_3, s.window)
            self.out = nn.Linear(s.filters_3 * s.window, 1)
            for layer in (self.conv1, self.conv2, self.conv3):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        def forward(self, x: Any) -> Any:
            x = self.conv2(self.conv1(x.transpose(1, 2)))
            x = self.conv3(nn.functional.pad(x, (self.pad, 0)))  # causal
            return self.out(x.flatten(1)).squeeze(-1)

    network = Lstm(settings) if isinstance(settings, LstmSettings) else Tcn(settings)
    nn.init.xavier_uniform_(network.out.weight)
    nn.init.zeros_(network.out.bias)
    return network


@dataclass
class Fitted:
    """The outcome of one training run."""

    epochs: int
    loss: float
    scaled: np.ndarray


def fit_network(
    settings: Settings,
    data: Windows,
    *,
    epochs: int = 500,
    patience: int = 20,
    learning_rate: float = 1e-4,
    seed: int = 1234,
) -> Iterator[tuple[int, float, float] | Fitted]:
    r"""Train one network, yielding ``(epoch, fit loss, stopping loss)`` and then a :class:`Fitted`.

    The batches keep their time order, as upstream's do, and Adam minimises
    the mean squared error of the scaled oil volume. Training stops after
    ``patience`` epochs without a lower stopping loss and restores the best
    weights.
    """
    import torch

    settings.check()
    torch.set_num_threads(1)  # the batches are too small to share between threads
    with _SEEDING:
        torch.manual_seed(seed)
        network = build_network(settings)
    fit_x, fit_y = torch.from_numpy(data.fit_x), torch.from_numpy(data.fit_y)
    stop_x, stop_y = torch.from_numpy(data.stop_x), torch.from_numpy(data.stop_y)
    weights = [p for p in network.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(weights, lr=learning_rate, eps=1e-7)
    mse = torch.nn.functional.mse_loss
    best, best_epoch, best_state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        total = 0.0
        for x, y in zip(fit_x.split(settings.batch), fit_y.split(settings.batch)):
            optimiser.zero_grad(set_to_none=True)
            loss = mse(network(x), y)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(y)
        with torch.no_grad():
            stopping = mse(network(stop_x), stop_y).item()
        if not math.isfinite(stopping):
            raise ValueError("The training diverged. Lower the learning rate.")
        yield epoch, total / len(fit_y), stopping
        if stopping < best:
            best, best_epoch = stopping, epoch
            best_state = {name: value.clone() for name, value in network.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    network.load_state_dict(best_state)
    with torch.no_grad():
        scaled = network(torch.from_numpy(data.all_x)).numpy()
    yield Fitted(best_epoch, best, scaled)


# ----------------------------------------------------------------- evaluation
@dataclass(frozen=True)
class Score:
    """Errors of one forecast over the test days."""

    rmse: float
    mae: float
    wmape: float
    r2: float


def score(actual: np.ndarray, forecast: np.ndarray) -> Score:
    r"""The four measures of upstream's evaluation table.

    .. math::

        \mathrm{RMSE} = \sqrt{\tfrac1n\sum_t e_t^2}, \quad
        \mathrm{MAE} = \tfrac1n\sum_t |e_t|, \quad
        \mathrm{wMAPE} = 100\,\frac{\sum_t |e_t|}{\sum_t |q_t|}, \quad
        R^2 = 1 - \frac{\sum_t e_t^2}{\sum_t (q_t - \bar q)^2}

    where:

    - :math:`e_t = q_t - \hat q_t`: the error of day :math:`t`
    - :math:`\bar q`: the mean oil volume of the :math:`n` test days
    """
    error = actual - forecast
    squares, volume = float((error**2).sum()), float(np.abs(actual).sum())
    spread = float(((actual - actual.mean()) ** 2).sum())
    return Score(
        rmse=math.sqrt(squares / len(actual)),
        mae=float(np.abs(error).mean()),
        wmape=100 * float(np.abs(error).sum()) / volume if volume else 0.0,
        r2=1 - squares / spread if spread else 0.0,
    )


def ensemble_weight(actual: np.ndarray, tcn: np.ndarray, lstm: np.ndarray) -> float:
    r"""The TCN weight with the lowest squared error, in closed form.

    .. math::

        w = \operatorname{clip}\!\left(\frac{\sum_t (q_t - \hat q_t^{\mathrm{LSTM}})\,\delta_t}{\sum_t \delta_t^2},\, 0,\, 1\right),
        \qquad \delta_t = \hat q_t^{\mathrm{TCN}} - \hat q_t^{\mathrm{LSTM}}

    where:

    - :math:`\delta_t`: the difference between the two forecasts

    Upstream searches a 100 by 100 grid of weight pairs for the same minimum.
    """
    gap = tcn - lstm
    power = float((gap**2).sum())
    return 0.5 if power == 0 else float(np.clip(((actual - lstm) * gap).sum() / power, 0.0, 1.0))


# ---------------------------------------------------------- genetic algorithm
BITS = 16

#: Upstream's search ranges, per network and hyperparameter.
BOUNDS: dict[str, dict[str, tuple[int, int]]] = {
    "lstm": {"layers": (1, 2), "neurons": (4, 200), "batch": (2, 8), "window": (2, 12)},
    "tcn": {
        "filters_1": (3, 15),
        "filters_2": (3, 15),
        "filters_3": (3, 15),
        "batch": (2, 4),
        "window": (2, 12),
    },
}
LONGEST_SEARCH_WINDOW = 12


def decode(network: str, bits: np.ndarray) -> Settings:
    r"""Read a bitstring as hyperparameters, 16 bits per value.

    .. math::

        v = \operatorname{round}\!\left(v_{\min} + \frac{m}{2^{16}}\,(v_{\max} - v_{\min})\right)

    where:

    - :math:`m`: the integer in the 16 bits of the hyperparameter
    - :math:`v_{\min}`, :math:`v_{\max}`: the bounds of the hyperparameter in :data:`BOUNDS`
    """
    values = {}
    for index, (name, (low, high)) in enumerate(BOUNDS[network].items()):
        gene = bits[index * BITS : (index + 1) * BITS]
        integer = int("".join(str(int(bit)) for bit in gene), 2)
        values[name] = int(np.round(low + integer / 2**BITS * (high - low)))
    return LstmSettings(**values) if network == "lstm" else TcnSettings(**values)


def next_generation(
    population: list[np.ndarray],
    losses: list[float],
    crossover_rate: float,
    mutation_rate: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Tournaments of three, one-point crossover and bit-flip mutation, as upstream."""

    def tournament() -> np.ndarray:
        entrants = rng.integers(0, len(population), 3)
        return population[min(entrants, key=lambda index: losses[index])]

    children: list[np.ndarray] = []
    while len(children) < len(population):
        first, second = tournament().copy(), tournament().copy()
        if rng.random() < crossover_rate:
            point = int(rng.integers(1, len(first) - 2))
            first[point:], second[point:] = second[point:].copy(), first[point:].copy()
        for child in (first, second):
            flips = rng.random(len(child)) < mutation_rate
            child[flips] = 1 - child[flips]
            children.append(child)
    return children[: len(population)]


@dataclass(frozen=True)
class Candidate:
    """One evaluated set of hyperparameters."""

    generation: int
    number: int
    settings: Settings
    loss: float
    best: Settings
    best_loss: float


def genetic_search(
    history: History,
    network: str,
    *,
    population: int = 6,
    generations: int = 3,
    epochs: int = 60,
    patience: int = 10,
    learning_rate: float = 1e-4,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.1,
    seed: int = 1234,
) -> Iterator[Candidate]:
    """Search :data:`BOUNDS` for the lowest validation loss, one candidate at a time.

    The test days take no part in the search. Repeated candidates reuse
    their first loss.
    """
    split = split_days(len(history), LONGEST_SEARCH_WINDOW)
    rng = np.random.default_rng(seed)
    length = BITS * len(BOUNDS[network])
    pool = [rng.integers(0, 2, length) for _ in range(population)]
    known: dict[Settings, float] = {}
    best: Settings | None = None
    number = 0
    for generation in range(1, generations + 1):
        losses = []
        for bits in pool:
            settings = decode(network, bits)
            if settings not in known:
                data = make_windows(history, settings.window, split)
                run = fit_network(
                    settings, data, epochs=epochs, patience=patience, learning_rate=learning_rate, seed=seed
                )
                known[settings] = next(item.loss for item in run if isinstance(item, Fitted))
            losses.append(known[settings])
            if best is None or known[settings] < known[best]:
                best = settings
            number += 1
            yield Candidate(generation, number, settings, known[settings], best, known[best])
        pool = next_generation(pool, losses, crossover_rate, mutation_rate, rng)
