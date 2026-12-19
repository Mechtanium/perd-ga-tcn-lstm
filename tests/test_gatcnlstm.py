"""The method, checked against the original notebook and against leakage."""

import math

import numpy as np
import pytest

import gatcnlstm as g


def table(days=150, **changes):
    header = ",".join(g.COLUMNS)
    rows = [
        [str(np.datetime64("2020-01-01") + i), 24.0, 40.0 + i % 5, 5000.0 - 10 * i, 1000.0 - 3 * i]
        for i in range(days)
    ]
    for line, (column, value) in changes.items():
        rows[int(line[1:])][column] = value
    return "\n".join([header, *(",".join(map(str, row)) for row in rows)])


def test_the_bundled_history_is_upstreams():
    history = g.sample_history()
    assert len(history) == 1908
    assert (history.dates[0], history.dates[-1]) == ("2010-01-01", "2015-03-23")


@pytest.mark.parametrize(
    "text, message",
    [
        ("a,b\n1,2", "no column DATEPRD"),
        (table(50), "at least 120"),
        (table(r3=(0, "soon")), "Line 5: DATEPRD"),
        (table(r3=(0, "2019-01-01")), "dates must increase"),
        (table(r3=(4, "")), "Line 5: BORE_OIL_VOL"),
        (table(r3=(1, -1)), "Line 5: ON_STREAM_HRS"),
        (table(r3=(4, "nan")), "Line 5: BORE_OIL_VOL"),
    ],
)
def test_a_bad_table_names_its_problem(text, message):
    with pytest.raises(ValueError, match=message):
        g.read_history(text)


def test_the_test_days_are_upstreams():
    split = g.split_days(1908, 10, upstream_protocol=True)
    assert (split.test - split.start, split.end - split.test) == (1517, 380)


@pytest.mark.parametrize("window", [2, 9, 12, 60])
def test_all_windows_hold_out_the_same_days(window):
    split = g.split_days(1908, window)
    assert (split.validation, split.test, split.end) == (1223, 1527, 1907)


def test_a_window_holds_the_past_volumes_and_the_plan_of_the_target_day():
    history = g.read_history(table())
    split = g.split_days(len(history), 4)
    data = g.make_windows(history, 4, split)
    rows = g.features(history)
    low, span = rows[: split.validation].min(0), np.ptp(rows[: split.validation], axis=0)
    first = data.all_x[0] * span + low
    target = split.start
    assert first[-1, 0] == pytest.approx(history.hours[target] * history.choke[target] * (len(history) - target), rel=1e-5)
    assert first[:, 2] == pytest.approx(history.oil[target - 4 : target], rel=1e-5)
    assert data.barrels(data.fit_y[0]) == pytest.approx(history.oil[target], rel=1e-5)


def test_the_test_days_do_not_reach_the_training():
    history = g.sample_history()
    split = g.split_days(len(history), 10)
    oil, gas = history.oil.copy(), history.gas.copy()
    oil[split.test :] *= 7
    gas[split.test :] += 1e6
    changed = g.History(history.dates, history.hours, history.choke, gas, oil)
    before, after = (g.make_windows(h, 10, split) for h in (history, changed))
    for name in ("fit_x", "fit_y", "stop_x", "stop_y"):
        assert np.array_equal(getattr(before, name), getattr(after, name)), name


def test_the_naive_forecast_scales_the_last_rate_by_the_planned_hours():
    ones = np.ones(4)
    history = g.History(("a", "b", "c", "d"), np.array([24.0, 12, 0, 24]), ones, ones, np.array([240.0, 60, 0, 90]))
    assert g.naive_forecast(history) == pytest.approx([0, 120, 0, 120])


def test_the_ensemble_weight_is_the_grid_optimum():
    rng = np.random.default_rng(0)
    actual = rng.normal(size=200)
    tcn, lstm = actual + rng.normal(size=200), actual + 0.6 * rng.normal(size=200)
    grid = np.linspace(0, 1, 1001)
    errors = [((actual - w * tcn - (1 - w) * lstm) ** 2).sum() for w in grid]
    assert g.ensemble_weight(actual, tcn, lstm) == pytest.approx(grid[int(np.argmin(errors))], abs=1e-3)
    assert g.ensemble_weight(actual, tcn, tcn) == 0.5


def test_the_scores_of_a_perfect_and_a_mean_forecast():
    actual = np.array([1.0, 2, 3])
    perfect, mean = g.score(actual, actual), g.score(actual, np.full(3, 2.0))
    assert (perfect.rmse, perfect.wmape, perfect.r2) == (0, 0, 1)
    assert (mean.rmse, mean.r2) == (pytest.approx(math.sqrt(2 / 3)), 0)


def test_the_networks_have_upstreams_sizes():
    sizes = [
        sum(p.numel() for p in g.build_network(s).parameters() if p.requires_grad)
        for s in (g.LstmSettings(), g.TcnSettings())
    ]
    assert sizes == [19_653, 585]  # model.summary() in the notebook


def test_the_genes_decode_within_the_bounds():
    for network, bounds in g.BOUNDS.items():
        length = g.BITS * len(bounds)
        assert all(getattr(g.decode(network, np.zeros(length)), n) == low for n, (low, _) in bounds.items())
        assert all(getattr(g.decode(network, np.ones(length)), n) == high for n, (_, high) in bounds.items())


def test_a_generation_keeps_its_size_and_its_parents():
    rng = np.random.default_rng(0)
    parents = [rng.integers(0, 2, 32) for _ in range(5)]
    copies = [p.copy() for p in parents]
    children = g.next_generation(parents, [5, 4, 3, 2, 1], 1.0, 0.5, rng)
    assert len(children) == 5 and all(set(np.unique(c)) <= {0, 1} for c in children)
    assert all(np.array_equal(a, b) for a, b in zip(parents, copies))


def test_the_port_reproduces_the_notebook_under_its_protocol():
    """The notebook's TCN scores an RMSE of 201 bbl, and 213 bbl in the README's table."""
    history = g.sample_history()
    split = g.split_days(len(history), 10, upstream_protocol=True)
    data = g.make_windows(history, 9, split, upstream_protocol=True)
    *_, fitted = g.fit_network(g.TcnSettings(), data)
    test = slice(split.test - split.start, None)
    result = g.score(history.oil[split.test : split.end], data.barrels(fitted.scaled)[test])
    assert 190 < result.rmse < 235
    assert result.r2 > 0.89
