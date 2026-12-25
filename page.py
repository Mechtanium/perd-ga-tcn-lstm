"""The page of the GA-TCN-LSTM workflow, with the data and settings on the left.

The Forecast tab runs ``train`` and compares the ensemble with a naive
benchmark on the test days. The Search tab runs ``search`` and copies its best
hyperparameters into the sidebar.
"""

import csv
import io
import json

import perdlit as pl

import gatcnlstm as g
from user_files import read_once
from workflow import search, train

state = pl.session_state

LSTM_FIELDS = [("layers", "Layers", 1, 4), ("neurons", "Neurons", 1, 512)]
TCN_FIELDS = [(f"filters_{n}", f"Filters {n}", 1, 256) for n in (1, 2, 3)]
COMMON_FIELDS = [("batch", "Batch size", 1, 1024), ("window", "Window (days)", 2, g.MAX_WINDOW)]


def network_inputs(prefix: str, fields: list, defaults: g.Settings) -> dict:
    """The inputs of one network, as keyword arguments of ``train``."""
    return {
        f"{prefix}_{name}": pl.number_input(
            label, low, high, getattr(defaults, name), 1, key=f"{prefix}_{name}"
        )
        for name, label, low, high in fields + COMMON_FIELDS
    }


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The charts fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


def rows_of(run: pl.Run, kind: str) -> list:
    return [row for row in run.outputs if isinstance(row, (list, tuple)) and row[0] == kind]


def forecast_csv(run: pl.Run) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["date", "split", "actual_bbl", "ga_tcn_lstm_bbl", "lstm_bbl", "tcn_bbl", "naive_bbl"])
    for _, _, *volumes, split, day in rows_of(run, "day"):
        writer.writerow([day, split, *(f"{volume:.2f}" for volume in volumes)])
    return out.getvalue().encode()


# --------------------------------------------------------------------- sidebar
data, history, problem = None, None, None
with pl.sidebar:
    pl.header("Well history")
    source = pl.radio("Source", ["Volve 15/9-F-14", "My file"], key="source")
    if source == "My file":
        data = pl.get_data(
            "Daily history", type="json", key="data", help=f"A list of records with the fields {', '.join(g.COLUMNS)}, one per day. tools/to_json.py in the workflow's repository makes one from a CSV file."
        )
        if data is not None:
            history, problem = read_once(pl.session_state, data, g.read_history)
    else:
        history = g.sample_history()

    pl.header("Training")
    epochs = pl.number_input("Maximum epochs", 1, 2000, 500, 10, key="epochs")
    patience = pl.number_input(
        "Patience (epochs)", 1, 2000, 20, 1, key="patience", help="Training stops after this many epochs without progress."
    )
    learning_rate = pl.number_input("Learning rate", 0.000001, 0.1, 0.0001, 0.0001, key="learning_rate")
    seed = pl.number_input("Random seed", 0, 2**31 - 1, 1234, 1, key="seed")
    upstream_protocol = pl.checkbox(
        "Score as in the original notebook",
        False,
        key="upstream_protocol",
        help="The test days then also choose the epoch and the ensemble weight, so the scores are optimistic.",
    )
    with pl.expander("LSTM"):
        lstm = network_inputs("lstm", LSTM_FIELDS, g.LstmSettings())
    with pl.expander("TCN"):
        tcn = network_inputs("tcn", TCN_FIELDS, g.TcnSettings())

# ------------------------------------------------------------------------ page
pl.title("GA-TCN-LSTM oil rate forecast")
pl.markdown(
    "One-day-ahead forecasts of a well's **daily oil volume** from its recent oil and gas volumes and the next day's "
    "planned on-stream hours and choke opening. A temporal convolutional network and an LSTM forecast side by side, "
    "and a weighted average combines them."
)
if problem:
    pl.markdown(f"**The file cannot be used.** {problem}")
elif history is None:
    pl.caption("Choose a file with Daily history in the sidebar to begin.")

forecast_tab, search_tab, data_tab = pl.tabs(["Forecast", "Hyperparameter search", "Data"], key="tabs")

with forecast_tab:
    run = pl.button(
        "Train and forecast",
        callable=train,
        kwargs={
            **({} if data is None else {"data": data}),
            **lstm,
            **tcn,
            "epochs": epochs,
            "patience": patience,
            "learning_rate": learning_rate,
            "seed": seed,
            "upstream_protocol": upstream_protocol,
        },
        key="train",
        disabled=history is None,
    )
    run_line(run, "Training takes one to two minutes with the default settings.")

    columns = pl.columns(4)
    best = [(0, "score"), (7, g.ENSEMBLE)]
    naive = [(0, "score"), (7, g.NAIVE)]
    columns[0].metric("Ensemble RMSE (bbl)", run, field=2, fmt=".0f", where=best)
    columns[1].metric("Naive RMSE (bbl)", run, field=2, fmt=".0f", where=naive)
    columns[2].metric("Ensemble wMAPE (%)", run, field=4, fmt=".1f", where=best)
    columns[3].metric("Naive wMAPE (%)", run, field=4, fmt=".1f", where=naive)
    pl.caption(
        "Scores over the test days, the last 20 % of the history. The naive benchmark multiplies the last hourly rate "
        "by the planned hours, so a useful model has to beat it."
    )

    pl.subheader("Test days")
    pl.line_chart(
        run,
        x=1,
        y=[6, 3, 2],
        where=[(0, "day"), (7, "test")],
        labels=["Day", "Oil (bbl/day)"],
        legend=["Naive", "GA-TCN-LSTM", "Actual"],
        height=320,
        key="test_days",
    )
    pl.subheader("Scores of the individual models")
    pl.feed(
        run,
        fields=[7, 2, 3, 4, 5, 6],
        labels=["Model", "RMSE (bbl)", "MAE (bbl)", "wMAPE (%)", "R²", "Ensemble weight"],
        where=(0, "score"),
        height=200,
        key="scores",
        empty="The scores appear after the training.",
    )
    pl.subheader("Whole history")
    days = rows_of(run, "day") if run.state == "done" else []
    marks = [
        (next(row[1] for row in days if row[7] == split), split)
        for split in ("validation", "test")
        if any(row[7] == split for row in days)
    ]
    pl.line_chart(
        run,
        x=1,
        y=[2, 3],
        where=(0, "day"),
        labels=["Day", "Oil (bbl/day)"],
        legend=["Actual", "GA-TCN-LSTM"],
        x_marks=marks or None,
        key="all_days",
    )
    pl.subheader("Training loss")
    for column, name in zip(pl.columns(2), (g.LSTM_NAME, g.TCN_NAME)):
        with column:
            pl.caption(name)
            pl.line_chart(
                run,
                x=1,
                y=[2, 3],
                where=[(0, "loss"), (7, name)],
                labels=["Epoch", "Scaled MSE"],
                legend=["Fit", "Test" if upstream_protocol else "Validation"],
                y_scale="log",
                key=f"loss_{name}",
            )
    if days:
        pl.download(
            "Download the forecasts", lambda: forecast_csv(run), filename="forecast.csv", mime="text/csv", key="csv"
        )

with search_tab:
    pl.markdown(
        "The genetic algorithm breeds hyperparameters over a few generations and ranks them by validation loss. "
        "The original study bred 20 candidates over 10 generations with up to 500 epochs, a far longer search."
    )
    a, b, c, d = pl.columns(4)
    network = a.selectbox("Network", ["tcn", "lstm"], key="network")
    population = b.number_input("Candidates", 2, 100, 6, 1, key="population")
    generations = c.number_input("Generations", 1, 100, 3, 1, key="generations")
    search_epochs = d.number_input("Epochs", 1, 2000, 60, 10, key="search_epochs")
    found = pl.button(
        "Search",
        callable=search,
        kwargs={
            "network": network,
            **({} if data is None else {"data": data}),
            "population": population,
            "generations": generations,
            "epochs": search_epochs,
            "learning_rate": learning_rate,
            "seed": seed,
        },
        key="search",
        deadline_s=24 * 3600,
        disabled=history is None,
    )
    run_line(found, "The default search trains up to 18 networks and takes 10 to 20 minutes.")
    pl.progress(found, total=population * generations, field=0)
    pl.metric("Best validation loss", found, field=3, fmt=".6f")
    pl.line_chart(
        found, x=0, y=[2, 3], labels=["Candidate", "Scaled MSE"], legend=["Candidate", "Best so far"], key="ga"
    )
    if found.state == "done" and found.outputs:
        best_settings = json.loads(found.last[5])
        kind = "lstm" if "neurons" in best_settings else "tcn"
        pl.json(best_settings)
        if pl.action(f"Use these {kind.upper()} settings", icon="check", key="apply"):
            for name, value in best_settings.items():
                pl.set_value(f"{kind}_{name}", value)
            pl.set_value("tabs", "Forecast")
            pl.rerun()
    pl.feed(
        found, fields=[0, 1, 2, 4], labels=["Candidate", "Generation", "Validation loss", "Settings"], key="candidates"
    )

with data_tab:
    if history is not None:
        a, b, c = pl.columns(3)
        a.metric("Days", len(history))
        b.metric("First day", history.dates[0])
        c.metric("Last day", history.dates[-1])
        step = max(1, len(history) // 1000)
        shown = range(0, len(history), step)
        for title, unit, values in (
            ("Oil", "bbl/day", history.oil),
            ("Gas", "scf/day", history.gas),
            ("On-stream hours", "h", history.hours),
            ("Choke opening", "%", history.choke),
        ):
            pl.caption(f"{title} ({unit})")
            pl.line_chart(
                [(i, float(values[i])) for i in shown], labels=["Day", unit], height=170, key=f"data_{title}"
            )
    if source != "My file":
        pl.caption("Volve data credited to Equinor and the former Volve licence partners, under Equinor's terms for the data set.")
