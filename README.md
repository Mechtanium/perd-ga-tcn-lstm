# GA-TCN-LSTM oil rate forecast

This [PERD](https://perd.app) workflow forecasts the daily oil volume of a well one day ahead. It adapts the [GA-TCN-LSTM notebooks](https://github.com/ashrafalaghbari/GA-TCN-LSTM) of Ashraf Alaghbari, the code of the preprint [Multivariate Time Series Forecasting of Oil Production Based on Ensemble Deep Learning and Genetic Algorithm](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4460174). The original README is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the original notebooks and data keep their folders.

## Method

A temporal convolutional network (TCN) and a long short-term memory network (LSTM) read the same sliding window of past days. Their inputs are the oil volume, the gas volume and an operating term, the product of the on-stream hours, the choke opening and a countdown of days. The operating term belongs to the following day, so the forecast assumes a known operating plan. A weighted average combines the two networks, and a genetic algorithm searches their hyperparameters.

## Operations

| Operation | Purpose | Answers |
| --- | --- | --- |
| `train` | Fits both networks and scores the ensemble on the test days | A stream of training losses, scores and daily forecasts |
| `search` | Runs the genetic algorithm for one network | A stream of candidates with their validation loss |

The page runs both operations, charts their answers, copies the best hyperparameters of a search into the settings and exports the forecasts as a CSV file.

## Input data

The workflow opens with the bundled history of Volve well 15/9-F-14, from January 2010 to March 2015. Other wells need a table with one row per day, in date order, with at least 120 days.

| Column | Content |
| --- | --- |
| `DATEPRD` | Date, as 2010-01-31 |
| `ON_STREAM_HRS` | Hours on stream |
| `AVG_CHOKE_SIZE_P` | Choke opening, in percent |
| `BORE_GAS_VOL` | Gas volume, in standard cubic feet |
| `BORE_OIL_VOL` | Oil volume, in barrels |

## A file of your own

On the page, choose **My file** and press **Daily history**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"DATEPRD": "2010-01-31", "ON_STREAM_HRS": 24, "AVG_CHOKE_SIZE_P": 41.5, "BORE_GAS_VOL": 812000, "BORE_OIL_VOL": 5120}, ...]`. `python tools/to_json.py table.csv` turns a CSV file into one. In a call from Python, pass a connected file as `data`, or CSV text as `table`.

## Accuracy on the bundled well

The scores cover the last 380 days of the history. Ranges span five random seeds at the default settings.

| Forecast | RMSE, bbl | MAE, bbl | wMAPE, % | R² |
| --- | --- | --- | --- | --- |
| Ensemble, test days held out (default) | 234 to 285 | 145 to 212 | 6.3 to 9.3 | 0.85 to 0.90 |
| Ensemble, original scoring | 206 to 218 | 118 to 128 | 5.2 to 5.6 | 0.91 to 0.92 |
| Published result of the notebooks | 199 | 117 | 5.1 | 0.93 |
| Naive benchmark | 315 | 139 | 6.1 | 0.81 |

The naive benchmark multiplies the latest hourly oil rate by the planned hours of the day. On held-out days the ensemble has a lower RMSE than the benchmark for all five seeds, but a higher MAE. The difference lies in the type of day. The table separates the 304 steady days, with at least 23.5 hours on stream on the day and the two days before it, from the 76 days around shut-ins and restarts.

| Test days | Ensemble RMSE, bbl | Naive RMSE, bbl | Ensemble MAE, bbl | Naive MAE, bbl |
| --- | --- | --- | --- | --- |
| Steady (304) | 159 to 231 | 143 | 103 to 183 | 69 |
| Around shut-ins and restarts (76) | 417 to 441 | 643 | 314 to 331 | 418 |

The ensemble is therefore useful around interruptions, and the benchmark is the better forecast during steady production.

## Differences from the notebooks

- **Framework.** The networks run on PyTorch, because the TensorFlow 2.12 of the notebooks has no release for the Python 3.12 of PERD. The layer shapes, the initial weights, the batch order and the optimiser settings follow the notebooks.
- **Held-out test days.** The notebooks use the test days to stop the training, rank the hyperparameters and weight the ensemble, so their scores are optimistic for new days. This workflow takes separate validation days from the end of the training period. The option **Score as in the original notebook** restores the original procedure.
- **Scaling.** The inputs are scaled to the range of the fit days alone.
- **Random numbers.** The genetic algorithm draws from its own generator, while the notebooks reset the shared one during the evaluation of candidates.

## Limits

The workflow tests one-day-ahead forecasts on recorded history. It does not forecast beyond the last day of the table, because the countdown of days reaches its end there.

## Local tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install "perd-worker[page]" pytest -r requirements.txt
pytest
```

The suite takes about a minute, mostly for a test that reproduces the TCN score of the notebook.

## Licence and credits

The code is under the MIT licence of the original repository, copyright 2023 Ashraf Alaghbari, in [license](license). The Volve production data comes from Equinor and the former Volve licence partners, and [Equinor's terms for the data set](https://www.equinor.com/energy/volve-data-sharing) apply to it separately from the MIT licence.
