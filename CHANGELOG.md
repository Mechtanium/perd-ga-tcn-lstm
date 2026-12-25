# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Daily history**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `train` and `search` accept the file as the new optional parameter `data` and read it from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First version as a PERD workflow, ported from the GA-TCN-LSTM notebooks of Ashraf Alaghbari.
- The networks run on PyTorch instead of TensorFlow 2.12, a release without wheels for Python 3.12.
- The test days no longer choose the epoch, the hyperparameters or the ensemble weight. An option restores the original scoring.
- A naive benchmark stands beside the scores of the networks.
