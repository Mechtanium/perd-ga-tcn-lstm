# Changelog

## 0.1.0

- First version as a PERD workflow, ported from the GA-TCN-LSTM notebooks of Ashraf Alaghbari.
- The networks run on PyTorch instead of TensorFlow 2.12, a release without wheels for Python 3.12.
- The test days no longer choose the epoch, the hyperparameters or the ensemble weight. An option restores the original scoring.
- A naive benchmark stands beside the scores of the networks.
