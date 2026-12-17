# Dataset: EEG Eye State

`eeg-headset.csv` — 14,980 rows × 15 columns, one continuous 117-s recording of one subject.

| Item | Value |
|---|---|
| Source | Roesler, O. (2013). *EEG Eye State* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J |
| Copy used here | Kaggle mirror `ppb00x/eeg-neuroheadset` ("EEG & EYE"), file `eeg-headset.csv` |
| License | CC BY 4.0 (UCI). Redistributed here unchanged, with attribution. |
| Device | Emotiv EEG Neuroheadset (EPOC), 14 channels, 128 Hz |
| Columns | `AF3, F7, F3, FC5, T7, P, O1, O2, P8, T8, FC6, F4, F8, AF4, eye_state` (`P` is P7 in UCI) |
| Labels | `eye_state`: two codes (1/2 in this copy); the majority code is *eyes open* (55.12%). Labels were added from video. |
| SHA-256 | `15996fffe9f5e9200bc36b08aaa28b1451f69e822363b2897744b4c8674ff185` |

Known issues (see `notebooks/01_EDA.ipynb`):

- Four transmission-error rows (898, 10386, 11509, 13179) have robust z-scores of 228 or more. `src/data.py` replaces
  each with the mean of its two neighbours.
- The file states no amplitude unit. The values are read as microvolts, following the device specification.
- The labels trail the eyes by about 0.3 s and leave out at least six blinks.

If you replace the file, keep the same name and column layout; `src/data.py` validates the columns on load.
