# Artifact-Robust Detection and Edge-Based Timing of Eye Events from Forehead Electrodes Toward Helmet-Based Drowsiness Monitoring

Authors:
1. Ichsan Ali Darmawan
2. M. Hanan Zakian Farkhani
3. Gholam Naswar Samsu

*Short title:* **FORTE (Forehead-Referenced Robust Threshold with Edge timing)**

> **Abstract.** Helmets that read eye blinks can warn soldiers, drivers and machine operators of drowsiness without a
> camera, but their value depends on finding every blink and timing it correctly. We propose FORTE, a redesign of the eye
> channel of a published army helmet prototype (Kim et al., 2009). The published design places its eye electrodes at the
> temple and jaw, sets its threshold at 80% of the largest deflection of the whole recording, and measures reopening time
> between two signal peaks. We explore a public 117-s, 14-channel headset recording to locate the eye signal, then test one
> change for each of the three weaknesses. The steady signal carries no usable eye-state information (balanced accuracy
> 0.521, p = 0.39), whereas changes of eye state produce a deflection at the two electrodes above the eyes that fades with
> distance from the eyes (Spearman rho = -0.82, p = 0.0004). On glitch-repaired data, FORTE finds 15 of 22 eye events with 5
> false alarms (F1 0.71), against 2 of 22 (F1 0.15) for our re-implementation of the published rule at the left temple. A
> movement artifact five times the size of an eye event reduces the recall of both maximum-based rules to zero, while the
> robust threshold keeps 0.68. In simulation, the published reopening time grows by 0.48 ms per extra millisecond of closure
> and the edge-based measure by 0.03 ms. The evidence comes from one alert person, so the benefit for drowsiness detection
> remains a hypothesis.

**Keywords:** eye blink detection, electrooculography, EEG headset, smart helmet, drowsiness monitoring, robust threshold,
artifact robustness, blink timing.

---

## Key results

| Question | Finding |
|---|---|
| Can the eye state be read from the steady signal? | **No.** Balanced accuracy 0.521 on held-out time blocks (p = 0.39). Alpha does not rise when the eyes close. |
| Why do others report about 97%? | **Random splits leak.** 5-NN scores 0.962 on a random split and 0.531 on contiguous blocks. |
| Where is the eye signal? | **Above the eyes.** Event size 4.07 at AF3 and 4.04 at AF4 (median \|z\|), fading with distance (rho = -0.82, p = 0.0004). |
| How good are the camera labels? | They trail the eyes by about 0.3 s. After alignment the scatter is 35 ms at closures and 82 ms at openings. They miss at least six blinks. |
| Change 1, electrode site | Closing step **6.12** for the forehead against the side pads, 0.52 at the left temple. |
| Change 2, threshold | On the forehead mean, F1 **0.67** (15 of 22) against 0.37 (5 of 22) for the published rule. After a 5x movement bump, recall **0.68** against 0. |
| Change 3, timing | Per extra ms of closure, the published reopening time grows by 0.48 ms, the edge measure by **0.03 ms**. |
| All together (FORTE) | **15 of 22 events, 5 false alarms, F1 0.71**, against 2 of 22 and F1 0.15. |
| Above chance? | F1 0.64 with a fixed k = 8 against a null 95th percentile of 0.23 (p = 0.001, 1,000 label shifts). |

**What is not shown:** any effect on drowsiness detection, anything beyond one alert person, one session and one headset, and
a comparison with the helmet's real temple-to-jaw channel (the recording has no jaw electrode).

## Overall findings and verdict

### What each change adds (notebook 02, section 8)

| Site | Rule | Found | False alarms | F1 |
|---|---|---|---|---|
| left temple | published, 0.8 x max | 2 of 22 | 2 | 0.15 |
| left temple | running threshold | 13 of 22 | 12 | 0.55 |
| above the eyes | published, 0.8 x max | 5 of 22 | 0 | 0.37 |
| above the eyes | running threshold | 15 of 22 | 8 | 0.67 |
| above the eyes, side reference | published, 0.8 x max | 4 of 22 | 1 | 0.30 |
| **above the eyes, side reference** | **running threshold (FORTE)** | **15 of 22** | **5** | **0.71** |

F1 values of the running threshold use a sensitivity k chosen on five time blocks and scored on the sixth.

### Verdict on the claims (notebook 03)

| Claim | Evidence | Verdict |
|---|---|---|
| C1. AF3 and AF4 carry the largest eye-event signal | First two places in eight analyses; in the top two in 87% and 97% of bootstrap resamples | **Supported** (this recording) |
| C2. The steady signal reveals open or closed eyes | Balanced accuracy 0.521, p = 0.39 | **Not supported** |
| C3. The running threshold survives artifacts, maximum-based rules do not | Recall 0.65 or more at every artifact size; both maximum rules reach 0 | **Supported** |
| C4. The running threshold beats every maximum rule on clean data | 0.5 x max reaches F1 0.71 on the forehead mean, ours 0.67 | **Not supported** |
| C5. The detector beats chance | p = 0.001 against shifted labels | **Supported** |
| C6. The published reopening time mixes closure length with lid speed | Slope 0.48 against 0.03 in simulation on real noise | **Supported** (simulation) |
| C7. Reopening is slower than closing in this person | 7 of 9 blinks, p = 0.18 | **Tendency** |
| C8. Temple sites suffer more muscle noise | 20 to 40 Hz power is not higher there | **Not supported** (quiet recording) |
| C9. FORTE improves drowsiness detection | No drowsiness in the data | **Not testable here** |

### Two points to keep in mind

- **The sensitivity k belongs to a montage.** Held-out blocks chose k = 7 or 8 for the AF3/AF4 mean, and k = 10 in all six
  blocks for AF3/AF4 minus T7/T8. With k = 8 the final montage gives F1 0.64 instead of 0.71. `improved_eye_events` uses 10.
- **The case for the running threshold is robustness, not clean-data F1.** A re-tuned 0.5 x max rule matches it on clean data
  and fails after one large artifact.

### Tuning and overfitting (notebook 03, section 6)

| Model | Training | Held out |
|---|---|---|
| FORTE, one tuned value (k) | F1 0.70 (mean over folds) | F1 0.71 (pooled) |
| Logistic regression on the steady signal, balanced accuracy | 0.804 | 0.521 |
| 5-NN on single samples, accuracy | 0.962 (random split) | 0.531 (time blocks) |

FORTE shows no gap, but its design was developed on this recording, and only new recordings can remove that concern.

## Repository structure

```
eeg-eye-state-transitions/
├── dataset/
│   ├── eeg-headset.csv              # UCI EEG Eye State (Kaggle mirror ppb00x/eeg-neuroheadset), CC BY 4.0
│   └── README.md                    # provenance, license, checksum, known issues
├── notebooks/
│   ├── 01_EDA.ipynb                 # full EDA: quality, distributions, episodes, steady signal, eye events, labels
│   ├── 02_Helmet_Improvements.ipynb # published prototype, its gaps, and the three changes (site, threshold, timing)
│   └── 03_Validation.ipynb          # integrity, robustness, chance, sensitivity, overfitting, limits
├── src/                             # shared code used by the notebooks
│   ├── config.py                    # paths, sampling rate, sensor positions, protocol constants, colours
│   ├── data.py                      # loading, validation and glitch repair; episodes and label changes
│   ├── signals.py                   # filters, event steps, edges, blinks and their phases
│   ├── detectors.py                 # published rule, running threshold, montages, improved_eye_events
│   ├── evaluation.py                # blocked folds, event matching and scoring, nested choice of k
│   ├── simulation.py                # artifact stress test, blinks with known phases
│   ├── plotting.py                  # figure style (stacked panels, exact value labels)
│   └── io_utils.py                  # saving tables, passing values between notebooks
├── figures/                         # every figure, saved as PNG by the notebooks (prefix = notebook)
├── results/                         # every table, saved as CSV/JSON by the notebooks (prefix = notebook)
├── tools/
│   ├── build_notebooks.py           # (re)generates the notebooks from the specifications
│   ├── run_notebooks.py             # executes the notebooks in order and saves their outputs
│   ├── validate_results.py          # checks a local run against the reference numbers
│   └── nb01_eda.py, nb02_improvements.py, nb03_validation.py, nbtools.py   # notebook specifications
├── requirements.txt
└── README.md
```

## How to run locally

Requirements: Python 3.10+ (tested on 3.12.6, Windows 11, CPU only). No GPU or internet access is needed after the install,
the data are in `dataset/`.

```powershell
cd eeg-eye-state-transitions
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run everything (one to two minutes) and check the numbers:

```powershell
python tools/run_notebooks.py
```

```powershell
python tools/validate_results.py
```

Or open the notebooks interactively. Run them in the order 01, 02, 03, because each one reads `results/0X_carry.json` from
the notebook before it:

```powershell
jupyter lab notebooks
```

To change a notebook, edit its specification in `tools/nb0*_*.py` and regenerate with `python tools/build_notebooks.py`
(this overwrites the notebooks without outputs), then run them again.

Use the detector on another recording with the same columns:

```python
from src.detectors import improved_eye_events
events, repaired_rows = improved_eye_events(frame)   # time, closing or reopening, edge duration and size
```

**Reproducibility.** All randomness is seeded, and the random stream continues from one notebook to the next, so the numbers
equal those in the paper and the slides. `tools/validate_results.py` runs 40 checks.

## Method in brief

1. **Repair.** Isolated rows with a robust |z| above 20 (four in this file) are replaced by the mean of their neighbours.
2. **Explore.** Distributions, correlation, episodes, spectra, steady-state decoding on time blocks, event-locked averages.
3. **Re-implement** the published chain: 0.5-Hz high-pass, 0.1-s smoothing, 4-Hz low-pass, slope, 0.8 x maximum.
4. **Site.** AF3/AF4 average minus T7/T8 average.
5. **Threshold.** Running median ± k robust SDs of the slope over the past 20 s, k chosen on held-out time blocks.
6. **Timing.** Closing, closed plateau and reopening from the 10% and 90% points of the two edges.
7. **Validate.** One-to-one event matching (-0.3 to +0.7 s), bootstrap, shifted-label null, artifact stress test, simulated
   blinks with known phases, sensitivity to every assumption.

## Intended users, value and limitations (insight / tool / service)

| | |
|---|---|
| **Insight** | The eyes show up at the forehead when they move, not as a steady state. One artifact can silence a maximum-based detector for a whole recording. |
| **Tool** | `improved_eye_events` returns each closing and reopening with its timing. The stress test and the simulator can be reused for other blink detectors. |
| **Users** | Designers of helmets and headbands that monitor alertness (military, transport, mining, construction), and researchers of blink-based drowsiness measures. |
| **Value** | Three concrete design changes, each with its own measured gain, and a timing measure that separates a longer closure from a slower lid. |
| **Limitations** | One alert person, 117 s, 22 scored events, deliberate closures, saline electrodes, no jaw site. The published detector is our re-implementation. The filter and the glitch rule are not causal yet. The method was developed on the recording it is tested on. |

## Mapping to the paper and slides

| Paper / PPT section | Source in this repository |
|---|---|
| Introduction, related work | Notebook 02, sections 2 and 3 |
| Data description | Notebook 01, `dataset/README.md`, `results/01_data_card.csv` |
| Exploratory analysis | Notebook 01, `figures/01_*.png` |
| Proposed method (FORTE) | Notebook 02, sections 4 to 7, `src/detectors.py`, `src/signals.py` |
| Results, ablation, stress test, timing | Notebook 02, sections 5 to 8, `figures/02_*.png` |
| Validation, sensitivity, overfitting | Notebook 03, sections 2 to 6, `figures/03_*.png` |
| Limitations, discussion, conclusion | Notebook 03, sections 7 to 9 |

## Citation

If you use this code, please cite the dataset (Roesler, 2013) and the helmet prototype (Kim et al., 2009), listed below. The
details of the prototype come from the project's reading notes and should be checked against the full text.

## References

- Barry RJ, Clarke AR, Johnstone SJ, Magee CA, Rushby JA (2007). EEG differences between eyes-closed and eyes-open resting conditions. *Clinical Neurophysiology* 118(12):2765-2773. https://doi.org/10.1016/j.clinph.2007.07.028
- Emotiv. EPOC user manual, technical specifications. https://emotiv.gitbook.io/epoc-user-manual/introduction-1/technical_specifications
- Kim YS, Baek HJ, Kim JS, Lee HB, Choi JM, Park KS (2009). Helmet-based physiological signal monitoring system. *European Journal of Applied Physiology* 105:365-372. https://doi.org/10.1007/s00421-008-0912-6
- Kong X, Wilson G (1998). A new EOG-based eyeblink detection algorithm. *Behavior Research Methods, Instruments, & Computers* 30:713-719. Cited by Kim et al. for the smoothing step, not consulted here.
- Roesler O (2013). EEG Eye State [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J
- Suzuki Y, Kiyosawa M, Ishiwata K, Oda K, Ishii K (2016). Cerebral functional response during eyelid opening/closing with Bell's phenomenon and volitional vertical eye movements in humans. *Tohoku Journal of Experimental Medicine* 240(2):141-146.
