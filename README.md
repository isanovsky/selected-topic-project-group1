# Detect the Change, Not the State: Temporal Leakage Invalidates the 97% EEG Eye-State Benchmark, and Event-Level Detection of Ocular Transitions Recovers the Signal

Author :
1. M. Hanan Zakian Farkhani
2. Ichsan Ali Darmawan
3. Gholam Naswar Samsu

*Short title:* **Reproducible but not valid — a leakage-controlled re-evaluation of the EEG Eye State benchmark**

> **Abstract.** The UCI *EEG Eye State* corpus (one subject, 117 s, 14-channel consumer-grade Emotiv headset) is a
> widely used benchmark on which eye state is reported to be predictable with 97–100% accuracy. We reproduce the
> original result exactly (KStar, 2.72% error) and show that it is an artifact of shuffled cross-validation on a
> single continuous recording: a nearest-neighbour model that sees only the sample index scores 99.9%, and under
> episode-blocked validation the original model and every classifier in its panel fall to chance (balanced
> accuracy 0.48, 95% CI 0.38–0.64). The published per-state value ranges trace back to one transmission error left
> in the corpus. Exploratory analysis locates the eye-state information in frontal ocular potentials at the moments
> the eyes close or open, not in a steady signal during the episodes. Reformulating the task as typed event
> detection, a causal two-channel step detector and a shrinkage-LDA spatio-temporal template detect eye-state
> transitions with F1 0.81 and 0.84 under nested leave-one-transition-out validation, far above a time-preserving
> null (average precision 0.80–0.83 vs. a null 95th percentile of 0.13, p = 0.005). Detection stays near F1 0.8 across
> a multiverse of fixed design choices, channel loss and added noise; the two detectors cannot be separated in
> accuracy (equivalence within ±0.10 F1 not shown), but the learned template rejects injected electrode pops that the
> step rule turns into false alarms. A latch turns detections back into eye states (balanced accuracy 0.865) and is
> insensitive to a wrong initial state. We release the full pipeline as a reusable leakage-audit template for
> single-session physiological time series.

**Keywords:** EEG, eye state, temporal data leakage, blocked cross-validation, reproducibility, event detection,
ocular artifacts, consumer-grade EEG, brain–computer interfaces.

---

## Key results

| Question | Finding |
|---|---|
| Does the 2013 paper reproduce? | **Yes.** Our line-by-line KStar re-implementation gives 3.24% error at blend 20 and 2.72% at blend 40 (paper: 3.2% and 2.7%). |
| Is it valid? | **No.** Shuffled 10-fold CV on one continuous recording leaks across time: 1-NN on the **sample index alone (no EEG)** scores **99.9%**. |
| The paper's honest result | Episode-blocked validation: KStar accuracy **0.492**, balanced accuracy **0.476** (95% CI 0.38–0.64) vs 0.973 claimed. No panel model beats chance. |
| Table I / Fig. 2 of the paper | Every eyes-open extreme in Table I is the integer part of **one corrupted row (13179)**. |
| Where is the information? | In **frontal ocular potentials at the transitions** (+97 units at AF3/AF4 just before a closure; posterior sites within ±10). No alpha difference inside the episodes. |
| Can transitions be detected? | **Yes.** sLDA (shrinkage-LDA template) **F1 0.84** (0.70–0.95), Step (causal frontal step detector) **F1 0.81** (0.67–0.93); the paper's model turned into transitions (KStar baseline): F1 0.25. |
| Above chance? | AP 0.80–0.83 vs circular-shift null 95th percentile 0.13; p = 0.005 (smallest possible with 199 surrogates). |
| Learned vs simple? | **Inconclusive.** ΔF1 (sLDA − Step) = +0.03, 90% CI −0.08 to +0.13: neither better nor shown equivalent within ±0.10. Both still improve with more training transitions. Step is the natural online choice (causal, ≈ 0.15-s delay); sLDA is far more robust to electrode pops. |
| Back to states | sLDA + latch: balanced accuracy **0.865** under leave-one-transition-out (ΔBA +0.35, CI +0.17 to +0.47 over the paper's model); 0.748 on the episode-pair folds (gain not established). A wrong initial state costs ≈ 0.01 BA. |
| Robust to choices made by eye? | Step F1 0.73–0.83 over all 27 combinations of its fixed constants; sLDA 0.65–0.86 over 24 random combinations of six constants (median 0.77). |
| Robust to perturbations? | Single-channel loss and white noise down to 0 dB: F1 0.74–0.83. Large (200-unit) pops on AF3/AF4: Step F1 0.60, 8/12 pops → false alarm; sLDA F1 0.88, 0/12. |

**What is not shown:** anything beyond one subject, one session and one headset; whether the learned detector is
better or worse than the simple rule in accuracy; that transitions beat per-sample models designed for this signal.

## Overall findings and verdict

The project answers two questions in sequence: *is the published 97% result valid?* (notebook 02) and, if not,
*what information does this EEG actually carry about the eyes, and can it be used?* (notebooks 01 and 03).

### Final decision

> **The paper's 97% does not survive honest validation: per-sample eye-state prediction on this recording is at
> chance.** The reason for the failure points to what works: the eye state shows up as frontal ocular potentials
> *when it changes*, not as a steady signal while it lasts. Detecting those changes finds about four of five
> transitions with one to three false alarms per minute, far above a time-preserving null, and the result survives
> changes to every fixed design choice, channel loss and added noise. Whether a simple causal two-channel rule is as
> accurate as a learned shrinkage-LDA template is inconclusive at this sample size; the rule is the natural online
> choice because it is causal, while the template is far more robust to single-channel artifacts. Turning detections
> back into states is the weak link (each missed transition costs an episode), although a wrong initial state is
> harmless. None of this has been tested beyond one subject and one session.

### Verdict on the original paper's claims (notebook 02, §7)

| Claim (Rösler & Suendermann, 2013) | Evidence | Verdict |
|---|---|---|
| C1. 2.7% error with KStar, blend 40 | Reproduced (2.72%), but shuffled CV leaks across time: the sample index alone scores 99.9%. Honest accuracy 0.492, BA 0.476 | **Reproducible, not valid** |
| C2. Instance-based learners far ahead of other classifiers | Pattern reproduced under shuffled CV; honest BA ≤ 0.51 for every panel model | **Artifact of leakage** |
| C3. Open eyes widen the value range; two hemispheric sensor groups | Every Table I eyes-open extreme is one corrupted sample (row 13179) | **Not supported** |
| C4. > 97% accuracy, suitable for control applications | Rests on C1; one subject; multi-subject results not shown | **Not supported** |

### Verdict on the transition analysis (notebook 03, §10)

| Claim | Evidence | Verdict |
|---|---|---|
| T1. Eye-state transitions can be detected from this EEG | AP 0.80–0.83 vs null 95th percentile ≈ 0.13; Holm p = 0.01; F1 0.81–0.84 | **Supported** (this recording) |
| T2. Detecting transitions beats deriving them from the paper's state classifier | ΔF1 +0.59 (sLDA) and +0.56 (Step) over the KStar baseline, intervals well above 0, with the baseline tuned after the fact | **Supported** |
| T3. The information is in frontal ocular potentials | Posterior-only F1 0.23; frontal-only 0.79; AF3 + AF4 only 0.77 | **Supported** |
| T4. The learned template (sLDA) beats the simple frontal step (Step) | ΔF1 +0.03 (95% CI −0.10 to +0.15); learning curves still rising at ≈ 21 transitions | **Not supported** |
| T4b. Step is as accurate as sLDA (equivalence, margin ±0.10 F1) | 90% CI −0.08 to +0.13 exceeds the margin; smallest supported margin ±0.13 | **Inconclusive** |
| T5. Results hold across validation choices | All intervals overlap the primary one; point estimates 0.72–0.88 | **Partly** |
| T5b. Results hold across fixed design choices | Step F1 0.73–0.83 (27 combinations); sLDA 0.65–0.86 (24 combinations, median 0.77) | **Supported** for Step; **partly** for sLDA |
| T6. Causal (online) detection is feasible | Step (causal): F1 0.81, median decision delay ≈ 0.15 s; sLDA without look-ahead 0.77 | **Supported** (offline simulation) |
| T7. Transitions + latch predict the state better than the paper's model | sLDA + latch: ΔBA +0.35 (+0.17 to +0.47) under leave-one-transition-out; +0.27 (−0.01 to +0.46) on episode pairs; a wrong initial state lowers BA by ≈ 0.01 | **Partly** |
| T7b. The detectors tolerate channel loss, noise and artifacts | Single-channel loss and white noise down to 0 dB: F1 0.74–0.83. Large frontal pops: Step F1 0.60 (8/12 pops → false alarm), sLDA 0.88 (0/12) | **Supported** for sLDA; **partly** for Step |
| T8. Any of this generalises to other sessions, subjects or headsets | One recording | **Not testable here** |

### Stress tests (notebook 03, §8)

| Test | Result | What it changes in the conclusions |
|---|---|---|
| 8.1 Sensitivity to fixed design choices (window, bin, jitter, peak separation, background exclusion, outlier cutoff) | Step F1 0.79–0.83 one at a time, 0.73–0.83 over all 27 combinations; sLDA 0.75–0.84 one at a time except a 1.5-s window (0.64), 0.65–0.86 over 24 random combinations (median 0.77). Keeping the corrupted row 13179 costs both detectors | "Detectable at F1 ≈ 0.8" survives; the exact sLDA value (0.84) is at the favourable end, a fairer expectation is ≈ 0.77 |
| 8.2 Learning curve vs number of training transitions (4, 6, 10, 16, all ≈ 21) | sLDA 0.59 → 0.64 → 0.77 → 0.78 → 0.84; Step 0.69 → 0.72 → 0.75 → 0.76 → 0.81; neither has levelled off | sLDA vs Step is undecided *because of data size*, not shown to be equal |
| 8.3 Equivalence sLDA vs Step (TOST, margin ±0.10 F1) | ΔF1 +0.03, 90% CI −0.08 to +0.13; equivalence and non-inferiority not shown; smallest supported margin ±0.13 | "Step is at least as good" is replaced by "inconclusive"; Step is recommended for being causal, not for accuracy |
| 8.4 Latch with a wrong or late initial state | Wrong start: BA −0.01 (resynchronises at the first true transition); worst case is a wrong start in a long episode (start at 60 s: 0.84 → 0.57) | T7 does not depend on knowing the initial state |
| 8.5 Perturbations (channel loss, white noise 20–0 dB, injected electrode pops 50–200 units) | Channel loss and noise: F1 0.74–0.83 for both. 200-unit pops on AF3/AF4: Step 8/12 pops → false alarm (F1 0.60), sLDA 0/12 (F1 0.88) | The learned template's real advantage is artifact rejection, invisible in F1 on this clean recording |

### Strength of the evidence

- **Established (this recording):** the 2.7% error is reproducible and is a leakage artifact; Table I comes from one
  transmission error; under corrected validation the paper's model and its whole panel are at chance; transitions are
  detectable from frontal ocular potentials far above a time-preserving null.
- **Supported, not established:** detection at F1 ≈ 0.8 does not hinge on the fixed design choices, channel loss or
  noise; transitions plus a latch recover part of the eye state (clear under leave-one-transition-out, interval just
  includes 0 on episode pairs) and do not need the initial state; no state-separating signal inside the episodes (a
  small alpha effect cannot be excluded with 17 episodes).
- **Inconclusive:** whether the learned template or the causal rule is more accurate; sLDA is more robust to
  single-channel artifacts.
- **Not shown:** that transition detection beats per-sample models designed for this signal; everyday false-alarm
  rates with natural blinks and saccades; anything beyond one subject, one session and one headset.

### Relation to prior work and contribution

Leakage on this corpus has been raised before (Hwang & Bae, 2026), and k-fold inflation under temporal correlation is
documented in EEG generally (White & Power, 2023). Eye-state *change* detection on this corpus was attempted by
Saghafi et al. (2017), whose protocol could not be verified; eyelid-event detection from frontal EEG (BLINKER,
Kleifges et al., 2017) and shrinkage LDA (Blankertz et al., 2011) are established, so neither detector is
methodologically new. **What this project adds** (within a web and arXiv search, December 2026; not exhaustive): an
exact replication of the paper's KStar numbers and of the Table I artifact; a typed transition detector evaluated with
nested leave-one-transition-out, event-level metrics, intervals, a time-preserving null, alternative validation schemes
and a negative control; the finding that a causal two-channel rule cannot be separated in accuracy from a learned
14-channel shrinkage-LDA template but is far less robust to single-channel artifacts; a comparison of transition-based
state decoding with the paper's model on the folds of its honest result; and stress tests of every claim (design-choice
multiverse, learning curve in training transitions, equivalence test, latch initial-state sensitivity, artifact
injection).

### Detector names

The detectors are named after what they are, not coded. **sLDA** is the established shrinkage linear discriminant
analysis on spatio-temporal features for single-trial ERP classification (Blankertz et al., 2011), applied here at
every sample as a sliding detector. **Step** is a classical two-window moving-average difference (a boxcar step or
edge filter) on the AF3 + AF4 average; it has no specific author, so its name says what it computes. The **KStar
baseline** is the paper's own model (Rösler & Suendermann, 2013) with its predicted state changes read as transitions.
Earlier drafts called them M1, B1 and B0.

### What would make it conclusive

- New recordings from several subjects and sessions with synchronised EOG and high-frame-rate video, including
  open-eye periods with blinks, saccades and head movements.
- A detector, threshold and latch fixed in advance (pre-registered) and evaluated leave-one-session-out.
- The same reporting standard: event-level metrics and BA with intervals, a time-preserving null, and paired
  comparisons with per-sample baselines designed for this signal.

## Repository structure

```
eeg-eye-state-transitions/
├── dataset/
│   ├── eeg-headset.csv                    # UCI EEG Eye State (Kaggle mirror ppb00x/eeg-neuroheadset), CC BY 4.0
│   └── README.md                          # provenance, license, checksum, known issues
├── notebooks/
│   ├── 01_EDA.ipynb                       # data card, quality, episodes, temporal dependence, where the information is
│   ├── 02_Replication_Leakage_Audit.ipynb # exact replication of the 2013 paper, leakage audit, honest result
│   └── 03_Transition_Detection.ipynb      # transition detectors, nested event-level evaluation, null, latch, stress tests
├── src/                                   # shared code used by the notebooks
│   ├── config.py                          # paths, seed, sampling rate, sensor groups, protocol constants, colours
│   ├── data.py                            # loading + validation + cleaning of the CSV; episodes and transitions
│   ├── models.py                          # Weka-faithful KStar and the paper's classifier panel (scikit-learn)
│   ├── evaluation.py                      # blocked/episode folds, forward chaining, episode bootstrap, Wilson CI
│   ├── events.py                          # event matching, event metrics, segment bootstrap, latch
│   ├── detectors.py                       # Step and sLDA detectors, nested runs, AP, circular-shift null
│   ├── plotting.py                        # figure style (vertical layouts, exact value labels), save helpers
│   └── io_utils.py                        # saving tables, JSON and out-of-fold predictions
├── figures/                               # every figure, saved as PNG by the notebooks
├── results/                               # every table, saved as CSV/JSON by the notebooks
├── tools/
│   ├── build_notebooks.py                 # (re)generates the notebooks from the nb0*_*.py specifications
│   ├── run_notebooks.py                   # executes the notebooks in order and saves their outputs
│   ├── validate_results.py                # checks a local run against the reference numbers
│   └── nb01_eda.py, nb02_audit.py, nb03_transitions.py, nbtools.py   # notebook specifications
├── requirements.txt
└── README.md
```

## How to run locally

Requirements: Python 3.10+ (tested on 3.12.6, Windows 11, CPU only). No GPU, no internet access needed: the data
are in `dataset/`.

```powershell
cd eeg-eye-state-transitions
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run everything and check the numbers (about 40–50 minutes in total; notebook 03 alone about 30 minutes):

```powershell
python tools/run_notebooks.py
```

```powershell
python tools/validate_results.py
```

Or open the notebooks interactively and run them top to bottom (each notebook is self-contained and can be run on
its own, in any order):

```powershell
jupyter lab notebooks
```

To edit a notebook's content, change its specification in `tools/nb0*_*.py` and regenerate with
`python tools/build_notebooks.py` (this overwrites the notebooks without outputs), then run them again.

**Reproducibility.** All randomness is seeded (`SEED = 42` in `src/config.py`); folds, bootstraps and surrogates are
deterministic. `tools/validate_results.py` runs 20 checks (dataset checksum, data card, the key numbers of notebooks 02–03 and the
presence of the stress-test tables) against the reference run.

## Method in brief

1. **Cleaning.** Four transmission errors (robust |z| > 50) are replaced by linear interpolation (no labels used).
2. **Replication.** The paper's 14,977-instance corpus is rebuilt exactly; KStar is re-implemented from Weka 3.8's
   source; the classifier panel uses scikit-learn analogues.
3. **Audit.** No-EEG (time-index) control, exclusion-radius curve, tuning-on-test-folds check, Table I provenance.
4. **Honest validation.** Episode-pair blocked CV with a 4-s purge; balanced accuracy with an episode bootstrap.
5. **Reformulation.** Typed transition detection (closure/opening) with event-level matching (±0.5 s), nested
   leave-one-transition-out tuning, segment-bootstrap CIs, a circular-shift null (199 surrogates), alternative
   validation schemes (purge 1.5/4 s, episode pairs, forward chaining) and channel ablations with a posterior-only
   negative control.
6. **Back to states.** A parameter-free latch converts typed detections into an eye-state sequence.
7. **Stress tests.** A multiverse over six fixed design choices; a learning curve against the number of labelled
   training transitions; an equivalence (TOST) test of the two detectors; latch sensitivity to a wrong or late initial
   state; and perturbations (channel loss, white noise at 20–0 dB, injected electrode pops).

## Intended users, value and limitations (insight / tool / service)

| | |
|---|---|
| **Insight** | On single-session EEG benchmarks, shuffled CV can turn a chance-level model into a "97%" one; the eye-state signal in consumer EEG is ocular and lives at the transitions. |
| **Tool** | The pipeline is a reusable *leakage audit* for any single-recording time-series classifier: time-index control, exclusion-radius curve, blocked/episode folds, circular-shift null, nested tuning, event-level scoring. |
| **Users** | Reviewers and editors checking EEG/BCI claims; researchers and students using public single-session datasets; developers of consumer neurotech who need defensible accuracy numbers; teachers of ML evaluation. |
| **Value** | Prevents publishing or deploying leakage artifacts; gives a minimal reporting standard (controls + intervals + null); a causal two-channel transition detector with ~0.15-s delay as a strong, simple baseline for blink/eye-closure triggers, and evidence that a learned multichannel template is needed where electrode artifacts are common. |
| **Limitations** | One subject, one session, one headset; 23 transitions; video annotation of unknown precision; the transition analysis was developed on this recording (no untouched test set; the design-choice multiverse bounds, but does not remove, this concern); artifact robustness was tested only with simulated pops; the detectable signal is ocular, not cortical. |

## Mapping to the paper and slides

| Paper / PPT section | Source in this repository |
|---|---|
| Title | This README (title, short title, keywords) |
| Introduction | Notebook 02 §1 (claims), notebook 03 §9.2 (prior work), README abstract |
| Data Description | Notebook 01 §2–6, `dataset/README.md`, `results/01_data_card.csv` |
| Exploratory Data Analytics | Notebook 01 §3–11 (quality, distributions, episodes, temporal dependence, transition-locked averages, alpha) |
| Discussion | README "Overall findings and verdict"; notebook 02 §4–7 (audit, honest result), notebook 03 §6–9 (detection, null, robustness, latch, stress tests, discussion) |
| Conclusion | README "Final decision" and verdict tables (notebook 02 §7, notebook 03 §10); "Intended users" table |
| References | README "References" (same list as the end of notebook 03) |

## Citation

If you use this code, please cite the dataset and the original study (Roesler, 2013; Rösler & Suendermann, 2013),
listed below.

## References

- Ambroise, C., & McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *PNAS*, 99(10), 6562–6566. https://doi.org/10.1073/pnas.102102699
- Barry, R. J., Clarke, A. R., Johnstone, S. J., Magee, C. A., & Rushby, J. A. (2007). EEG differences between eyes-closed and eyes-open resting conditions. *Clinical Neurophysiology*, 118(12), 2765–2773. https://doi.org/10.1016/j.clinph.2007.07.028
- Blankertz, B., Lemm, S., Treder, M., Haufe, S., & Müller, K.-R. (2011). Single-trial analysis and classification of ERP components — A tutorial. *NeuroImage*, 56(2), 814–825. https://doi.org/10.1016/j.neuroimage.2010.06.048
- Cleary, J. G., & Trigg, L. E. (1995). K*: An instance-based learner using an entropic distance measure. *Proc. ICML*.
- Coşkun, K., Tümer, B., Hiller, B. C., & Becker, M. (2024). Evolving Markov chains: Unsupervised mode discovery and recognition from data streams. arXiv:2411.17528.
- Gratton, G. (1998). Dealing with artifacts: The EOG contamination of the event-related brain potential. *Behavior Research Methods, Instruments, & Computers*, 30(1), 44–53. https://doi.org/10.3758/BF03209415
- Hwang, G., & Bae, S. (2026). Investigating frequency-band contributions and temporal data leakage in EEG eye-state classification. *The National High School Journal of Science*.
- Kleifges, K., Bigdely-Shamlo, N., Kerick, S. E., & Robbins, K. A. (2017). BLINKER: Automated extraction of ocular indices from EEG enabling large-scale analysis. *Frontiers in Neuroscience*, 11, 12. https://doi.org/10.3389/fnins.2017.00012
- Lee, W.-H., Ortiz, J., Ko, B., & Lee, R. (2018). Time series segmentation through automatic feature learning. arXiv:1801.05394.
- Mesaros, A., Heittola, T., & Virtanen, T. (2016). Metrics for polyphonic sound event detection. *Applied Sciences*, 6(6), 162. https://doi.org/10.3390/app6060162
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
- Roesler, O. (2013). EEG Eye State [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J
- Rösler, O., & Suendermann, D. (2013). A first step towards eye state prediction using EEG. *Proc. AIHLS*, Istanbul.
- Saghafi, A., Tsokos, C. P., Goudarzi, M., & Farhidzadeh, H. (2017). Random eye state change detection in real-time using EEG signals. *Expert Systems with Applications*, 72, 42–48. https://doi.org/10.1016/j.eswa.2016.12.010
- Weka 3.8 source code: `weka/classifiers/lazy/KStar.java` and `kstar/KStarNumericAttribute.java`. https://github.com/Waikato/weka-3.8
- White, J., & Power, S. D. (2023). k-fold cross-validation can significantly over-estimate true classification accuracy in common EEG-based passive BCI experimental designs. *Sensors*, 23(13), 6077. https://doi.org/10.3390/s23136077
