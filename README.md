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
> detection, a causal two-channel step rule and a whitened spatio-temporal template detect eye-state transitions
> with F1 0.81 and 0.84 under nested leave-one-transition-out validation, far above a time-preserving null
> (average precision 0.80–0.83 vs. a null 95th percentile of 0.13, p = 0.005). Standard diagnostics (learning
> curves, overfitting gaps, calibration, ROC/PR) all pass the original model under leaky folds and all fail it
> under time-respecting folds. We release the full pipeline as a reusable leakage-audit template for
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
| Can transitions be detected? | **Yes.** M1 (whitened template) **F1 0.84** (0.70–0.95), B1 (causal frontal step) **F1 0.81** (0.67–0.93); the paper's model turned into transitions: F1 0.25. |
| Above chance? | AP 0.80–0.83 vs circular-shift null 95th percentile 0.13; p = 0.005 (smallest possible with 199 surrogates). |
| Learned vs simple? | Not distinguishable: ΔF1 (M1 − B1) = +0.03 (−0.10 to +0.15). The causal two-channel rule is the natural online choice. |
| Back to states | M1 + latch: balanced accuracy **0.865** under leave-one-transition-out (ΔBA +0.35, CI +0.17 to +0.47 over the paper's model); 0.748 on the episode-pair folds (gain not established). |
| Diagnostics | Leakage hides overfitting: train–validation gap 0.03–0.07 under shuffled CV vs 0.51–0.53 under blocked CV; ROC AUC 0.984 vs 0.420; honest 1-NN score inside a circular-shift null (p = 0.42). The learned detector overfits moderately (AP 0.876 resubstitution vs 0.798 out-of-fold) and needs ~6 labelled transitions per type to level off. See notebook 04. |

**What is not shown:** anything beyond one subject, one session and one headset; that the learned detector beats
the simple rule; that transitions beat per-sample models designed for this signal.

## Overall findings and verdict

The project answers two questions in sequence: *is the published 97% result valid?* (notebook 02) and, if not,
*what information does this EEG actually carry about the eyes, and can it be used?* (notebooks 01, 03, 04).

### Final decision

> **The paper's 97% does not survive honest validation: per-sample eye-state prediction on this recording is at
> chance.** The reason for the failure points to what works: the eye state shows up as frontal ocular potentials
> *when it changes*, not as a steady signal while it lasts. Detecting those changes finds about four of five
> transitions with one to three false alarms per minute, far above a time-preserving null, and a simple causal
> two-channel rule does as well as a learned 14-channel template. Turning detections back into states is the weak
> link. None of this has been tested beyond one subject and one session.

### Verdict on the original paper's claims (notebook 02, §7)

| Claim (Rösler & Suendermann, 2013) | Evidence | Verdict |
|---|---|---|
| C1. 2.7% error with KStar, blend 40 | Reproduced (2.72%), but shuffled CV leaks across time: the sample index alone scores 99.9%. Honest accuracy 0.492, BA 0.476 | **Reproducible, not valid** |
| C2. Instance-based learners far ahead of other classifiers | Pattern reproduced under shuffled CV; honest BA ≤ 0.51 for every panel model | **Artifact of leakage** |
| C3. Open eyes widen the value range; two hemispheric sensor groups | Every Table I eyes-open extreme is one corrupted sample (row 13179) | **Not supported** |
| C4. > 97% accuracy, suitable for control applications | Rests on C1; one subject; multi-subject results not shown | **Not supported** |

### Verdict on the transition analysis (notebook 03, §9)

| Claim | Evidence | Verdict |
|---|---|---|
| T1. Eye-state transitions can be detected from this EEG | AP 0.80–0.83 vs null 95th percentile ≈ 0.13; Holm p = 0.01; F1 0.81–0.84 | **Supported** (this recording) |
| T2. Detecting transitions beats deriving them from the paper's state classifier | ΔF1 +0.59 (M1) and +0.56 (B1) over B0, intervals well above 0, with B0 tuned after the fact | **Supported** |
| T3. The information is in frontal ocular potentials | Posterior-only F1 0.23; frontal-only 0.79; AF3 + AF4 only 0.77 | **Supported** |
| T4. The learned template beats the simple frontal step | ΔF1 +0.03 (−0.10 to +0.15) | **Not supported** |
| T5. Results hold across validation choices | All intervals overlap the primary one; point estimates 0.72–0.88 | **Partly** |
| T6. Causal (online) detection is feasible | B1 (causal): F1 0.81, median decision delay ≈ 0.15 s; M1 without look-ahead 0.77 | **Supported** (offline simulation) |
| T7. Transitions + latch predict the state better than the paper's model | M1 + latch: ΔBA +0.35 (+0.17 to +0.47) under leave-one-transition-out; +0.27 (−0.01 to +0.46) on episode pairs | **Partly** |
| T8. Any of this generalises to other sessions, subjects or headsets | One recording | **Not testable here** |

### What the diagnostics add (notebook 04, §11)

| Diagnostic | Per-sample classifiers (paper's task) | Transition detectors (reformulated task) |
|---|---|---|
| Learning curve | Rises to 0.93–0.97 under shuffled CV (sampling density in time); flat at 0.44–0.49 under blocked CV | M1 levels off at AP ≈ 0.80 after about six labelled transitions per type, below the label-free B1 (0.83) |
| Overfitting | Train BA = 1 under both protocols; gap 0.03–0.07 under shuffled CV, 0.51–0.53 under blocked CV | M1: AP 0.876 → 0.798 from resubstitution to out-of-fold; B1: 0.834 → 0.830 |
| Chance level | 1-NN inside the circular-shift null (p = 0.42); logistic regression below it | AP far outside the circular-shift null |
| Ranking / calibration | AUC 0.984, Brier 0.068 under leakage; AUC 0.420, Brier 0.335 under blocked CV | Thresholds on a broad F1 plateau for closures; shrinkage curve peaks at γ = 0.7–0.9 |
| Confusion | Open recall 60%, closed 34% under blocked CV | Errors are mostly missed or false openings; closures almost always found |

### Strength of the evidence

- **Established (this recording):** the 2.7% error is reproducible and is a leakage artifact; Table I comes from one
  transmission error; under corrected validation the paper's model and its whole panel are at chance; transitions are
  detectable from frontal ocular potentials far above a time-preserving null.
- **Supported, not established:** a causal two-channel rule is as good as a learned template; transitions plus a latch
  recover part of the eye state (clear under leave-one-transition-out, interval just includes 0 on episode pairs);
  no state-separating signal inside the episodes (a small alpha effect cannot be excluded with 17 episodes).
- **Not shown:** that transition detection beats per-sample models designed for this signal; anything beyond one
  subject, one session and one headset.

### Relation to prior work and contribution

Leakage on this corpus has been raised before (Hwang & Bae, 2026), and k-fold inflation under temporal correlation is
documented in EEG generally (White & Power, 2023). Eye-state *change* detection on this corpus was attempted by
Saghafi et al. (2017), whose protocol could not be verified; eyelid-event detection from frontal EEG (BLINKER,
Kleifges et al., 2017) and shrinkage LDA (Blankertz et al., 2011) are established, so neither detector is
methodologically new. **What this project adds** (within a web and arXiv search, December 2026; not exhaustive): an
exact replication of the paper's KStar numbers and of the Table I artifact; a typed transition detector evaluated with
nested leave-one-transition-out, event-level metrics, intervals, a time-preserving null, alternative validation schemes
and a negative control; the finding that a causal two-channel rule matches a learned 14-channel template; a comparison
of transition-based state decoding with the paper's model on the folds of its honest result; and a set of standard ML
diagnostics showing how each one is fooled by leaky folds.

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
│   ├── 03_Transition_Detection.ipynb      # typed transition detectors, nested event-level evaluation, null, latch
│   └── 04_Model_Diagnostics.ipynb         # learning curves, overfitting, calibration, ROC/PR, confusion, validation curves
├── src/                                   # shared code used by the notebooks
│   ├── config.py                          # paths, seed, sampling rate, sensor groups, protocol constants, colours
│   ├── data.py                            # loading + validation + cleaning of the CSV; episodes and transitions
│   ├── models.py                          # Weka-faithful KStar and the paper's classifier panel (scikit-learn)
│   ├── evaluation.py                      # blocked/episode folds, forward chaining, episode bootstrap, Wilson CI
│   ├── events.py                          # event matching, event metrics, segment bootstrap, latch
│   ├── detectors.py                       # B1 frontal step, M1 whitened template, nested runs, AP, circular-shift null
│   ├── plotting.py                        # figure style (vertical layouts, exact value labels), save helpers
│   └── io_utils.py                        # saving tables, JSON and out-of-fold predictions
├── figures/                               # every figure, saved as PNG by the notebooks
├── results/                               # every table, saved as CSV/JSON by the notebooks
├── tools/
│   ├── build_notebooks.py                 # (re)generates the notebooks from the nb0*_*.py specifications
│   ├── run_notebooks.py                   # executes the notebooks in order and saves their outputs
│   ├── validate_results.py                # checks a local run against the reference numbers
│   └── nb01_eda.py ... nb04_diagnostics.py, nbtools.py   # notebook specifications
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

Run everything and check the numbers (about 10–20 minutes in total):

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
deterministic. `tools/validate_results.py` runs 20 checks (dataset checksum, data card and the key numbers of notebooks 02–03) against the reference run.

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
7. **Diagnostics.** Learning curves, overfitting gaps, permutation nulls, ROC/PR, calibration (Brier, ECE), confusion
   matrices, threshold and shrinkage validation curves, and a labelled-data learning curve for the detector.

## Intended users, value and limitations (insight / tool / service)

| | |
|---|---|
| **Insight** | On single-session EEG benchmarks, shuffled CV can turn a chance-level model into a "97%" one; the eye-state signal in consumer EEG is ocular and lives at the transitions. |
| **Tool** | The pipeline is a reusable *leakage audit* for any single-recording time-series classifier: time-index control, exclusion-radius curve, blocked/episode folds, circular-shift null, nested tuning, event-level scoring. |
| **Users** | Reviewers and editors checking EEG/BCI claims; researchers and students using public single-session datasets; developers of consumer neurotech who need defensible accuracy numbers; teachers of ML evaluation. |
| **Value** | Prevents publishing or deploying leakage artifacts; gives a minimal reporting standard (controls + intervals + null); a causal two-channel transition detector with ~0.15-s delay as a strong, simple baseline for blink/eye-closure triggers. |
| **Limitations** | One subject, one session, one headset; 23 transitions; video annotation of unknown precision; the transition analysis was developed on this recording (no untouched test set); the detectable signal is ocular, not cortical. |

## Mapping to the paper and slides

| Paper / PPT section | Source in this repository |
|---|---|
| Title | This README (title, short title, keywords) |
| Introduction | Notebook 02 §1 (claims), notebook 03 §8.2 (prior work), README abstract |
| Data Description | Notebook 01 §2–6, `dataset/README.md`, `results/01_data_card.csv` |
| Exploratory Data Analytics | Notebook 01 §3–11 (quality, distributions, episodes, temporal dependence, transition-locked averages, alpha) |
| Discussion | README "Overall findings and verdict"; notebook 02 §4–7 (audit, honest result), notebook 03 §6–8 (detection, null, robustness, latch, discussion), notebook 04 (diagnostics) |
| Conclusion | README "Final decision" and verdict tables (notebook 02 §7, notebook 03 §9); "Intended users" table |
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
