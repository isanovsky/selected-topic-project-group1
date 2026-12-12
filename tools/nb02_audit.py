"""Specification of notebooks/02_Replication_Leakage_Audit.ipynb."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 02 · Replication and leakage audit of the published 97% eye-state accuracy

**Paper under audit.** O. Rösler and D. Suendermann, *A First Step towards Eye State Prediction Using EEG*
(AIHLS 2013). It reports that eye state can be predicted from this recording with 2.7% error (KStar). The corpus
became the UCI *EEG Eye State* benchmark, and later studies report 92–100% accuracy on it.

This notebook (1) states the paper's claims, (2) reproduces them, (3) audits the method, (4) corrects it and
(5) reports the paper's result under the corrected method. Its question: **does the 97% reflect eye-state
decoding, or the way the data were split?**
'''),
md('''
## 1. What the paper claims

- **C1.** Ten-fold cross-validation of 42 Weka classifiers. KStar was best: 3.2% error with default settings, and
  2.7% after tuning its *global blend* to b ≈ 40.
- **C2.** Naive Bayes, SMO, logistic regression and ANNs exceed 30% error; decision trees (JRip, J48) are around
  15%; instance-based learners (IB1, KStar) are far better.
- **C3.** From its Table I (per-state min/mean/max), seven sensors' maxima rise and seven sensors' minima fall when
  the eyes open, read as a left/right-hemisphere split (its Fig. 2).
- **C4.** Eye state can be predicted from EEG with more than 97% accuracy and is suitable for controlling tasks;
  preliminary multi-subject results are described as encouraging.
'''),
md('''
## 2. Setup
'''),
code(SETUP + '''
from itertools import combinations

from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.data import paper_corpus, PAPER_OPEN_EXTREME
from src.models import KStar, PANEL, PAPER_REPORTED, knn1
from src.evaluation import pair_folds, predict_folds, EpisodeBootstrap, ci
'''),
md('''
## 3. Replication

### 3.1 The paper's corpus and a faithful KStar

The paper removed three of the four transmission-error rows (14,977 instances; 8,255 open = 55.12%).
`paper_corpus` rebuilds that corpus exactly; section 4.3 shows which row stayed. KStar is not in scikit-learn,
so `src/models.py` re-implements Weka 3.8's `KStar` line by line (entropic distance with per-attribute Laplacian
transformation probabilities and Weka's bisection for the scale parameter).
'''),
code('''
XP, YP, CULPRIT, REMOVED = paper_corpus(rec)
print(f"paper corpus rebuilt: {len(YP)} instances (rows {REMOVED} removed, row {CULPRIT} kept); "
      f"open share {np.mean(YP == 0):.2%}")
'''),
md('''
### 3.2 Shuffled 10-fold cross-validation, as in the paper

Weka shuffles the instances with a seeded generator and stratifies by class; the folds below do the same (they
are not identical to Weka's). The panel uses scikit-learn analogues of the Weka classifiers the paper names; JRip
has no analogue and is omitted. KStar is run at seven blend values. This cell takes a few minutes.
'''),
code('''
SHUFFLED10 = list(StratifiedKFold(10, shuffle=True, random_state=1).split(XP, YP))
FOLD_N = np.array([len(te) for _, te in SHUFFLED10])
shuffled_err = {}
for name, make in PANEL.items():
    pred = np.zeros(len(YP), int)
    for tr, te in SHUFFLED10:
        pred[te] = make().fit(XP[tr], YP[tr]).predict(XP[te])
    shuffled_err[name] = np.mean(pred != YP)
KSTAR_FOLD_ERR = np.zeros((len(BLENDS), 10))
for i, b in enumerate(BLENDS):
    for f, (tr, te) in enumerate(SHUFFLED10):
        KSTAR_FOLD_ERR[i, f] = np.mean(KStar(b).fit(XP[tr], YP[tr]).predict(XP[te]) != YP[te])
kstar_err = {b: np.average(KSTAR_FOLD_ERR[i], weights=FOLD_N) for i, b in enumerate(BLENDS)}
shuffled_err["KStar b=20 (default)"], shuffled_err["KStar b=40 (tuned)"] = kstar_err[20], kstar_err[40]
repl = pd.DataFrame({"error, our replication": shuffled_err, "error, paper": PAPER_REPORTED})
repl.index.name = "classifier"
save_table(repl, "02_replication_shuffled_10fold")
display(repl.style.format({"error, our replication": "{:.2%}"}))
print(f"elapsed {time.time() - T0:.0f} s")
'''),
md('''
**The replication holds.** KStar gives 3.24% error at the default blend and 2.72% at b = 40, against the paper's
3.2% and 2.7%. The linear, probabilistic and neural models exceed 30% error and the tree is near 15%, as in the
paper. IB1 reaches about 8% here; Weka's IB1 also scales attributes by their min–max range, and that range is
inflated by the corrupted row the paper kept (section 4.3).
'''),
md('''
## 4. Audit: what is wrong, and how much does it matter?

### 4.1 P1 · Temporal leakage (critical)

The corpus is one continuous recording sampled every 7.8 ms, and its 24 episodes last 0.16–18.8 s. With shuffled
folds almost every test sample has a training neighbour 7.8 ms away with the same label (notebook 01, section 7).
Two diagnostics:
- **No-EEG control:** a 1-NN classifier whose only input is the sample index (time). It knows nothing about the
  brain or the eyes.
- **Exclusion radius:** 1-NN accuracy when training samples closer in time than *r* to the query are excluded
  (2,000 random queries).
'''),
code('''
LOPO = pair_folds(y)
INDEX = np.arange(N, dtype=float)[:, None]
rows = []
for name, F in [("14 EEG channels", X), ("sample index only (no EEG)", INDEX)]:
    row = {"input": name}
    for scheme, folds in [("shuffled 10-fold", list(StratifiedKFold(10, shuffle=True, random_state=1).split(F, y))),
                          ("episode-blocked (section 5)", LOPO)]:
        row[scheme] = accuracy_score(y, predict_folds(knn1, F, y, folds))
    rows.append(row)
display(save_table(pd.DataFrame(rows).set_index("input").round(3), "02_no_eeg_control"))

Z = (X - X.mean(0)) / X.std(0)
q = np.sort(np.random.default_rng(SEED).choice(N, 2000, replace=False))
D = ((Z[q] ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None, :] - 2 * Z[q] @ Z.T).astype(np.float32)
RADII = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 640, 1280])
excl_acc = []
for r in RADII:
    lo, hi = np.maximum(q - r, 0), np.minimum(q + r + 1, N)
    for i in range(len(q)):
        D[i, lo[i]:hi[i]] = np.inf
    excl_acc.append(np.mean(y[D.argmin(1)] == y[q]))
del D
labels = ["self"] + [f"{1000 * r / FS:.0f} ms" if r < 128 else f"{r / FS:.0f} s" for r in RADII[1:]]
save_table(pd.DataFrame({"excluded radius": labels, "1-NN accuracy": excl_acc}).set_index("excluded radius").round(3),
           "02_exclusion_radius")

fig, ax = plt.subplots(figsize=(8, 3.8))
xx = np.arange(len(RADII))
ax.plot(xx, excl_acc, marker="o", ms=5, color=BLUE, label="1-NN accuracy, 14 channels")
label_points(ax, xx, excl_acc, fmt="{:.3f}")
ax.axhline(0.973, color=ORANGE, ls="--", lw=1.5, label="paper's KStar (97.3%)")
ax.axhline(0.5, color=NEUTRAL, ls=":", lw=1.5, label="chance")
ax.set_xticks(xx, labels, rotation=45)
ax.set_xlabel("training samples closer in time than this are excluded")
ax.set_ylabel("accuracy")
ax.set_ylim(0.3, 1.06)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92))
ax.set_title("The 97% depends on near-simultaneous training samples", loc="left")
fig.tight_layout()
save_fig(fig, "02_exclusion_radius")
plt.show()
'''),
md('''
**Finding.** Under shuffled CV, the sample index alone (no EEG at all) beats every EEG model, including the
paper's best. Excluding only the immediately adjacent samples (±7.8 ms) costs about four points, and beyond about
±5 s accuracy is at chance. Shuffled CV on this corpus measures how close in time a test sample is to a training
sample, not eye-state decoding. This is the central flaw: C1, C2 and C4 rest on it.

### 4.2 P2 · Hyperparameter tuned on the test folds (procedural, negligible here)

The paper picked b ≈ 40 by comparing blends on the same 10 folds it reports. To measure the optimism, the blend is
selected on half of the folds and scored on the other half, over all 252 half-splits.
'''),
code('''
best_on_test = min(kstar_err.values())
split_est = []
for A in combinations(range(10), 5):
    A, B = list(A), [f for f in range(10) if f not in A]
    k = int(np.argmin([np.average(KSTAR_FOLD_ERR[i, A], weights=FOLD_N[A]) for i in range(len(BLENDS))]))
    split_est.append(np.average(KSTAR_FOLD_ERR[k, B], weights=FOLD_N[B]))
blend_tab = pd.DataFrame({"KStar error, shuffled 10-fold": kstar_err})
blend_tab.index.name = "blend"
save_table(blend_tab, "02_kstar_blend")
print(f"best blend chosen on the test folds: {best_on_test:.2%}; selected on half, scored on the other half: "
      f"{np.mean(split_est):.2%}")

fig, ax = plt.subplots(figsize=(7, 3.4))
errs = [kstar_err[b] for b in BLENDS]
ax.plot(BLENDS, errs, marker="o", ms=5, color=BLUE)
label_points(ax, BLENDS, errs, fmt="{:.2%}")
ax.set_xlabel("KStar global blend b")
ax.set_ylabel("error, shuffled 10-fold (log scale)")
ax.set_yscale("log")
ax.set_yticks([0.03, 0.05, 0.1, 0.2, 0.4])
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.yaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
ax.set_title("The paper's Fig. 4 reproduced: minimum near b = 40", loc="left")
fig.tight_layout()
save_fig(fig, "02_kstar_blend")
plt.show()
'''),
md('''
**Finding.** The optimum at b = 40 holds on every half-split, so the tuning bias is essentially zero: P2 is not
what makes the 97% wrong. Selecting on the test folds is still the wrong procedure, so every later setting is
selected in a nested loop inside the training data.

### 4.3 P3 · A corrupted sample left in the corpus decides Table I and Fig. 2
'''),
code('''
op_c, cl_c = X[y == 0], X[y == 1]
t1 = pd.DataFrame({
    "paper Table I, open extreme": PAPER_OPEN_EXTREME.values(),
    f"row {CULPRIT} (raw value)": rec.X_raw[CULPRIT].round(2),
    "open range without that row": [f"{a:.0f} to {b:.0f}" for a, b in zip(op_c.min(0), op_c.max(0))],
    "closed range": [f"{a:.0f} to {b:.0f}" for a, b in zip(cl_c.min(0), cl_c.max(0))],
}, index=SENSORS)
display(save_table(t1, "02_table1_artifact"))
print(f"all 14 open-state extremes in Table I equal floor(row {CULPRIT}):",
      bool(np.all(np.floor(rec.X_raw[CULPRIT]) == np.array(list(PAPER_OPEN_EXTREME.values())))),
      f"| max robust |z| of that row: {rec.max_z[CULPRIT]:.0f}")
'''),
md('''
**Finding.** Every eyes-open extreme in the paper's Table I is the integer part of one sample, row 13179, whose
robust z-score is in the hundreds; the three rows the paper removed are the other three transmission errors.
Without that row the open and closed ranges overlap almost completely. The claim that the open state "comes along
with a higher value range", and the two hemispheric sensor groups of Fig. 2, are artifacts of a single
transmission error.

### 4.4 P4 and P5 · No controls or uncertainty, and conclusions beyond the evidence

- **P4.** The only baseline is the majority class. There is no control that could expose leakage (a time-only
  model, or time-blocked folds), no confidence interval, and only accuracy is reported although the classes are
  unequal (55/45).
- **P5.** The conclusions (more than 97% accuracy, suitability "for controlling tasks", encouraging multi-subject
  results) go beyond a single-subject, single-session experiment whose 97% is a leakage artifact; the
  multi-subject results are not shown.

| Flaw | Effect on the headline result | Severity |
|---|---|---|
| P1 temporal leakage (shuffled CV) | inflates accuracy from ~0.5 to 0.97 | critical |
| P2 hyperparameter chosen on test folds | about 0.0 points here | procedural |
| P3 corrupted sample kept | invalidates Table I and Fig. 2; distorts min-max-scaled models | major for C3 |
| P4 no controls or CIs; accuracy only | the leakage went undetected | major |
| P5 conclusions beyond the evidence | C4 unsupported | major |
'''),
md('''
## 5. Correcting the methodology

These corrections hold for every later analysis in this project.

1. **Cleaning.** All four transmission errors are replaced by linear interpolation (keeps the 128-Hz grid; uses no
   labels).
2. **Validation.** Blocked cross-validation for dependent data (Roberts et al., 2017) in its episode form. The 24
   episodes form 12 consecutive (open, closed) pairs; each fold tests one pair and trains on the rest, after
   deleting 4 s on each side of the test pair. Every test fold contains both states and no episode is split
   between training and test.
3. **Selection.** Any hyperparameter, model or sensor choice is made on training data only (nested), never on
   test folds (Ambroise & McLachlan, 2002).
4. **Metrics.** Balanced accuracy (BA; chance = 0.5 whatever the class balance) of the pooled out-of-fold
   predictions, with accuracy for comparison with the paper. 95% CIs come from a bootstrap over episodes,
   stratified by state: the 24 episodes are the units of replication, not the 14,980 samples.
5. **Null.** Any above-chance claim on one short recording needs a null. A circular shift of the labels by at least
   10 s keeps the time structure of signal and labels and breaks only their alignment (used in notebooks 03 and 04).
   Blocked CV has small artifacts of its own: a majority-class predictor lands below 0.5 because the training
   majority shifts when a long episode is held out.
'''),
code('''
boot = EpisodeBootstrap(rec)
print(f"{len(rec.ep_s)} episodes, {len(LOPO)} episode-pair folds; test-fold sizes {[len(te) for _, te in LOPO]}")
'''),
md('''
## 6. The paper's honest result

The same panel, KStar at every blend, the cleaned data and the corrected validation.
'''),
code('''
honest = {}
for name, make in PANEL.items():
    honest[name] = predict_folds(make, X, y, LOPO)
for b in BLENDS:
    honest[f"KStar b={b}"] = predict_folds(lambda b=b: KStar(b), X, y, LOPO)
rows = []
for name, pred in honest.items():
    lo, hi = ci(boot.ba(pred))
    shuffled = kstar_err[int(name.split("=")[1])] if name.startswith("KStar") else shuffled_err[name]
    rows.append({"model": name, "accuracy, shuffled (paper protocol)": 1 - shuffled,
                 "accuracy, honest": accuracy_score(y, pred), "BA, honest": balanced_accuracy_score(y, pred),
                 "BA 95% CI low": lo, "BA 95% CI high": hi})
honest_tab = save_table(pd.DataFrame(rows).set_index("model"), "02_honest_result")
save_array(np.column_stack([honest["KStar b=40"], y]), "02_kstar40_episode_pair_oof", ["pred", "y"])
display(honest_tab.round(3))
KSTAR40 = honest["KStar b=40"]
print(f"paper's final model (KStar b=40): honest accuracy {accuracy_score(y, KSTAR40):.3f}, "
      f"BA {balanced_accuracy_score(y, KSTAR40):.3f} (claimed accuracy 0.973)")
print(f"elapsed {time.time() - T0:.0f} s")
'''),
md('''
The figure puts each model's shuffled-CV accuracy (grey, the paper's protocol) next to its honest balanced
accuracy (blue, episode-blocked), with both values written on the figure.
'''),
code('''
show = [m for m in honest_tab.index if not m.startswith("KStar") or m in ("KStar b=20", "KStar b=40")]
t = honest_tab.loc[show]
fig, ax = plt.subplots(figsize=(9, 5))
ypos = np.arange(len(t))[::-1]
for yy, (a, b) in zip(ypos, zip(t["accuracy, shuffled (paper protocol)"], t["BA, honest"])):
    ax.plot([b, a], [yy, yy], color=GRID, lw=3, zorder=1)
ax.scatter(t["accuracy, shuffled (paper protocol)"], ypos, color=NEUTRAL, s=36, zorder=2,
           label="accuracy, shuffled 10-fold (paper)")
ax.scatter(t["BA, honest"], ypos, color=BLUE, s=36, zorder=3, label="balanced accuracy, episode-blocked")
label_hpoints(ax, t["accuracy, shuffled (paper protocol)"], ypos + 0.22, fmt="{:.3f}", color=INK2)
label_hpoints(ax, t["BA, honest"], ypos - 0.25, fmt="{:.3f}", color=BLUE)
ax.axvline(0.5, color=INK, ls=":", lw=1.2)
ax.set_yticks(ypos, t.index)
ax.set_xlim(0.3, 1.05)
ax.set_xlabel("score")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.set_title("Every classifier in the paper's panel collapses to chance under honest validation", loc="left")
fig.tight_layout()
save_fig(fig, "02_shuffled_vs_honest")
plt.show()
'''),
md('''
**The paper's honest result.** KStar (b = 40) reaches accuracy 0.492 and BA 0.476 (95% CI 0.38–0.64) on unseen
episodes, against the 0.973 claimed. No model in the panel exceeds BA 0.51, and the blend that mattered so much
under shuffled CV no longer matters (BA 0.46–0.51 across b). The majority-class predictor scores BA 0.43, an
artifact of blocked CV (section 5, item 5); a point estimate below 0.5 is not evidence of above-chance prediction.
Notebook 04 adds a formal permutation null for this result.

## 7. Summary

| Claim | Evidence | Verdict |
|---|---|---|
| C1. 2.7% error with KStar, blend 40 | Reproduced (2.72%), but shuffled CV leaks across time: the sample index alone scores 99.9%. Honest accuracy 0.492, BA 0.476 | **Reproducible, not valid** |
| C2. Instance-based learners far ahead | Pattern reproduced under shuffled CV; honest BA ≤ 0.51 for every panel model | **Artifact of leakage** |
| C3. Open eyes widen the value range; two hemispheric groups | Every Table I open extreme is one corrupted sample (row 13179) | **Not supported** |
| C4. > 97% accuracy, suitable for control | Rests on C1; one subject; multi-subject results not shown | **Not supported** |

Why does everything fail? Notebook 01 (sections 10–11) showed that the eye state is visible as frontal ocular
potentials *at the transitions*, and that nothing separates the states inside the episodes. A classifier of single
7.8-ms samples, far from a transition, has nothing to go on. Notebook 03 therefore changes the task: detect the
transitions.
'''),
code('''
print(f"notebook runtime: {time.time() - T0:.0f} s")
'''),
]
