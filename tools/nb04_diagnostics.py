"""Specification of notebooks/04_Model_Diagnostics.ipynb (evaluations beyond the reference notebook)."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 04 · Model diagnostics: learning curves, overfitting, calibration and permutation nulls

Notebooks 02 and 03 report headline scores. This notebook adds the standard machine-learning diagnostics that a
reviewer would ask for, for both formulations of the task:

| Section | Diagnostic | Question it answers |
|---|---|---|
| 2 | Learning curves of per-sample classifiers, shuffled vs blocked CV | Does more training data help, and is the shuffled score learning or memorising? |
| 3 | Overfitting gap (training vs validation balanced accuracy) | How far apart are fit and generalisation under each protocol? |
| 4 | Permutation (circular-shift) null for per-sample balanced accuracy | Is the honest per-sample score distinguishable from chance? |
| 5 | ROC, precision–recall and calibration of out-of-fold probabilities | Does leakage also distort ranking and probability quality? |
| 6 | Confusion matrices of per-sample predictions | Which errors does each protocol hide? |
| 7 | Resubstitution vs out-of-fold scores of the transition detectors | How much do the detectors overfit, and how much optimism does threshold choice add? |
| 8 | Validation curves (threshold, shrinkage γ) | How sensitive are the detectors to their hyperparameters? |
| 9 | Learning curve of the template detector (labelled transitions per type) | How many labelled transitions does the learned detector need? |
| 10 | Event-level and state-level confusion matrices | What kinds of errors do the detectors and the latch make? |
'''),
md('''
## 1. Setup
'''),
code(SETUP + '''
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score, brier_score_loss, log_loss,
                             confusion_matrix)
from sklearn.model_selection import StratifiedKFold

from src.models import KStar, PANEL, knn1
from src.evaluation import pair_folds, predict_folds, EpisodeBootstrap, ci
from src.events import EventProtocol, match, metrics, latch
from src.detectors import (StepDetector, TemplateDetector, nested_run, average_precision, default_setups,
                           standardize, background, col_peaks, threshold_curve, THR)

TT, TC, SCORED, MINUTES = rec.TT, rec.TC, rec.scored, rec.minutes
P = EventProtocol(rec)
SEGS, LOTO, REGION, n_ev = P.segs, P.folds, P.region, P.n_ev
EPAIRS = pair_folds(y)
SHUF = list(StratifiedKFold(10, shuffle=True, random_state=1).split(X, y))
SCHEMES = {"shuffled 10-fold (leaky)": SHUF, "episode-pair folds (blocked)": EPAIRS}
SCHEME_COL = {"shuffled 10-fold (leaky)": NEUTRAL, "episode-pair folds (blocked)": BLUE}
boot = EpisodeBootstrap(rec)


def run(det, folds=None, **kw):
    return nested_run(rec, det, LOTO if folds is None else folds, SEGS, REGION, **kw)
'''),
md('''
## 2. Learning curves of per-sample classifiers

For each fold, the training set is subsampled to a fraction of its size (random samples, fixed seed) and the model
is scored on the full held-out fold. Two models: a random forest (the strongest panel model under shuffled CV) and
1-NN (the paper's IB1). Training balanced accuracy is measured on the subsample the model was fitted to; validation
balanced accuracy on the pooled out-of-fold predictions. This cell takes a few minutes.
'''),
code('''
FRACS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
LC_MODELS = {"Random forest": lambda: RandomForestClassifier(100, n_jobs=-1, random_state=0),
             "IB1 (1-NN)": PANEL["IB1 (1-NN)"]}
rng = np.random.default_rng(SEED)
lc_rows, PROBA = [], {}
t_start = time.time()
for mname, make in LC_MODELS.items():
    for sname, folds in SCHEMES.items():
        for frac in FRACS:
            pred, proba = np.zeros(N, int), np.full(N, np.nan)
            tr_scores, n_tr = [], []
            for tr, te in folds:
                sub = np.sort(rng.choice(tr, max(20, int(round(frac * len(tr)))), replace=False))
                m = make().fit(X[sub], y[sub])
                pred[te] = m.predict(X[te])
                if mname == "Random forest":
                    proba[te] = m.predict_proba(X[te])[:, 1]
                tr_scores.append(balanced_accuracy_score(y[sub], m.predict(X[sub])))
                n_tr.append(len(sub))
            if frac == 1.0:
                PROBA[(mname, sname)] = (proba, pred)
            lc_rows.append({"model": mname, "validation": sname, "fraction": frac,
                            "training samples (mean per fold)": float(np.mean(n_tr)),
                            "training BA": float(np.mean(tr_scores)),
                            "validation BA": balanced_accuracy_score(y, pred),
                            "validation accuracy": accuracy_score(y, pred)})
lc = save_table(pd.DataFrame(lc_rows), "04_learning_curves_per_sample", index=False)
print(f"learning curves: {time.time() - t_start:.0f} s")
lc.round(3)
'''),
code('''
fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
for ax, mname in zip(axes, LC_MODELS):
    for sname in SCHEMES:
        d = lc[(lc.model == mname) & (lc.validation == sname)]
        col = SCHEME_COL[sname]
        ax.plot(d["training samples (mean per fold)"], d["training BA"], "o--", color=col, ms=4, lw=1.2,
                label=f"training BA, {sname}")
        ax.plot(d["training samples (mean per fold)"], d["validation BA"], "o-", color=col, ms=5,
                label=f"validation BA, {sname}")
        label_points(ax, d["training samples (mean per fold)"], d["validation BA"], fmt="{:.3f}",
                     dy=-12 if sname.startswith("episode") else 6, color=col)
    tr = lc[lc.model == mname]["training BA"]
    ax.annotate(f"training BA {tr.min():.3f}-{tr.max():.3f} at every size, both protocols",
                (0.02, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 6), textcoords="offset points",
                fontsize=7, color=INK2)
    ax.axhline(0.5, color=INK, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel("balanced accuracy")
    ax.set_title(f"{mname}: learning curve", loc="left")
    ax.legend(loc="lower right", fontsize=7)
axes[-1].set_xlabel("training samples per fold (log scale)")
fig.tight_layout()
save_fig(fig, "04_learning_curves_per_sample")
plt.show()
'''),
md('''
**Reading the learning curves.**
- Under **shuffled CV** the validation curve climbs steadily with more data. More data means more training samples
  within a few milliseconds of every test sample, which is exactly what a memorising model exploits: the curve
  measures sampling density in time, not learning about eyes.
- Under **episode-pair folds** the validation curve stays near 0.5 at every training size. More data from the same
  recording does not help, because the held-out episodes contain no per-sample pattern that the training episodes
  share.
- Both models fit their training data almost perfectly (1-NN trivially, by memorising itself), so the training curve
  carries no information about generalisation.

## 3. Overfitting gap

The gap between training and validation balanced accuracy at the full training size.
'''),
code('''
full = lc[lc.fraction == 1.0].copy()
full["overfitting gap (train - validation)"] = full["training BA"] - full["validation BA"]
gap = save_table(full.set_index(["model", "validation"])[["training BA", "validation BA",
                 "overfitting gap (train - validation)"]], "04_overfitting_gap_per_sample")
display(gap.round(3))

fig, ax = plt.subplots(figsize=(9, 4.2))
labels = [f"{m}\\n{s}" for m, s in gap.index]
yy = np.arange(len(gap))[::-1]
b1 = ax.barh(yy + 0.2, gap["training BA"], height=0.38, color=AXIS, label="training BA")
b2 = ax.barh(yy - 0.2, gap["validation BA"], height=0.38,
             color=[SCHEME_COL[s] for _, s in gap.index], label="validation BA")
label_hbars(ax, b1, fmt="{:.3f}")
label_hbars(ax, b2, fmt="{:.3f}")
for yv, g in zip(yy, gap["overfitting gap (train - validation)"]):
    ax.annotate(f"gap {g:+.3f}", (1.12, yv), ha="left", va="center", fontsize=8, color=ORANGE,
                annotation_clip=False)
ax.axvline(0.5, color=INK, ls=":", lw=1)
ax.set_yticks(yy, labels, fontsize=8)
ax.set_xlim(0, 1.1)
ax.set_xlabel("balanced accuracy")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
ax.set_title("Overfitting gap: small under shuffled CV, ~0.5 under blocked CV", loc="left")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "04_overfitting_gap_per_sample")
plt.show()
'''),
md('''
**Finding.** Under shuffled CV the gap between training and validation is small (0.07 for the random forest, 0.03
for 1-NN), which would normally be read as "little overfitting". Under blocked CV the same models show a gap of about
0.5 (0.53 and 0.51): they fit the training episodes perfectly and generalise to none. **Leakage hides overfitting**: the shuffled validation set is effectively part of
the training set, so the usual train-vs-validation check cannot detect it.

## 4. Permutation null for the honest per-sample score

Is a per-sample BA of about 0.48–0.51 under episode-pair folds distinguishable from chance? The labels are shifted
circularly by at least 10 s (keeping episode lengths and autocorrelation), the episode-pair folds are rebuilt from
the shifted labels, and 1-NN and logistic regression are re-run on every surrogate.
'''),
code('''
NULL_MODELS = {"IB1 (1-NN)": PANEL["IB1 (1-NN)"], "Logistic": PANEL["Logistic"]}
N_PERM = 199
shifts = np.random.default_rng(SEED).integers(MIN_SHIFT, N - MIN_SHIFT + 1, N_PERM)
perm_rows, PERM = [], {}
t_start = time.time()
for mname, make in NULL_MODELS.items():
    obs = balanced_accuracy_score(y, predict_folds(make, X, y, EPAIRS))
    null = np.array([balanced_accuracy_score(np.roll(y, s), predict_folds(make, X, np.roll(y, s), pair_folds(np.roll(y, s))))
                     for s in shifts])
    PERM[mname] = (obs, null)
    perm_rows.append({"model": mname, "observed BA (episode pairs)": obs, "null mean": null.mean(),
                      "null 2.5%": np.quantile(null, 0.025), "null 97.5%": np.quantile(null, 0.975),
                      "p (observed >= null)": (1 + (null >= obs).sum()) / (1 + N_PERM)})
print(f"circular-shift nulls: {time.time() - t_start:.0f} s")
display(save_table(pd.DataFrame(perm_rows).set_index("model"), "04_permutation_null_per_sample").round(3))

fig, axes = plt.subplots(len(PERM), 1, figsize=(8, 3.2 * len(PERM)), sharex=True)
for ax, (mname, (obs, null)) in zip(np.atleast_1d(axes), PERM.items()):
    ax.hist(null, bins=np.linspace(0.2, 0.8, 31), color=AXIS)
    ax.axvline(obs, color=BLUE, lw=2)
    ax.annotate(f"observed {obs:.3f}", (obs, ax.get_ylim()[1] * 0.9), xytext=(5, 0), textcoords="offset points",
                fontsize=8, color=BLUE)
    for q in (0.025, 0.975):
        v = np.quantile(null, q)
        ax.axvline(v, color=INK2, ls=":", lw=1)
        ax.annotate(f"{q:.1%}: {v:.3f}", (v, ax.get_ylim()[1] * 0.6), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=INK2)
    ax.set_ylabel("surrogates")
    ax.set_title(f"{mname}: observed BA within the circular-shift null", loc="left")
np.atleast_1d(axes)[-1].set_xlabel("balanced accuracy, episode-pair folds")
fig.tight_layout()
save_fig(fig, "04_permutation_null_per_sample")
plt.show()
'''),
md('''
**Finding.**
- **1-NN (the paper's IB1):** observed BA 0.492 lies in the middle of the null (95% range 0.43–0.55; p = 0.42). Its
  honest score is exactly what labels unrelated to the signal produce.
- **Logistic regression:** observed BA 0.357 lies *below* the null's 2.5th percentile (0.39). It is systematically
  wrong, not merely uninformative: a linear model latches on to slow drift that differs between training and held-out
  episodes, and the drift points the wrong way. Below-chance scores are therefore not evidence of a hidden signal.
- The null distributions are not centred exactly on 0.5 and are several points wide (about 0.43–0.55 for 1-NN,
  0.39–0.63 for logistic regression): with 24 episodes, one blocked-CV run can land well away from 0.5 by luck,
  which is why every score in this project carries an interval.

## 5. ROC, precision–recall and calibration of out-of-fold probabilities

Random-forest probabilities for the closed class, pooled out of fold at the full training size. The three panels
are stacked: ROC (with AUC), precision–recall (with average precision) and a reliability diagram (with the observed
closed share per probability bin).
'''),
code('''
cal_rows = []
fig, axes = plt.subplots(3, 1, figsize=(7.5, 13))
for sname in SCHEMES:
    proba, pred = PROBA[("Random forest", sname)]
    col = SCHEME_COL[sname]
    fpr, tpr, _ = roc_curve(y, proba)
    auc = roc_auc_score(y, proba)
    axes[0].plot(fpr, tpr, color=col, label=f"{sname}: AUC {auc:.3f}")
    axes[0].annotate(f"AUC {auc:.3f}", (fpr[len(fpr) // 3], tpr[len(tpr) // 3]), xytext=(8, -8),
                     textcoords="offset points", fontsize=8, color=col)
    prec, rec_, _ = precision_recall_curve(y, proba)
    ap = average_precision_score(y, proba)
    axes[1].plot(rec_, prec, color=col, label=f"{sname}: AP {ap:.3f}")
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(proba, bins) - 1, 0, 9)
    mp = np.array([proba[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)])
    fo = np.array([y[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)])
    cnt = np.array([(idx == b).sum() for b in range(10)])
    ece = np.nansum(cnt / N * np.abs(fo - mp))
    brier = brier_score_loss(y, proba)
    axes[2].plot(mp, fo, "o-", color=col, ms=4, label=f"{sname}: Brier {brier:.3f}, ECE {ece:.3f}")
    label_points(axes[2], mp, fo, fmt="{:.2f}", dy=-12 if sname.startswith("episode") else 6, color=col)
    cal_rows.append({"validation": sname, "ROC AUC": auc, "average precision": ap, "Brier score": brier,
                     "log loss": log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6)), "ECE (10 bins)": ece,
                     "balanced accuracy": balanced_accuracy_score(y, pred)})
axes[0].plot([0, 1], [0, 1], color=INK2, ls=":", lw=1, label="chance")
axes[0].set_xlabel("false-positive rate")
axes[0].set_ylabel("true-positive rate")
axes[0].set_title("ROC, random forest (closed = positive)", loc="left")
axes[1].axhline(y.mean(), color=INK2, ls=":", lw=1, label=f"prevalence {y.mean():.3f}")
axes[1].set_xlabel("recall")
axes[1].set_ylabel("precision")
axes[1].set_title("Precision-recall, random forest", loc="left")
axes[2].plot([0, 1], [0, 1], color=INK2, ls=":", lw=1, label="perfect calibration")
axes[2].set_xlabel("mean predicted probability of 'closed' (10 bins)")
axes[2].set_ylabel("observed share closed")
axes[2].set_title("Reliability diagram, random forest", loc="left")
for ax in axes:
    ax.legend(loc="lower right" if ax is not axes[1] else "lower left", fontsize=8)
fig.tight_layout()
save_fig(fig, "04_roc_pr_calibration")
plt.show()
save_table(pd.DataFrame(cal_rows).set_index("validation"), "04_ranking_and_calibration").round(3)
'''),
md('''
**Finding.** Leakage inflates every view, not only accuracy. Under shuffled CV the ROC AUC is 0.984, the average
precision 0.982 and the Brier score 0.068; the reliability curve rises with the predicted probability (ECE 0.12, the
forest is under-confident but informative). Under blocked CV the AUC is 0.420 and the average precision 0.407, both
*below* the chance levels of 0.5 and 0.449 (the prevalence), and the Brier score rises to 0.335: the model's
confidence carries no information about the eye state, and if anything points the wrong way. An AUC or calibration
check run on shuffled folds would have passed the paper's model.

## 6. Confusion matrices of per-sample predictions

Counts per cell, with the share of the true class in brackets.
'''),
code('''
fig, axes = plt.subplots(2, 1, figsize=(5.5, 8.5))
cm_rows = []
for ax, sname in zip(axes, SCHEMES):
    _, pred = PROBA[("Random forest", sname)]
    cm = confusion_matrix(y, pred, labels=[0, 1])
    share = cm / cm.sum(1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\\n({share[i, j]:.1%})", ha="center", va="center", fontsize=10,
                    color="white" if share[i, j] > 0.5 else INK)
    ax.set_xticks([0, 1], ["predicted open", "predicted closed"])
    ax.set_yticks([0, 1], ["true open", "true closed"])
    ax.grid(False)
    ax.set_title(f"Random forest, {sname}\\nBA {balanced_accuracy_score(y, pred):.3f}", loc="left")
    cm_rows.append({"validation": sname, "TN (open->open)": cm[0, 0], "FP (open->closed)": cm[0, 1],
                    "FN (closed->open)": cm[1, 0], "TP (closed->closed)": cm[1, 1]})
fig.tight_layout()
save_fig(fig, "04_confusion_per_sample")
plt.show()
save_table(pd.DataFrame(cm_rows).set_index("validation"), "04_confusion_per_sample")
'''),
md('''
**Finding.** Under shuffled CV both classes are recognised well (recall 96% open, 90% closed). Under blocked CV
recall is 60% for open and 34% for closed: the forest leans towards the majority class and assigns large parts of
held-out episodes to the wrong state. Errors come in blocks of whole episodes, not as noise around a good model.

## 7. Overfitting of the transition detectors: resubstitution vs out-of-fold

Three numbers per detector (default parameters: B1 a = 16, b = 64; M1 γ = 0.5):
- **Resubstitution:** trained on the full recording and scored on the same recording (the classic "training score").
- **Out-of-fold, threshold chosen on the test results:** leave-one-transition-out scores, but the best threshold per
  type is picked after seeing them (optimistic).
- **Nested:** the honest result of notebook 03 (parameter and threshold chosen inside the training data).

Average precision (threshold-free) is shown for the first two.
'''),
code('''
DEFAULT = default_setups(rec)
FIXED = {k: run(d, fixed=f) for k, (d, f) in DEFAULT.items()}
RES = {"B1": run(StepDetector(rec)), "M1": run(TemplateDetector(rec))}
ALL = np.ones(N, bool)


def best_f1(cands, meta):
    """Pooled F1 with the best threshold per type chosen on the scored data themselves."""
    TPs, FPs = 0, 0
    for j, (c, _) in enumerate(meta):
        t, u = cands[j]
        sel = TC == c
        TP, FP = threshold_curve(t, u, TT[sel], SCORED[sel], TOL)
        F1 = 2 * TP / np.maximum(2 * TP + FP + (SCORED[sel].sum() - TP), 1)
        i = int(np.argmax(F1))
        TPs, FPs = TPs + TP[i], FPs + FP[i]
    return 2 * TPs / (2 * TPs + FPs + (n_ev - TPs))


def resubstitution(det):
    S, meta = det(ALL, TT, TC)
    U = standardize(S, background(N, ALL, TT))
    return {"cands": col_peaks(U, REGION), "meta": meta}


ofit_rows = []
for k, (det, fixed) in DEFAULT.items():
    rs = resubstitution(det)
    oof_c = FIXED[k]["cands"]
    nm = metrics(RES[k]["hit"], RES[k]["status"], n_ev, MINUTES)
    ofit_rows.append({"detector": k,
                      "AP, resubstitution": average_precision(rs, [0, 1], TT, TC, SCORED),
                      "AP, out-of-fold": average_precision(FIXED[k], [0, 1], TT, TC, SCORED),
                      "F1, resubstitution (best threshold)": best_f1(rs["cands"], rs["meta"]),
                      "F1, out-of-fold (best threshold, optimistic)": best_f1(oof_c, FIXED[k]["meta"]),
                      "F1, nested (honest)": nm["F1"]})
ofit = save_table(pd.DataFrame(ofit_rows).set_index("detector"), "04_detector_overfitting")
display(ofit.round(3))

fig, ax = plt.subplots(figsize=(9, 4.6))
cols = list(ofit.columns)
xx = np.arange(len(cols))
for i, (k, col) in enumerate((("B1", ORANGE), ("M1", BLUE))):
    bars = ax.bar(xx + (i - 0.5) * 0.38, ofit.loc[k].values, width=0.38, color=col, label=k)
    label_bars(ax, bars, fmt="{:.3f}")
ax.set_xticks(xx, [c.replace(", ", ",\\n", 1) for c in cols], fontsize=7)
ax.set_ylim(0, 1.12)
ax.set_ylabel("score")
ax.legend(loc="upper right")
ax.set_title("Detectors: resubstitution vs out-of-fold vs nested", loc="left")
fig.tight_layout()
save_fig(fig, "04_detector_overfitting")
plt.show()
'''),
md('''
**Finding.** The gap between resubstitution and out-of-fold scores measures overfitting of the learned weights; the
gap between "best threshold" and nested F1 measures the optimism of choosing a threshold on the test results.
- **B1** has no learned weights: resubstitution and out-of-fold AP are almost equal (0.834 vs 0.830), and choosing the
  threshold on the test results would add less than 0.01 F1 (0.816 vs 0.809).
- **M1** has 336 weights per type fitted to about ten transitions per type. It overfits moderately: AP drops from 0.876
  (resubstitution) to 0.798 (out-of-fold), and best-threshold F1 from 0.878 to 0.837. The nested threshold choice costs
  nothing here (0.837 both ways).
- On resubstitution M1 looks better than B1 (AP 0.876 vs 0.834); out of fold the order reverses (0.798 vs 0.830). A
  comparison made on training scores would have favoured the learned model. Only nested, out-of-fold numbers are
  reported as results.

## 8. Validation curves

### 8.1 Detection threshold

Out-of-fold F1 per transition type as a function of the robust-z threshold (default parameters), with the range of
thresholds the nested inner loop actually chose shaded. Labels give the F1 every 2 z-units; the star and the legend
give the maximum.
'''),
code('''
fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
vc_rows = []
for ax, (c, name) in zip(axes, ((1, "closures"), (0, "openings"))):
    sel = TC == c
    for k, col in (("B1", ORANGE), ("M1", BLUE)):
        j = [m[0] for m in FIXED[k]["meta"]].index(c)
        t, u = FIXED[k]["cands"][j]
        TP, FP = threshold_curve(t, u, TT[sel], SCORED[sel], TOL)
        F1c = 2 * TP / np.maximum(2 * TP + FP + (SCORED[sel].sum() - TP), 1)
        i = int(np.argmax(F1c))
        ax.plot(THR, F1c, color=col, lw=1.4,
                label=f"{k}, out-of-fold (default parameters); max F1 {F1c[i]:.3f} at z = {THR[i]:.2f} (star)")
        sel_pts = [q for q in range(0, len(THR), 8) if F1c[q] > 0]
        label_points(ax, THR[sel_pts], F1c[sel_pts], fmt="{:.2f}", color=col, dy=6 if k == "B1" else -12)
        ax.plot(THR[i], F1c[i], "*", color=col, ms=11)
        chosen = np.array([d[c][1] for d in RES[k]["chosen"]])
        ax.axvspan(chosen.min(), chosen.max(), color=col, alpha=0.12)
        vc_rows += [{"type": name, "detector": k, "threshold": h, "F1": f} for h, f in zip(THR, F1c)]
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 (out-of-fold)")
    ax.set_title(f"{name}: F1 vs threshold (shaded: thresholds chosen by the nested loop)", loc="left")
    ax.legend(loc="upper right", fontsize=7)
axes[-1].set_xlabel("threshold (robust z of the standardised score); labels every 2 z-units")
fig.tight_layout()
save_fig(fig, "04_validation_curve_threshold")
plt.show()
save_table(pd.DataFrame(vc_rows), "04_validation_curve_threshold", index=False);
'''),
md('''
**Finding.**
- **Closures** give a wide high region: M1 stays at F1 ≥ 0.86 for thresholds from about 8 to 12, and B1 at ≥ 0.90
  from about 8.25 to 10 (maximum 1.00 at z = 8.75, i.e. all 11 closures without a false alarm if the threshold were
  chosen on the test data). The thresholds the nested loop chose (shaded) lie on this region.
- **Openings** are harder: the curves peak lower (0.67 for B1, 0.76 for M1) and fall off faster, consistent with the
  smaller opening potentials. The nested choices again bracket the peak.
- The nested threshold choice is therefore close to what the test data would have preferred, and the detectors are not
  fragile to it for closures; for openings a threshold off by 1–2 z-units costs 0.1–0.2 F1.

### 8.2 Shrinkage of the template detector

M1's covariance shrinkage γ trades fit against stability: γ → 0 trusts the noisy 336 × 336 covariance, γ → 1 ignores
it (a plain template correlation). Resubstitution and out-of-fold AP are shown for a grid of γ: the classic
training-vs-validation curve.
'''),
code('''
GRID_G = [0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
g_rows = []
t_start = time.time()
for g in GRID_G:
    det = TemplateDetector(rec, gammas=(g,))
    oofr = run(det, fixed={1: (g, THR[0]), 0: (g, THR[0])})
    g_rows.append({"gamma": g, "AP, resubstitution": average_precision(resubstitution(det), [0, 1], TT, TC, SCORED),
                   "AP, out-of-fold": average_precision(oofr, [0, 1], TT, TC, SCORED)})
gt = save_table(pd.DataFrame(g_rows).set_index("gamma"), "04_validation_curve_shrinkage")
print(f"shrinkage grid: {time.time() - t_start:.0f} s")
display(gt.round(3))
fig, ax = plt.subplots(figsize=(8, 4))
xx = np.arange(len(GRID_G))
ax.plot(xx, gt["AP, resubstitution"], "o--", color=AXIS, label="resubstitution (training)")
ax.plot(xx, gt["AP, out-of-fold"], "o-", color=BLUE, label="out-of-fold (validation)")
label_points(ax, xx, gt["AP, resubstitution"], fmt="{:.3f}", color=INK2)
label_points(ax, xx, gt["AP, out-of-fold"], fmt="{:.3f}", dy=-12, color=BLUE)
ax.axvline(GRID_G.index(0.5), color=INK2, ls=":", lw=1, label="default gamma = 0.5")
ax.set_xticks(xx, [str(g) for g in GRID_G])
ax.set_ylim(0, 1.1)
ax.set_xlabel("shrinkage gamma")
ax.set_ylabel("average precision")
ax.set_title("M1 validation curve over covariance shrinkage", loc="left")
ax.legend(loc="lower center", fontsize=8)
fig.tight_layout()
save_fig(fig, "04_validation_curve_shrinkage")
plt.show()
'''),
md('''
**Finding.** This is a textbook bias–variance curve. With little shrinkage (γ = 0.01) the template fits the training
transitions closely (resubstitution AP 0.906) but generalises worst among the whitened variants (out-of-fold 0.716);
the train–validation gap shrinks steadily as γ grows (0.19 at γ = 0.01, 0.06 at γ = 0.9). Out-of-fold AP peaks at
γ = 0.7–0.9 (0.812–0.813) and falls again at γ = 0.99 (0.735), where the whitening that makes the template competitive
is almost removed. The nested grid {0.1, 0.5, 0.9} covers the good region; its usual choice for closures (0.5) is
slightly below the peak, so the reported M1 result is not tuned to the optimum.

## 9. Learning curve of the template detector

How many labelled transitions does M1 need? In every leave-one-transition-out fold, the detector is trained on only
*k* randomly chosen labelled closures and *k* openings from the training data (10 random draws per *k*; the
background excludes only the labelled transitions, as it would in practice). The score is out-of-fold average
precision over all 22 scored transitions. B1 learns no weights, so it appears as a reference line.
'''),
code('''
det_m1, _ = DEFAULT["M1"]
LO_W, HI_W = W_PRE + 8, W_POST + 8


def lc_ap(k, seed):
    rng = np.random.default_rng(seed)
    cands_all, meta = None, None
    for a, b, train in LOTO:
        avail = np.array([i for i, t in enumerate(TT) if t >= LO_W and t + HI_W <= N and train[t - LO_W:t + HI_W].all()])
        sub = []
        for c in (1, 0):
            idx = avail[TC[avail] == c]
            sub += list(idx if k is None else rng.choice(idx, min(k, len(idx)), replace=False))
        sub = np.sort(np.array(sub, int))
        S, meta = det_m1(train, TT[sub], TC[sub])
        U = standardize(S, background(N, train, TT[sub]))
        test = REGION.copy()
        test[:a], test[b:] = False, False
        cands = col_peaks(U, test)
        if cands_all is None:
            cands_all = [([], []) for _ in meta]
        for j, (p, u) in enumerate(cands):
            cands_all[j][0].append(p)
            cands_all[j][1].append(u)
    res = {"cands": [(np.concatenate(t), np.concatenate(u)) for t, u in cands_all], "meta": meta}
    return average_precision(res, [0, 1], TT, TC, SCORED)


KS = [1, 2, 3, 4, 6, 8]
N_REP = 10
t_start = time.time()
lcd = [{"labelled transitions per type": k, "draw": r, "AP": lc_ap(k, SEED + 100 * k + r)} for k in KS for r in range(N_REP)]
ap_all = lc_ap(None, SEED)
lcd.append({"labelled transitions per type": "all (about 10-11)", "draw": 0, "AP": ap_all})
lcd = save_table(pd.DataFrame(lcd), "04_learning_curve_detector", index=False)
print(f"detector learning curve: {time.time() - t_start:.0f} s; AP with all labels {ap_all:.3f} "
      f"(notebook 03 default-parameter AP: {average_precision(FIXED['M1'], [0, 1], TT, TC, SCORED):.3f})")
summ = lcd[lcd["labelled transitions per type"].isin(KS)].groupby("labelled transitions per type")["AP"].agg(
    ["mean", "min", "max"])
display(summ.round(3))

fig, ax = plt.subplots(figsize=(8, 4.2))
xs = list(KS) + [11]
means = list(summ["mean"]) + [ap_all]
ax.fill_between(KS, summ["min"], summ["max"], color=BLUE, alpha=0.15, label=f"M1, range over {N_REP} random draws")
ax.plot(xs, means, "o-", color=BLUE, label="M1, mean out-of-fold AP")
label_points(ax, xs, means, fmt="{:.3f}", color=BLUE)
ap_b1 = average_precision(FIXED["B1"], [0, 1], TT, TC, SCORED)
ax.axhline(ap_b1, color=ORANGE, ls="--", lw=1.4, label=f"B1 (no learned weights): AP {ap_b1:.3f}")
ax.set_xticks(xs, [str(k) for k in KS] + ["all"])
ax.set_ylim(0, 1.05)
ax.set_xlabel("labelled training transitions per type")
ax.set_ylabel("average precision (out-of-fold)")
ax.set_title("Learning curve of the template detector", loc="left")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
save_fig(fig, "04_learning_curve_detector")
plt.show()
'''),
md('''
**Finding.** With one labelled transition per type the template reaches AP 0.54; with three, 0.73; with six, 0.79; it
then levels off (0.80 with eight and with all labels). At every training size it stays below the label-free B1 rule
(AP 0.830). On this recording more labelled data does not make the learned detector better than the simple rule; a
multi-session dataset would be needed to see whether the template overtakes it with more varied training examples.

## 10. Event-level and state-level confusion matrices

**Events.** Rows are the true situation (a scored closure, a scored opening, or no transition), columns what the
detector reported within ±0.5 s (a closure, an opening, or nothing). The "no transition / nothing" cell is undefined
(not counted).

**States.** Per-sample confusion of the decoded eye state under leave-one-transition-out, for the paper's model and
for the two detectors followed by the latch.
'''),
code('''
def event_confusion(r):
    M = np.zeros((3, 3))
    used = np.zeros(len(r["t"]), bool)
    used[r["status"] != 0] = True
    for i in np.flatnonzero(SCORED):
        c = TC[i]
        row = 0 if c == 1 else 1
        if r["hit"][i]:
            M[row, row] += 1
            continue
        cand = np.flatnonzero(~used & (r["c"] != c) & (np.abs(r["t"] - TT[i]) <= TOL))
        if len(cand):
            used[cand[0]] = True
            M[row, 1 - row] += 1
        else:
            M[row, 2] += 1
    for j in np.flatnonzero(~used):
        M[2, 0 if r["c"][j] == 1 else 1] += 1
    M[2, 2] = np.nan
    return M


fig, axes = plt.subplots(2, 1, figsize=(6, 9))
ev_rows = []
for ax, k in zip(axes, ("B1", "M1")):
    M = event_confusion(RES[k])
    ax.imshow(np.nan_to_num(M), cmap="Blues", vmin=0, vmax=np.nanmax(M))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, "-" if np.isnan(M[i, j]) else f"{int(M[i, j])}", ha="center", va="center", fontsize=11,
                    color="white" if np.nan_to_num(M[i, j]) > np.nanmax(M) / 2 else INK)
    ax.set_xticks(range(3), ["detected closure", "detected opening", "nothing detected"])
    ax.set_yticks(range(3), ["true closure", "true opening", "no transition"])
    ax.grid(False)
    ax.set_title(f"{k}: event-level confusion (nested, leave-one-transition-out)", loc="left")
    ev_rows.append(pd.DataFrame(M, index=["true closure", "true opening", "no transition"],
                                columns=["detected closure", "detected opening", "nothing"]).assign(detector=k))
fig.tight_layout()
save_fig(fig, "04_confusion_events")
plt.show()
save_table(pd.concat(ev_rows), "04_confusion_events");
'''),
code('''
KSTAR_OOF = np.full(N, -1)
for a, b, train in LOTO:
    KSTAR_OOF[a:b] = KStar(blend=40).fit(X[train], y[train]).predict(X[a:b])
decoders = {"KStar per sample (paper's model)": KSTAR_OOF,
            "B1 + latch": latch(RES["B1"]["t"], RES["B1"]["c"], N)[1],
            "M1 + latch": latch(RES["M1"]["t"], RES["M1"]["c"], N)[1]}
fig, axes = plt.subplots(3, 1, figsize=(5.5, 12))
st_rows = []
for ax, (name, pred) in zip(axes, decoders.items()):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    share = cm / cm.sum(1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\\n({share[i, j]:.1%})", ha="center", va="center", fontsize=10,
                    color="white" if share[i, j] > 0.5 else INK)
    lo, hi = ci(boot.ba(pred))
    ax.set_xticks([0, 1], ["predicted open", "predicted closed"])
    ax.set_yticks([0, 1], ["true open", "true closed"])
    ax.grid(False)
    ax.set_title(f"{name}\\nBA {balanced_accuracy_score(y, pred):.3f} (95% CI {lo:.2f}-{hi:.2f})", loc="left")
    st_rows.append({"decoder": name, "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1],
                    "recall open": share[0, 0], "recall closed": share[1, 1],
                    "balanced accuracy": balanced_accuracy_score(y, pred), "BA 95% CI low": lo, "BA 95% CI high": hi})
fig.tight_layout()
save_fig(fig, "04_confusion_states")
plt.show()
save_table(pd.DataFrame(st_rows).set_index("decoder"), "04_confusion_states").round(3)
'''),
md('''
**Finding.**
- **Events.** Most errors are misses of openings and a few false openings; type confusions are rare (one for M1).
  Closures, which carry the largest frontal transient, are almost never missed.
- **States.** The paper's model leans towards "open" (recall 70% open, 32% closed). M1 + latch recognises 75% of open
  and 98% of closed samples; its open-state errors come in blocks (a missed opening keeps the state closed for a whole
  episode). B1 + latch recognises 92% of open but only 36% of closed samples, because its false "openings" shortly after
  closures flip the latch back to open.

## 11. Summary of the diagnostics

| Diagnostic | Per-sample classifiers | Transition detectors |
|---|---|---|
| Learning curve | Rises to 0.93–0.97 under shuffled CV (sampling density in time); flat at 0.44–0.49 under blocked CV | M1 levels off at AP ≈ 0.80 after about six labelled transitions per type, below the label-free B1 (0.83) |
| Overfitting | Train BA = 1 under both protocols; gap 0.03–0.07 under shuffled CV, 0.51–0.53 under blocked CV | M1: AP 0.876 → 0.798 from resubstitution to out-of-fold; B1: 0.834 → 0.830 |
| Chance level | 1-NN inside the circular-shift null (p = 0.42); logistic regression below it | AP far outside the circular-shift null (notebook 03) |
| Ranking / calibration | AUC 0.984, Brier 0.068 under leakage; AUC 0.420, Brier 0.335 under blocked CV | Thresholds on a broad F1 plateau; shrinkage curve peaks at γ = 0.7–0.9 |
| Confusion | Open recall 60%, closed 34% under blocked CV | Errors are mostly missed or false openings; closures almost always found |

Together with notebooks 02 and 03: every standard check that is run on leaky folds passes the paper's model; every
check run on time-respecting folds fails it; and the transition detectors pass the same checks under the honest
protocol.
'''),
code('''
print(f"notebook runtime: {time.time() - T0:.0f} s")
'''),
]
