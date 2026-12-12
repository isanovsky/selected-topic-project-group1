"""Specification of notebooks/03_Transition_Detection.ipynb."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 03 · Detecting eye-state transitions instead of classifying every sample

Notebook 02 showed that per-sample eye-state prediction is at chance once validation respects time, and
notebook 01 showed where the information is: in frontal ocular potentials at the moments the eyes close or open.
This notebook draws the consequence and changes the task.

**Question.** Can we detect *that the eyes just closed or opened*, instead of labelling every sample?

**Design.** 23 annotated transitions (12 closures, 11 openings), 22 of them scoreable. Each is held out in turn
(leave-one-transition-out, 2-s purge). Detectors are tuned only inside the training data (nested), and detections
are scored as events: a detection counts if it has the right type and lies within ±0.5 s of a not-yet-matched
annotation. We report precision, recall, F1, false alarms per minute and timing, with segment-bootstrap and
Wilson intervals, and test the detectors against a time-preserving null, alternative validation schemes and
ablations that include a negative control. Finally the detections are turned back into states and compared with
the paper's model on the same folds.
'''),
md('''
## 1. Setup
'''),
code(SETUP + '''
from scipy.ndimage import median_filter
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src.models import KStar
from src.evaluation import pair_folds, predict_folds, make_folds, forward_folds, EpisodeBootstrap, ci, wilson
from src.events import EventProtocol, match, metrics, optimal_counts, state_changes, latch
from src.detectors import (StepDetector, TemplateDetector, nested_run, froc, average_precision,
                           default_setups, null_ap)

TT, TC, SCORED, MINUTES = rec.TT, rec.TC, rec.scored, rec.minutes
P = EventProtocol(rec)
SEGS, LOTO, REGION, n_ev = P.segs, P.folds, P.region, P.n_ev
boot = EpisodeBootstrap(rec)


def run(det, folds=None, inner=None, **kw):
    """Nested evaluation on the leave-one-transition-out folds unless other folds are given."""
    return nested_run(rec, det, LOTO if folds is None else folds, SEGS if inner is None else inner, REGION, **kw)
'''),
md('''
## 2. The events to detect

A **transition** is the first sample of a new eye state in the video-based annotation (partly open eyes count as
open). We also mark **blinks**: closures that last less than 0.6 s, and the openings that end them.

**Which transitions are scored.** The learned detector (section 5) looks 0.5 s ahead and needs 1 s of history, so
transitions and detections are scored only between 1.00 s and 116.53 s. This drops one transition, the final
closure, 0.16 s before the file ends. Detections matched to it are ignored, not counted as false alarms.
'''),
code('''
events = rec.events_table()
print(f"{len(rec.ep_s)} episodes, {len(TT)} transitions: {int(TC.sum())} closures, {int((1 - TC).sum())} openings")
print(events.groupby(["category", "scored"]).size().rename("n").to_string())
print(f"\\nscored region: {rec.score_lo / FS:.2f}-{rec.score_hi / FS:.2f} s ({MINUTES:.2f} min); "
      f"{SCORED.sum()} scored transitions; unscored: {events.loc[~events.scored, ['time_s', 'type']].to_dict('records')}")
'''),
md('''
## 3. Task and evaluation protocol

| Element | Choice | Reason |
|---|---|---|
| Output | A list of (time, type) detections; type is closure or opening | A state tracker needs the direction, not only "something changed" |
| Matching | Same type, within ±0.5 s, one-to-one, closest pairs first | Event-based scoring with a tolerance collar, as in sound-event detection (Mesaros et al., 2016); ±0.5 s covers the lag between potential and annotation (notebook 01, section 10) |
| Metrics | Precision, recall, F1 (primary); false alarms per minute; timing error; decision delay | False alarms per minute is what a user would notice |
| Validation | **Leave-one-transition-out.** The recording is cut at the midpoints between scored transitions into 22 test segments, each with exactly one scored transition; training excludes the test segment ± 2 s | Blocked design for dependent data (Roberts et al., 2017). The purge only has to be wider than any feature window (1 s back, 0.5 s ahead); section 6.5 re-runs with 1.5-s and 4-s purges and on the episode-pair folds of notebook 02 |
| Tuning | **Nested.** Inside each training set, the same leave-one-transition-out loop chooses, per transition type, the parameter and threshold with the best F1 | No test transition influences any choice |
| Pooling | Detections from the 22 folds are pooled and matched once | Every sample is tested exactly once |
| Uncertainty | 2,000 bootstrap resamples of the 22 test segments (precision, F1, false-alarm rate); Wilson interval for recall; episode bootstrap for state-level BA | With 22 events the intervals are wide |
| Null | 199 circular shifts of the label sequence by ≥ 10 s, re-running the pipeline with default parameters | Keeps the temporal structure of signal and labels and breaks only their alignment |
| Decision delay | timing error + look-ahead + 0.25 s | A peak is confirmed only after 0.25 s of later scores |

The cell below checks the folds: no training sample inside a purged test segment, every sample tested once, one
scored transition per test segment.
'''),
code('''
P.check()
print(f"{len(LOTO)} leave-one-transition-out folds; test segments {np.diff(SEGS, axis=1).min() / FS:.2f}-"
      f"{np.diff(SEGS, axis=1).max() / FS:.2f} s long; every sample is tested exactly once; "
      f"every scored transition sits in its own test segment")
'''),
md('''
## 4. Baseline B0: the paper's model, turned into transitions

The paper's final model, KStar with blend 40, is trained per sample on each fold's training data and predicts the
held-out segment. B0's transitions are the samples where the predicted state changes, after an optional median
filter. Six filter lengths are reported and the best one is kept, **chosen after seeing the results**. This is the
only post-hoc choice in the notebook, and it favours the baseline.
'''),
code('''
t_start = time.time()
KSTAR_OOF = np.full(N, -1)
for a, b, train in LOTO:
    KSTAR_OOF[a:b] = KStar(blend=40).fit(X[train], y[train]).predict(X[a:b])
assert (KSTAR_OOF >= 0).all()
print(f"KStar (blend 40), per sample, leave-one-transition-out: accuracy {accuracy_score(y, KSTAR_OOF):.3f}, "
      f"balanced accuracy {balanced_accuracy_score(y, KSTAR_OOF):.3f}  [{time.time() - t_start:.0f} s]")

B0, rows = {}, []
for s in SMOOTH_S:
    w = int(round(s * FS)) | 1
    p = median_filter(KSTAR_OOF, size=w, mode="nearest") if w > 1 else KSTAR_OOF.copy()
    t, c = state_changes(rec, p)
    hit, status, off = match(TT, TC, SCORED, t, c)
    B0[s] = dict(pred=p, t=t, c=c, hit=hit, status=status)
    rows.append({"median filter (s)": s, "detections": len(t), **metrics(hit, status, n_ev, MINUTES),
                 "state BA": balanced_accuracy_score(y, p)})
b0_table = save_table(pd.DataFrame(rows).set_index("median filter (s)"), "03_b0_kstar_smoothing")
B0_BEST = b0_table["F1"].idxmax()
b0_table.round(3)
'''),
md('''
**Finding.** Per-sample balanced accuracy is 0.514: chance again, now on the event folds, as on the episode-pair
folds of notebook 02 (0.476). The raw predictions flip 2,758 times (about 1,400 per minute), so they "find" all 22
transitions by coincidence. Smoothing trades recall for false alarms; the best F1, 0.25 with a 1-s filter, still
comes with 17.7 false alarms per minute. **A state classifier that cannot tell the states apart cannot locate the
changes between them either.**
'''),
md('''
## 5. Two transition detectors

Each detector produces one score trace per transition type. Local maxima (one per ±0.25 s) above a threshold are
detections. Within each fold, scores are standardised by the median and MAD of the training background (samples
more than 0.75 s from any transition), so that thresholds mean the same thing in every fold (`src/detectors.py`).

**B1, frontal step (hand-crafted, causal).** On the AF3+AF4 average, d(t) is the mean of the last *a* samples minus
the mean of the *b* samples before them. Closures are peaks of d and openings peaks of −d. (a, b) ∈ {16, 32} ×
{64, 128} samples is tuned in the inner loop.

**M1, whitened spatio-temporal template (learned).**
- *Features.* For a candidate time t, all 14 channels in 24 bins of 62.5 ms spanning t − 1 s to t + 0.5 s, each
  channel minus its window mean (336 features).
- *Weights.* Per type, w = (Σ_γ)⁻¹ (μ_transition − μ_background): Fisher's discriminant with covariance shrinkage,
  the standard single-trial ERP classifier (Blankertz et al., 2011), used as a sliding matched filter in coloured
  noise. μ_transition averages the training transitions' windows, jittered by up to ±62.5 ms;
  Σ_γ = (1 − γ)Σ + γνI with ν the mean eigenvalue and γ ∈ {0.5, 0.1, 0.9} tuned in the inner loop.
- *Look-ahead.* M1 looks 0.5 s ahead; section 6.5 removes it.

| Constant | Value |
|---|---|
| Matching tolerance | ±0.5 s |
| Purge | 2 s on each side |
| Minimum peak separation | 0.25 s (within a type) |
| Background | samples > 0.75 s from any transition |
| Threshold grid | robust z from 1 to 20 in steps of 0.25 |
| Inner-loop ties | middle of the best-F1 threshold plateau; first parameter listed |
'''),
md('''
## 6. Results

### 6.1 Main result

Nested leave-one-transition-out, 22 scored transitions, ±0.5 s, type-aware. B0 is listed at its best post-hoc
smoothing.
'''),
code('''
t_start = time.time()
DET_B1, DET_M1 = StepDetector(rec), TemplateDetector(rec)
RES = {"B1": run(DET_B1), "M1": run(DET_M1)}
print(f"nested leave-one-transition-out for B1 and M1: {time.time() - t_start:.0f} s")

NAMES = {"B0": f"B0 KStar states -> changes (median {B0_BEST} s, best of {len(SMOOTH_S)})",
         "B1": "B1 frontal step detector", "M1": "M1 whitened spatio-temporal template"}


def summary_row(hit, status, det_t, det_c):
    m = metrics(hit, status, n_ev, MINUTES)
    bm = P.boot(hit, status, det_t)
    ag_hit, ag_status, _ = match(TT, np.zeros_like(TC), SCORED, det_t, np.zeros_like(det_c))
    return {"TP": m["TP"], "FP": m["FP"], "FN": m["FN"],
            "precision": m["precision"], "precision 95% CI": "%.2f-%.2f" % ci(bm["precision"]),
            "recall": m["recall"], "recall 95% CI (Wilson)": "%.2f-%.2f" % wilson(m["TP"], n_ev),
            "F1": m["F1"], "F1 95% CI": "%.2f-%.2f" % ci(bm["F1"]),
            "false alarms/min": m["FA_per_min"], "FA/min 95% CI": "%.1f-%.1f" % ci(bm["FA_per_min"]),
            "type-agnostic F1": metrics(ag_hit, ag_status, n_ev, MINUTES)["F1"]}


main_rows = {NAMES["B0"]: summary_row(B0[B0_BEST]["hit"], B0[B0_BEST]["status"], B0[B0_BEST]["t"], B0[B0_BEST]["c"])}
for k in ("B1", "M1"):
    r = RES[k]
    main_rows[NAMES[k]] = summary_row(r["hit"], r["status"], r["t"], r["c"])
main_table = save_table(pd.DataFrame(main_rows).T, "03_main_result")
main_table
'''),
md('''
The figure shows the three headline metrics per detector, with every value written on its bar.
'''),
code('''
mt = main_table[["precision", "recall", "F1"]].astype(float)
fig, ax = plt.subplots(figsize=(8, 4.2))
xx = np.arange(3)
for i, (k, col) in enumerate((("B0", NEUTRAL), ("B1", ORANGE), ("M1", BLUE))):
    bars = ax.bar(xx + (i - 1) * 0.27, mt.loc[NAMES[k]].values, width=0.27, color=col, label=NAMES[k])
    label_bars(ax, bars, fmt="{:.2f}")
ax.set_xticks(xx, ["precision", "recall", "F1"])
ax.set_ylim(0, 1.1)
ax.set_ylabel("score (22 scored transitions)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
ax.set_title("Transition detection: both detectors far ahead of the paper's model", loc="left")
fig.tight_layout()
save_fig(fig, "03_main_result")
plt.show()
'''),
md('''
**Finding.**
- **Both detectors work, and they are close.** M1: F1 0.84, precision 0.86, recall 0.82, 1.6 false alarms per
  minute. B1: F1 0.81, precision 0.76, recall 0.86, 3.1 false alarms per minute.
- **The intervals are wide, as expected with 22 events.** Recall from 0.61 to 0.93 is compatible with M1's 18/22.
- **B0 is far behind.** F1 0.25, with 17.7 false alarms per minute.
- **M1's type-agnostic F1 (0.88) exceeds its typed F1**: one of its detections is a closure at the moment of a true
  opening.

### 6.2 By transition type, and how the detectors fail
'''),
code('''
for k in ("B1", "M1"):
    r = RES[k]
    for j in np.flatnonzero(r["status"] == 0):
        i = np.searchsorted(TT, r["t"][j], side="right") - 1
        print(f"{k} false alarm: {'closure' if r['c'][j] else 'opening'} at {r['t'][j] / FS:6.2f} s; previous transition: "
              f"{'closure' if TC[i] else 'opening'} at {TT[i] / FS:6.2f} s ({(r['t'][j] - TT[i]) / FS:.2f} s before)")
rows = []
for k in ("B1", "M1"):
    r = RES[k]
    for c, name in ((1, "closures"), (0, "openings")):
        m = SCORED & (TC == c)
        rows.append({"detector": k, "type": name, "detected": f"{int(r['hit'][m].sum())}/{int(m.sum())}",
                     "false alarms": int(((r["status"] == 0) & (r["c"] == c)).sum()),
                     "median timing error (s)": np.nanmedian(r["offset"][m]) / FS,
                     "max |timing error| (s)": np.nanmax(np.abs(r["offset"][m])) / FS})
    for cat in ("closure, sustained", "closure, blink", "opening after sustained", "opening after blink"):
        m = SCORED & (rec.category == cat)
        rows.append({"detector": k, "type": cat, "detected": f"{int(r['hit'][m].sum())}/{int(m.sum())}"})
save_table(pd.DataFrame(rows).set_index(["detector", "type"]), "03_by_type").fillna("").round(3)
'''),
code('''
for k in ("B1", "M1"):
    ch = RES[k]["chosen"]
    for c, name in ((1, "closure"), (0, "opening")):
        prm = pd.Series([str(d[c][0]) for d in ch]).value_counts().to_dict()
        thr = np.array([d[c][1] for d in ch])
        print(f"{k} {name:8s}: parameter chosen {prm}; threshold (robust z) median {np.median(thr):.2f}, "
              f"range {thr.min():.2f}-{thr.max():.2f}")
'''),
md('''
**By type.** Closures are easier: B1 finds 11/11 and M1 10/11; each finds 8 of 11 openings. Every B1 false alarm
is an opening; M1 has one closure and two opening false alarms. M1's detections sit on the annotation (median
timing error ≈ 0); B1 fires about 0.12 s *before* annotated closures, near the peak of the frontal transient.

**Inner-loop choices** are stable across folds for closures (B1 always (16, 64); M1 always γ = 0.5) and less so for
openings, consistent with the smaller opening potentials.

The first figure shows every pooled out-of-fold detection on the 117-s timeline. The second shows M1's out-of-fold
score traces, divided by each fold's threshold, so that 1 is the detection line throughout.
'''),
code('''
fig, ax = plt.subplots(figsize=(11, 3.4))
rows_plot = [("annotation", None), ("B0", B0[B0_BEST]), ("B1", RES["B1"]), ("M1", RES["M1"])]
for yi, (name, r) in enumerate(rows_plot[::-1]):
    if r is None:
        for t, c, w in zip(TT, TC, SCORED):
            ax.plot(t / FS, yi, marker="v" if c == 1 else "^", ms=7, ls="none",
                    color=(BLUE if c == 1 else ORANGE) if w else NEUTRAL)
        continue
    for t, c, s in zip(r["t"], r["c"], r["status"]):
        col = BLUE if c == 1 else ORANGE
        ax.plot(t / FS, yi, marker="v" if c == 1 else "^", ms=7, ls="none",
                mfc=col if s == 1 else "white", mec=col, mew=1.2)
    for t in TT[SCORED & ~r["hit"]]:
        ax.plot(t / FS, yi, marker="x", ms=7, color=INK, ls="none")
labels = []
for name, r in rows_plot:
    if r is None:
        labels.append(f"annotation ({int(SCORED.sum())} scored)")
    else:
        mm = metrics(r["hit"], r["status"], n_ev, MINUTES)
        labels.append(f"{name}: TP {mm['TP']}, FP {mm['FP']}, FN {mm['FN']}")
ax.set_yticks(range(len(rows_plot)))
ax.set_yticklabels(labels[::-1])
ax.set_ylim(-0.6, len(rows_plot) - 0.4)
ax.set_xlim(0, N / FS + 1)
ax.set_xlabel("time (s)")
ax.grid(axis="y", visible=False)
ax.set_title("Detections against annotations (pooled out-of-fold)", loc="left")
handles = [plt.Line2D([], [], marker="v", ls="none", color=BLUE, ms=7, label="closure"),
           plt.Line2D([], [], marker="^", ls="none", color=ORANGE, ms=7, label="opening"),
           plt.Line2D([], [], marker="v", ls="none", mfc="white", mec=INK2, ms=7, label="false alarm (hollow)"),
           plt.Line2D([], [], marker="x", ls="none", color=INK, ms=7, label="missed transition"),
           plt.Line2D([], [], marker="v", ls="none", color=NEUTRAL, ms=7, label="unscored transition")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5)
fig.tight_layout()
save_fig(fig, "03_detection_timeline")
plt.show()

oof = RES["M1"]["oof"]
fig, axes = plt.subplots(2, 1, figsize=(11, 5.2))
tsec = np.arange(N) / FS
for ax, (lo, hi) in zip(axes, [(0, 36), (90, N / FS)]):
    m = (tsec >= lo) & (tsec < hi)
    ax.plot(tsec[m], oof[m, 1], color=BLUE, lw=1.1, label="closure detector")
    ax.plot(tsec[m], oof[m, 0], color=ORANGE, lw=1.1, label="opening detector")
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    for t, c in zip(TT, TC):
        if lo <= t / FS < hi:
            ax.axvline(t / FS, color=BLUE if c == 1 else ORANGE, lw=0.8, ls="-" if c == 1 else "--", alpha=0.6)
    for t, c, s in zip(RES["M1"]["t"], RES["M1"]["c"], RES["M1"]["status"]):
        if lo <= t / FS < hi:
            v = oof[t, c]
            ax.annotate(f"{v:.1f}", (t / FS, v), xytext=(0, 4), textcoords="offset points", fontsize=7,
                        ha="center", color=BLUE if c == 1 else ORANGE)
    for a, b, _ in LOTO:
        if lo < a / FS < hi:
            ax.axvline(a / FS, color=AXIS, lw=0.6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-1.5, max(3.0, np.nanmax(oof[m]) * 1.12))
    ax.set_ylabel("score / fold threshold")
axes[0].set_title("M1 out-of-fold scores; labels = score/threshold at each detection (dotted line = threshold)", loc="left")
axes[1].set_xlabel("time (s)")
axes[0].legend(loc="upper right", ncol=2)
fig.tight_layout()
save_fig(fig, "03_m1_score_traces")
plt.show()
'''),
md('''
**How the detectors fail.**
- **Missed by both:** the opening at 94.34 s, which ends a 7.6-s closure and shows no clear transient, and the blink
  opening at 111.63 s, whose potential overlaps the closure 0.56 s earlier.
- **B1's six false alarms are all openings.** Four come 0.36–0.73 s after a closure, when the closure transient
  decays and looks like a negative step; the other two follow the last blink.
- **M1's three false alarms.** Two are openings during open periods (37.15 s, 83.87 s); the third is a closure at
  111.62 s, coinciding with the true blink opening (a type error).

Which kind of false alarm a detector makes matters in section 7.

### 6.3 Leakage and scoring audit

Two checks on the machinery itself:
- **Label isolation.** For every fold, the held-out transition is deleted from the label list (folds unchanged) and
  the full nested pipeline is re-run. If that label reached training, standardisation, or the choice of parameter or
  threshold, the fold's detections would change.
- **Matching.** The greedy closest-first matcher is compared with an optimal one-to-one assignment (Hungarian
  algorithm).
'''),
code('''
lists = {f"B0, median {s} s": B0[s] for s in SMOOTH_S}
lists.update({k: RES[k] for k in ("B1", "M1")})
agree = {name: optimal_counts(rec, r["t"], r["c"]) == (int(r["hit"].sum()), int((r["status"] == 0).sum()))
         for name, r in lists.items()}
print(f"greedy matching gives the same TP and FP counts as an optimal assignment for "
      f"{sum(agree.values())}/{len(agree)} detection lists", "" if all(agree.values()) else agree)

t_start = time.time()
scored_idx = np.flatnonzero(SCORED)
audit = {}
for key, det in (("B1", DET_B1), ("M1", DET_M1)):
    n_same = 0
    for k, fold in enumerate(LOTO):
        keep = np.arange(len(TT)) != scored_idx[k]
        r0 = run(det, [fold])
        r1 = run(det, [fold], ev_t=TT[keep], ev_c=TC[keep], ev_w=SCORED[keep])
        n_same += bool(np.array_equal(r0["t"], r1["t"]) and np.array_equal(r0["c"], r1["c"])
                       and np.allclose(r0["u"], r1["u"]) and r0["chosen"] == r1["chosen"])
    audit[key] = n_same
    print(f"{key}: with the held-out transition deleted from the labels, the fold's detections and inner-loop "
          f"choices are unchanged in {n_same}/{len(LOTO)} folds")
save_json({"matching_agrees": agree, "label_isolation_unchanged_folds": audit, "folds": len(LOTO)}, "03_audit")
print(f"[{time.time() - t_start:.0f} s]")
'''),
md('''
Both checks pass: no held-out label influences its own fold, and the scores do not depend on the greedy matcher.

### 6.4 Threshold-free view and a time-preserving null

The curves use one common threshold for both types and default parameters (B1: a = 16, b = 64; M1: γ = 0.5), so
they show the recall/false-alarm trade-off without any tuning. Average precision (AP) summarises each curve. The
nested operating points can lie above the curves, because they use per-type thresholds and tuned parameters.
'''),
code('''
DEFAULT = default_setups(rec)
FIXED = {k: run(d, fixed=f) for k, (d, f) in DEFAULT.items()}
AP = {k: average_precision(FIXED[k], [0, 1], TT, TC, SCORED) for k in FIXED}

fig, ax = plt.subplots(figsize=(8, 5))
for k, col in (("B1", ORANGE), ("M1", BLUE)):
    R, FA = froc(rec, FIXED[k], [0, 1], MINUTES)
    ax.plot(FA, R, color=col, lw=1.6, drawstyle="steps-post", label=f"{k}, default parameters (AP {AP[k]:.3f})")
    m = metrics(RES[k]["hit"], RES[k]["status"], n_ev, MINUTES)
    ax.plot(m["FA_per_min"], m["recall"], "o", ms=8, mfc=col, mec="white", mew=1.5, label=f"{k}, nested operating point")
    ax.annotate(f"{k}: recall {m['recall']:.3f}, {m['FA_per_min']:.2f} FA/min", (m["FA_per_min"], m["recall"]),
                xytext=(6, -12 if k == "B1" else 6), textcoords="offset points", fontsize=7, color=col)
for s in SMOOTH_S:
    m = metrics(B0[s]["hit"], B0[s]["status"], n_ev, MINUTES)
    ax.plot(m["FA_per_min"], m["recall"], "s", ms=6, color=NEUTRAL)
    ax.annotate(f"{s} s: {m['recall']:.2f}", (m["FA_per_min"], m["recall"]), xytext=(4, -3),
                textcoords="offset points", fontsize=7, color=INK2)
ax.plot([], [], "s", color=NEUTRAL, label="B0, labelled by median-filter length: recall")
ax.set_xscale("symlog", linthresh=1)
ax.set_xlim(0, 2000)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel("false alarms per minute (linear below 1, log above)")
ax.set_ylabel("recall (22 scored transitions)")
ax.set_title("Recall against false-alarm rate, pooled out-of-fold", loc="left")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
save_fig(fig, "03_froc")
plt.show()
'''),
md('''
The two curves cross several times and neither dominates; their AP values (0.83 for B1, 0.80 for M1) are close.
Every smoothed B0 variant needs far more false alarms than either detector for the same recall.

**Time-preserving null.** Each surrogate shifts the label sequence circularly by at least 10 s and re-runs the
detector with default parameters, including M1's training. Signal and labels keep their own temporal structure
(episode lengths, drift, autocorrelation); only their alignment is broken. This tests whether the pipeline (peak
picking, tolerance windows, fold structure) could produce such AP values without a real time-locked signal. It
takes a minute or two.
'''),
code('''
t_start = time.time()
NULL = {k: null_ap(rec, d, f, REGION) for k, (d, f) in DEFAULT.items()}
P_NULL = {k: (1 + (NULL[k] >= AP[k]).sum()) / (1 + N_SURR) for k in NULL}
print(f"circular-shift null, {N_SURR} surrogates per detector [{time.time() - t_start:.0f} s]")
null_tab = pd.DataFrame({k: {"observed AP": AP[k], "null median": np.median(NULL[k]),
                             "null 95th percentile": np.quantile(NULL[k], 0.95), "null max": NULL[k].max(),
                             "p (one-sided)": P_NULL[k], "p (Holm, 2 detectors)": min(1, 2 * max(P_NULL.values()))}
                         for k in NULL}).T
display(save_table(null_tab.round(4), "03_null_average_precision"))
save_array(np.column_stack([NULL["B1"], NULL["M1"]]), "03_null_ap_surrogates", ["B1", "M1"])

fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.linspace(0, 1, 41)
for k, col in (("B1", ORANGE), ("M1", BLUE)):
    ax.hist(NULL[k], bins=bins, color=col, alpha=0.45, label=f"{k} null (circular label shifts)")
    ax.axvline(AP[k], color=col, lw=2, label=f"{k} observed")
top = ax.get_ylim()[1]
for k, col, h, side in (("B1", ORANGE, 0.62, 1), ("M1", BLUE, 0.48, -1)):
    ax.annotate(f"{k} observed AP {AP[k]:.3f}", (AP[k], top * h), xytext=(6 * side, 0), textcoords="offset points",
                ha="left" if side > 0 else "right", fontsize=7, color=col)
    q95 = np.quantile(NULL[k], 0.95)
    ax.plot([q95, q95], [0, top * (h - 0.25)], color=col, ls=":", lw=1)
    ax.annotate(f"{k} null 95th percentile {q95:.3f}", (q95, top * (h - 0.25)), xytext=(6, 0),
                textcoords="offset points", fontsize=7, color=col)
ax.set_xlabel("average precision (both transition types pooled)")
ax.set_ylabel("surrogates")
ax.legend(loc="upper center", fontsize=8, ncol=2)
ax.set_title("Observed AP against a time-preserving null", loc="left")
fig.tight_layout()
save_fig(fig, "03_null_average_precision")
plt.show()
'''),
md('''
No surrogate comes close; the largest null AP is about 0.2, and p = 0.005 is the smallest value 199 surrogates can
give (Holm-adjusted over the two detectors, p = 0.01). This rules out a pipeline artifact. *How well* transitions
can be detected is known only to within the intervals of section 6.1.

### 6.5 Paired comparisons

The same segment resamples are applied to both members of each pair.
'''),
code('''
BOOT = {k: P.boot(RES[k]["hit"], RES[k]["status"], RES[k]["t"]) for k in ("B1", "M1")}
BOOT["B0"] = P.boot(B0[B0_BEST]["hit"], B0[B0_BEST]["status"], B0[B0_BEST]["t"])
F1 = {k: metrics(RES[k]["hit"], RES[k]["status"], n_ev, MINUTES)["F1"] for k in ("B1", "M1")}
F1["B0"] = metrics(B0[B0_BEST]["hit"], B0[B0_BEST]["status"], n_ev, MINUTES)["F1"]
pairs = []
for a_, b_ in (("M1", "B1"), ("M1", "B0"), ("B1", "B0")):
    d = BOOT[a_]["F1"] - BOOT[b_]["F1"]
    lo, hi = ci(d)
    pairs.append({"comparison": f"{a_} - {b_}", "delta F1": F1[a_] - F1[b_], "95% CI low": lo, "95% CI high": hi,
                  "share of bootstrap delta <= 0": float(np.mean(d[np.isfinite(d)] <= 0))})
save_table(pd.DataFrame(pairs).set_index("comparison"), "03_paired_f1").round(3)
'''),
md('''
- **Both detectors beat B0 decisively.**
- **M1 versus B1 is undecided.** The interval for ΔF1 runs from about −0.10 to +0.15, and in about a third of the
  resamples M1 is not ahead. We make no claim that the learned template is better.

### 6.6 Robustness, validation schemes and ablations

Every variant re-runs the full nested pipeline:
- **Tolerance** ±0.25 s and ±1 s (the inner loop uses the same tolerance).
- **Purge** 1.5 s and 4 s, in outer and inner loops.
- **Episode pairs:** the 12 folds of notebook 02 (whole (open, closed) pair held out, 4-s purge) — the folds of the
  paper's honest result.
- **Forward chaining:** each test segment predicted from the *past* only, when at least 3 earlier transitions of each
  type are available (14 transitions).
- **Look-ahead** 0.25 s and 0 s for M1.
- **Ablations of M1:** frontal channels only; AF3 + AF4 only; posterior channels only (negative control); no
  whitening (a plain template correlation).

This cell takes a couple of minutes.
'''),
code('''
def eval_row(r, tol=TOL, ev_w=SCORED, seg_w=None, minutes=MINUTES, look=W_POST):
    hit, st, off = match(TT, TC, ev_w, r["t"], r["c"], tol)
    m = metrics(hit, st, int(ev_w.sum()), minutes)
    lo, hi = ci(P.boot(hit, st, r["t"], ev_w, seg_w)["F1"])
    return {"events": int(ev_w.sum()), "F1": m["F1"], "lo": lo, "hi": hi, "precision": m["precision"],
            "recall": m["recall"], "FA/min": m["FA_per_min"], "median decision delay (s)": P.decision_delay_s(off, look)}


LOPO = pair_folds(y)
PAIRS = np.c_[rec.ep_s[0::2], rec.ep_e[1::2]]
PAIR_FOLDS = make_folds(PAIRS, N, PAIR_GAP)
assert all(np.array_equal(np.flatnonzero(train), tr) and np.array_equal(np.arange(a, b), te)
           for (a, b, train), (tr, te) in zip(PAIR_FOLDS, LOPO))
FWD, FWD_KEEP = forward_folds(rec, SEGS)
FWD_EV = SCORED & FWD_KEEP[P.seg_of_ev]
rng_fwd = np.random.default_rng(SEED + 1)
kept = np.flatnonzero(FWD_KEEP)
SEG_W_FWD = np.stack([np.bincount(kept[rng_fwd.integers(0, len(kept), len(kept))], minlength=len(SEGS))
                      for _ in range(N_BOOT)]).astype(float)
FWD_MIN = P.seg_min[FWD_KEEP].sum()
print(f"episode pairs: {len(PAIR_FOLDS)} folds; forward chaining: {len(FWD)} folds "
      f"({int(FWD_EV.sum())} scored transitions with >= 3 earlier transitions of each type)")

t_start = time.time()
ROB, RUNS = {}, {}
for key, det in (("B1", DET_B1), ("M1", DET_M1)):
    look = 0 if key == "B1" else W_POST
    ROB[("primary", key)] = eval_row(RES[key], look=look)
    for tol_s in (0.25, 1.0):
        tol = int(tol_s * FS)
        ROB[(f"tolerance +-{tol_s} s", key)] = eval_row(run(det, tol=tol), tol=tol, look=look)
    for gap_s in (1.5, 4.0):
        gap = int(gap_s * FS)
        RUNS[("purge", gap_s, key)] = run(det, make_folds(SEGS, N, gap), gap=gap)
        ROB[(f"purge {gap_s} s", key)] = eval_row(RUNS[("purge", gap_s, key)], look=look)
    RUNS[("pairs", key)] = run(det, PAIR_FOLDS)
    ROB[("episode pairs, 4-s purge (notebook 02 folds)", key)] = eval_row(RUNS[("pairs", key)], look=look)
    RUNS[("forward", key)] = run(det, FWD)
    ROB[("forward chaining (past only)", key)] = eval_row(RUNS[("forward", key)], ev_w=FWD_EV, seg_w=SEG_W_FWD,
                                                          minutes=FWD_MIN, look=look)
for w_post in (FS // 4, 0):
    RUNS[("look", w_post)] = run(TemplateDetector(rec, w_post=w_post))
    ROB[(f"look-ahead {w_post / FS} s", "M1")] = eval_row(RUNS[("look", w_post)], look=w_post)
ABL = {"frontal channels only (AF3, F7, F8, AF4)": TemplateDetector(rec, chans=FRONTAL),
       "AF3 + AF4 only": TemplateDetector(rec, chans=FRONTAL_PAIR),
       "posterior channels only (P7, O1, O2, P8) - negative control": TemplateDetector(rec, chans=POSTERIOR),
       "no whitening (plain template correlation)": TemplateDetector(rec, whiten=False)}
for name, det in ABL.items():
    RUNS[("ablation", name)] = run(det)
    ROB[(name, "M1")] = eval_row(RUNS[("ablation", name)])
print(f"robustness and ablation runs: {time.time() - t_start:.0f} s")
for key in ("B1", "M1"):
    lost = TT[SCORED & RES[key]["hit"] & ~RUNS[("purge", 4.0, key)]["hit"]] / FS
    print(f"{key}: transitions found with the 2-s purge but missed with the 4-s purge: {np.round(lost, 2).tolist()} s")
rob_table = pd.DataFrame(ROB).T
rob_table.index.names = ["variant", "detector"]
save_table(rob_table, "03_robustness_ablations")
rob_table.assign(**{"F1 95% CI": [f"{a:.2f}-{b:.2f}" for a, b in zip(rob_table.lo, rob_table.hi)]}).drop(
    columns=["lo", "hi"]).round(3)
'''),
code('''
variants = list(dict.fromkeys(v for v, _ in ROB))
fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(variants) + 1.4))
for i, v in enumerate(variants):
    for key, col, dy in (("B1", ORANGE, 0.17), ("M1", BLUE, -0.17)):
        if (v, key) in ROB:
            r = ROB[(v, key)]
            ax.plot([r["lo"], r["hi"]], [i + dy] * 2, color=col, lw=1.6)
            ax.plot(r["F1"], i + dy, "o", color=col, ms=5)
            ax.annotate(f"{r['F1']:.2f}", (r["hi"], i + dy), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=col)
ax.axvline(ROB[("primary", "M1")]["F1"], color=BLUE, lw=0.8, ls=":")
ax.axvline(F1["B0"], color=NEUTRAL, lw=1.2, ls="--")
ax.set_yticks(range(len(variants)), variants)
ax.invert_yaxis()
ax.set_xlim(0, 1.08)
ax.set_xlabel("event F1 (95% segment-bootstrap CI); label = point estimate")
ax.grid(axis="y", visible=False)
ax.plot([], [], "o-", color=BLUE, label="M1 whitened template")
ax.plot([], [], "o-", color=ORANGE, label="B1 frontal step")
ax.plot([], [], ls="--", color=NEUTRAL, label=f"B0, best post-hoc smoothing (F1 {F1['B0']:.2f})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
ax.set_title("Robustness, validation schemes and ablations", loc="left")
fig.tight_layout()
save_fig(fig, "03_robustness_ablations")
plt.show()
'''),
md('''
- **Validation schemes.** Every M1 and B1 interval overlaps the primary one. Point estimates are lowest with a 4-s
  purge (M1 0.73, B1 0.78), on the episode-pair folds (0.73 for both), and under forward chaining (0.72–0.73, 14
  transitions). With a 4-s purge M1 loses three transitions; we attribute this to variance in the inner-loop choices,
  which rest on about ten training transitions per type (an inference, not tested directly).
- **Look-ahead.** M1 needs it: F1 0.84 with 0.5 s (median decision delay 0.75 s), 0.82 with 0.25 s and 0.77 with
  none. B1 is causal and reaches 0.81 with a delay of about 0.15 s. **For an online system the simple causal rule is
  the natural choice: on this evidence it is at least as good, and it has no learned weights.**
- **Ablations.** The information is frontal: posterior channels alone give F1 0.23, close to B0, while frontal
  channels alone give 0.79 and AF3 + AF4 alone 0.77. Adding the other ten channels moves M1 from 0.79 to 0.84, a gain
  smaller than either interval. Whitening is what makes a template competitive: without it, F1 is 0.63.

### 6.7 Per-transition audit

Each row is one annotated transition; "hit" gives the timing error of the matched detection; the last column is M1
without look-ahead.
'''),
code('''
tab = events.copy()
for k in ("B1", "M1"):
    r = RES[k]
    tab[k] = np.where(~SCORED, "unscored", np.where(r["hit"], [f"hit {o / FS:+.2f} s" for o in np.nan_to_num(r["offset"])], "missed"))
tab["M1, look-ahead 0 s"] = np.where(~SCORED, "unscored", np.where(RUNS[("look", 0)]["hit"], "hit", "missed"))
save_table(tab, "03_per_transition").round(3)
'''),
md('''
- **Missed by every primary detector:** the openings at 94.34 s and 111.63 s.
- **Removing M1's look-ahead** costs mainly openings and short blink closures, consistent with notebook 01: for
  openings, part of the evidence (the negative shift) comes after the annotation.
- **No category is systematically lost.** With 4–7 events per category these are descriptions, not estimates.

## 7. From transitions back to states

The paper's goal was eye-state prediction, and notebook 02 gives the benchmark: BA 0.476 for its model on the
episode-pair folds. A transition detector yields states through a **latch**: start in the initial state (eyes
open, known here and assumed known in use), accept a detected closure only while the state is open and a detected
opening only while it is closed, and hold the state in between. The latch has no parameters. It is applied to the
pooled out-of-fold detections under both validation schemes and compared each time with the paper's model on the
same folds. An error is not local: a missed closure leaves a whole closed episode wrong until the next accepted
transition. BA intervals use the episode bootstrap; paired differences apply the same resamples to both decoders.
'''),
code('''
KSTAR40 = predict_folds(lambda: KStar(40), X, y, LOPO)
EV, EP = "leave-one-transition-out", "episode pairs (notebook 02 folds)"
PAPER = "KStar per sample (paper's model)"
b0_ba_best = max(SMOOTH_S, key=lambda s: balanced_accuracy_score(y, B0[s]["pred"]))
STATE = {(EV, PAPER): KSTAR_OOF,
         (EV, f"KStar + median filter {b0_ba_best} s (best of {len(SMOOTH_S)}, post hoc)"): B0[b0_ba_best]["pred"]}
LATCHED = {}
for scheme, runs in ((EV, {"B1": RES["B1"], "M1": RES["M1"]}),
                     (EP, {"B1": RUNS[("pairs", "B1")], "M1": RUNS[("pairs", "M1")]})):
    if scheme == EP:
        STATE[(EP, PAPER)] = KSTAR40
    for k, r in runs.items():
        acc, seq = latch(r["t"], r["c"], N)
        LATCHED[(scheme, f"{k} + latch")] = (r, acc)
        STATE[(scheme, f"{k} + latch")] = seq

BOOT_STATE = {k: boot.ba(v) for k, v in STATE.items()}
drows = []
for scheme in (EV, EP):
    for a_, b_ in (("M1 + latch", PAPER), ("B1 + latch", PAPER), ("M1 + latch", "B1 + latch")):
        d = BOOT_STATE[(scheme, a_)] - BOOT_STATE[(scheme, b_)]
        lo, hi = ci(d)
        diff = balanced_accuracy_score(y, STATE[(scheme, a_)]) - balanced_accuracy_score(y, STATE[(scheme, b_)])
        drows.append({"validation": scheme, "comparison": f"({a_}) - ({b_})", "delta BA": diff,
                      "95% CI low": lo, "95% CI high": hi})
display(save_table(pd.DataFrame(drows).set_index(["validation", "comparison"]), "03_state_paired_ba").round(3))
for (scheme, name), (r, acc) in LATCHED.items():
    hit, st, _ = match(TT, TC, SCORED, r["t"][acc], r["c"][acc])
    m = metrics(hit, st, n_ev, MINUTES)
    print(f"{scheme}, {name}: keeps {len(acc)} of {len(r['t'])} detections; event F1 {m['F1']:.3f} "
          f"(TP {m['TP']}, FP {m['FP']}, FN {m['FN']})")

rows = []
for (scheme, name), v in STATE.items():
    lo, hi = ci(BOOT_STATE[(scheme, name)])
    rows.append({"validation": scheme, "state decoder": name, "accuracy": accuracy_score(y, v),
                 "balanced accuracy": balanced_accuracy_score(y, v), "BA 95% CI low": lo, "BA 95% CI high": hi})
state_tab = save_table(pd.DataFrame(rows).set_index(["validation", "state decoder"]), "03_state_decoding")
save_array(np.column_stack([y] + [STATE[k] for k in STATE]), "03_state_predictions",
           ["y"] + [f"{a} | {b}" for a, b in STATE])
state_tab.round(3)
'''),
code('''
fig, ax = plt.subplots(figsize=(9, 4.6))
labels, vals, los, his, cols = [], [], [], [], []
for (scheme, name), row in state_tab.iterrows():
    labels.append(f"{name}\\n[{scheme}]")
    vals.append(row["balanced accuracy"]); los.append(row["BA 95% CI low"]); his.append(row["BA 95% CI high"])
    cols.append(BLUE if name.startswith("M1") else ORANGE if name.startswith("B1") else NEUTRAL)
yy = np.arange(len(labels))[::-1]
bars = ax.barh(yy, vals, color=cols, height=0.6)
ax.errorbar(vals, yy, xerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="none",
            ecolor=INK, elinewidth=1, capsize=3)
for v, h, yv in zip(vals, his, yy):
    ax.annotate(f"{v:.3f}", (h, yv), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
ax.axvline(0.5, color=INK, ls=":", lw=1)
ax.set_yticks(yy, labels, fontsize=7)
ax.set_xlim(0, 1.1)
ax.set_xlabel("balanced accuracy of the decoded eye state (95% episode-bootstrap CI)")
ax.set_title("Transitions + latch recover part of the eye state", loc="left")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "03_state_decoding_ba")
plt.show()

fig, axes = plt.subplots(7, 1, figsize=(11, 5.2), sharex=True)
strips = [("annotation", y),
          ("KStar, LOTO", STATE[(EV, PAPER)]), ("B1 + latch, LOTO", STATE[(EV, "B1 + latch")]),
          ("M1 + latch, LOTO", STATE[(EV, "M1 + latch")]),
          ("KStar, pairs", STATE[(EP, PAPER)]), ("B1 + latch, pairs", STATE[(EP, "B1 + latch")]),
          ("M1 + latch, pairs", STATE[(EP, "M1 + latch")])]
for ax, (name, seq) in zip(axes, strips):
    ax.imshow(seq[None, :], aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["white", BLUE]),
              extent=(0, N / FS, 0, 1), interpolation="nearest")
    err = seq != y
    if name != "annotation":
        ax.imshow(np.where(err, 1.0, np.nan)[None, :], aspect="auto", cmap=plt.matplotlib.colors.ListedColormap([ORANGE]),
                  extent=(0, N / FS, 0, 0.25), interpolation="nearest")
        name = f"{name}\\nBA {balanced_accuracy_score(y, seq):.3f}"
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
axes[-1].set_xlabel("time (s)")
axes[0].set_title("Eye state (blue: closed). Orange bar: samples each decoder gets wrong. "
                  "LOTO: leave-one-transition-out; pairs: episode-pair folds", loc="left")
fig.tight_layout()
save_fig(fig, "03_state_strips")
plt.show()
'''),
md('''
**Leave-one-transition-out.**
- **M1 + latch: BA 0.865** (0.71–0.96), against 0.514 for the paper's model on the same folds: ΔBA +0.35 (95% CI
  +0.17 to +0.47). The latch rejects two of M1's three false alarms because they have the wrong type for the current
  state.
- **B1 + latch: 0.638** (0.49–0.87). Its false alarms are exactly the kind a latch accepts: an "opening" 0.36–0.73 s
  after four of the closures flips the state back to open for the rest of those closed episodes. Its gain over the
  paper's model has an interval that includes 0, and so does the M1 − B1 difference.

**Episode pairs (the folds on which the paper's model scores 0.476).**
- **M1 + latch: BA 0.748** (0.55–0.93). The gain over the paper's model is +0.27, but its interval just includes 0
  (−0.01 to +0.46): on these folds M1 finds fewer transitions, and every miss costs a whole episode.
- **B1 + latch: 0.526**, at chance.

**What this means.** The evidence is strong for *event* detection and weaker for *state* recovery. A latch turns
each missed or wrongly typed event into a whole episode of errors, so state-level BA is fragile and its intervals
are wide.

## 8. Discussion

### 8.1 What is established, and what is not

**Established, for this recording.**
- The paper's 2.7% error is reproducible, and it is an artifact of shuffled cross-validation on one continuous
  recording: the sample index alone does better (notebook 02).
- Table I and the Fig. 2 sensor grouping come from a single transmission error left in the corpus.
- With the corrected methodology, the paper's model and every reproduced member of its classifier panel are at
  chance (KStar b = 40: BA 0.48 on episode pairs; BA 0.51 on the event folds).
- Eye-state transitions can be detected from frontal ocular potentials, far above a time-preserving null (F1
  0.81–0.84; AP 0.80–0.83 against a null 95th percentile of about 0.13).

**Supported, but not established.**
- A causal two-channel rule detects transitions about as well as a learned 14-channel template; neither is shown to
  be better.
- Transitions plus a latch recover part of the eye state (M1 + latch BA 0.865 vs 0.514 under leave-one-transition-
  out), but on the episode-pair folds the gain (0.748 vs 0.476) has an interval that just includes 0. It needs the
  initial state, and its errors come in whole episodes.
- Inside the episodes no signal separates the states; with 7 closed and 10 open episodes a small alpha effect
  cannot be excluded.

**Not shown.** That transition detection beats per-sample models designed for this signal (only the paper's model
and panel were compared); anything beyond one subject, one session and one headset.

### 8.2 Relation to prior work
- **Leakage on this corpus has been raised before.** Hwang & Bae (2026) compared random and time-aware splits and
  found time-aware accuracy below the majority baseline; inflation from k-fold CV under temporal correlation is
  documented in general EEG work (White & Power, 2023).
- **Saghafi et al. (2017)** detect eye-state *changes* on this corpus with a cross-channel trigger and MEMD
  features (88.2% within 2 s in the abstract). Their full protocol could not be verified, so the numbers are not
  comparable with event-level F1 under leave-one-transition-out.
- **Lee et al. (2018)** include this corpus in an untyped time-series segmentation study; **Coşkun et al. (2024)**
  track modes without supervision with transitions that largely align with eye-state changes.
- **Context.** Detecting eyelid events from frontal EEG is well established (e.g. BLINKER, Kleifges et al., 2017),
  and shrinkage LDA is a standard ERP decoder (Blankertz et al., 2011). Neither detector is methodologically new.

**What this project adds** (within a web and arXiv search, December 2026; not exhaustive): an exact replication of
the paper's KStar numbers and the Table I artifact; a typed transition detector evaluated with nested
leave-one-transition-out, event-level metrics, intervals, a time-preserving null, alternative validation schemes
and a negative control; the observation that a causal two-channel step rule does as well as a learned 14-channel
template; and a comparison of transition-based state decoding with the paper's model on the folds of its honest
result.

### 8.3 Limitations
- *Sample size.* One subject, one 117-s session, 23 transitions (22 scored); F1 intervals span about ±0.13 and BA
  intervals are wider.
- *Design.* The transition analysis was developed on this recording, so there is no untouched test set. Nested
  validation protects the tuning inside the declared grids, not the earlier choices (window lengths, frontal
  channels, the reformulation itself).
- *Annotation.* Video-based, with unknown timing precision.
- *Conditions.* Only five blinks and few eye movements while the eyes stay open, so everyday false-alarm rates are
  unknown.
- *Signal source.* The detectable signal is ocular (EOG picked up by frontal electrodes), not cortical; no EOG channel
  was recorded, so this rests on location, timing and waveform.
- *Statistics.* The circular-shift null assumes rough stationarity; the bootstraps treat segments or episodes as
  exchangeable and ignore training variability.

### 8.4 What would make it conclusive
- New recordings: several subjects and sessions with synchronised EOG and high-frame-rate video, and open-eye periods
  with blinks, saccades and head movements.
- A detector, threshold and latch fixed in advance (pre-registered) and evaluated leave-one-session-out.
- The same reporting: event-level metrics and BA with intervals, a time-preserving null, and paired comparisons with
  per-sample baselines designed for this signal.

## 9. Verdict on the transition analysis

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

**Bottom line.** The paper's 97% does not survive honest validation: per-sample eye-state prediction on this
recording is at chance. The reason for the failure points to what works: the eye state shows up as frontal ocular
potentials when it changes, not as a steady signal while it lasts. Detecting those changes finds about four of five
transitions with one to three false alarms per minute, far above a time-preserving null, and a simple causal
two-channel rule does as well as a learned template. Turning detections back into states is the weak link. None of
this has been tested beyond one subject and one session.
'''),
code('''
print(f"notebook runtime: {time.time() - T0:.0f} s")
'''),
md('''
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
'''),
]
