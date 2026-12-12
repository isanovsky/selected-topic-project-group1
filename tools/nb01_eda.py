"""Specification of notebooks/01_EDA.ipynb."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 01 · Exploratory data analysis of the EEG Eye State recording

This notebook describes the data and finds where the eye-state information sits in the signal. It is the
first of four notebooks:

| Notebook | Question |
|---|---|
| **01_EDA** (this one) | What is in the recording, and where does the eye state show up in the signal? |
| 02_Replication_Leakage_Audit | Does the published 97% accuracy reproduce, and does it survive time-respecting validation? |
| 03_Transition_Detection | If the information sits at the moments the eyes close or open, can those moments be detected? |
| 04_Model_Diagnostics | Learning curves, overfitting, calibration, ROC/PR, confusion matrices and permutation nulls |

**Data.** One subject, one continuous 117-s recording with a 14-channel Emotiv EPOC headset at 128 Hz,
labelled open/closed from video (Roesler, 2013; UCI *EEG Eye State*, DOI 10.24432/C57G7J; Kaggle mirror
`ppb00x/eeg-neuroheadset`). Every figure is saved to `figures/` and every table to `results/`.
'''),
md('''
## 1. Setup

The setup cell finds the project root, imports the shared code in `src/`, and loads and cleans the recording
(`src/data.py`). Cleaning replaces transmission errors (rows whose largest robust z-score exceeds 50) by linear
interpolation; the rule does not look at the labels.
'''),
code(SETUP),
md('''
## 2. Data card

A one-table description of the file. The Kaggle copy names the P7 column `P` and codes the labels 1/2; the
loader renames the column and maps the majority code to *open*, which reproduces the 55.12% open share
reported by the original paper.
'''),
code('''
ep = rec.episodes_table()
card = pd.DataFrame({"value": {
    "file": "dataset/eeg-headset.csv",
    "rows (samples)": N,
    "columns": f"{len(SENSORS)} EEG channels + eye_state",
    "sampling rate (Hz)": FS,
    "duration (s)": round(N / FS, 2),
    "channels": ", ".join(SENSORS),
    "label codes in file (count)": str(rec.label_codes),
    "open samples": int((y == 0).sum()),
    "closed samples": int((y == 1).sum()),
    "closed share": f"{y.mean():.2%}",
    "eye-state episodes": len(ep),
    "transitions": len(rec.TT),
    "missing values": int(rec.raw.isna().sum().sum()),
    "transmission-error rows": str(rec.bad_rows.tolist()),
}})
save_table(card, "01_data_card")
'''),
md('''
## 3. Data quality: transmission errors

Four rows lie far outside the rest of the signal. The robust z-score of a sample uses the channel median and
the median absolute deviation (MAD), so that the outliers themselves do not inflate the scale. The figure shows,
for every row, its largest robust z over the 14 channels (log scale).
'''),
code('''
bad = pd.DataFrame(rec.X_raw[rec.bad_rows], columns=SENSORS, index=rec.bad_rows).round(1)
bad.insert(0, "max robust |z|", rec.max_z[rec.bad_rows].round(0))
bad.insert(1, "time (s)", (rec.bad_rows / FS).round(2))
bad.index.name = "row"
display(save_table(bad, "01_transmission_errors"))
print("largest robust |z| among the remaining rows:", round(float(np.sort(rec.max_z)[-len(rec.bad_rows) - 1]), 1))

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(np.arange(N) / FS, rec.max_z, color=INK2, lw=0.5)
ax.axhline(BAD_ROW_Z, color=ORANGE, ls="--", lw=1.2, label=f"threshold (robust |z| = {BAD_ROW_Z})")
ax.scatter(rec.bad_rows / FS, rec.max_z[rec.bad_rows], color=ORANGE, zorder=3, s=25)
for r in rec.bad_rows:
    ax.annotate(f"row {r}: {rec.max_z[r]:.0f}", (r / FS, rec.max_z[r]), xytext=(4, 4), textcoords="offset points", fontsize=7)
ax.set_yscale("log")
ax.set_xlabel("time (s)")
ax.set_ylabel("largest robust |z| over 14 channels")
ax.set_title("Four transmission errors stand out by orders of magnitude", loc="left")
ax.legend(loc="upper left")
fig.tight_layout()
save_fig(fig, "01_transmission_errors")
plt.show()
'''),
md('''
**Finding.** Rows 898, 10386, 11509 and 13179 have robust z-scores in the hundreds or thousands; the next
largest row is at about 12. They are recording glitches, not physiology, and every analysis uses the
interpolated signal. Notebook 02 shows that the original paper removed only three of them, and that the one
it kept (row 13179) produced its whole Table I.
'''),
md('''
## 4. Per-channel statistics by eye state

Descriptive statistics of the cleaned signal. Amplitudes are in the recording's units (the corpus does not
state them); every channel has a large DC offset of about 4,000–4,600.
'''),
code('''
rows = []
for j, c in enumerate(SENSORS):
    for s, name in CLASS_NAMES.items():
        v = X[y == s, j]
        rows.append({"channel": c, "state": name, "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(),
                     "median": np.median(v), "max": v.max()})
stats = pd.DataFrame(rows).pivot(index="channel", columns="state").reindex(SENSORS)
stats.columns = [f"{a} ({b})" for a, b in stats.columns]
save_table(stats.round(1), "01_channel_stats_by_state")
stats.round(1)
'''),
md('''
To compare channels on one axis, each channel's overall median is subtracted. The figure shows the median
(dot) and the 5th–95th percentile range (bar) of each channel in each state, with the medians written out.
'''),
code('''
fig, ax = plt.subplots(figsize=(8, 7))
ypos = np.arange(len(SENSORS))[::-1]
for j, c in enumerate(SENSORS):
    v = X[:, j] - np.median(X[:, j])
    for s, col, dy in ((0, ORANGE, 0.18), (1, BLUE, -0.18)):
        q5, q50, q95 = np.percentile(v[y == s], [5, 50, 95])
        ax.plot([q5, q95], [ypos[j] + dy] * 2, color=col, lw=2, alpha=0.6)
        ax.plot(q50, ypos[j] + dy, "o", color=col, ms=5)
        ax.annotate(f"{q50:+.1f}", (q95, ypos[j] + dy), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=col)
ax.set_yticks(ypos, SENSORS)
ax.axvline(0, color=INK2, lw=0.8, ls=":")
ax.plot([], [], "o-", color=ORANGE, label="open: median and 5th-95th percentile")
ax.plot([], [], "o-", color=BLUE, label="closed: median and 5th-95th percentile")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
ax.set_xlabel("amplitude minus channel median (recording units); label = median")
ax.set_title("The two states overlap almost completely in every channel", loc="left")
fig.tight_layout()
save_fig(fig, "01_channel_distributions_by_state")
plt.show()
'''),
md('''
**Finding.** In every channel the open and closed distributions overlap almost entirely; the medians differ by a
few units against ranges of tens of units. No single channel value separates the states, which is the first hint
that a classifier of single samples has little to work with.
'''),
md('''
## 5. Class balance and episode structure

The labels form 24 *episodes* (runs of constant state). Episodes, not samples, are the units of replication:
consecutive samples 7.8 ms apart are nearly identical.
'''),
code('''
display(save_table(ep.round(3), "01_episodes"))
print(ep.groupby("state")["duration_s"].describe().round(2).to_string())

fig, axes = plt.subplots(2, 1, figsize=(9, 6.6), gridspec_kw={"height_ratios": [1, 2.2]})
ax = axes[0]
counts = [(y == 0).sum(), (y == 1).sum()]
bars = ax.barh(["open", "closed"], counts, color=[ORANGE, BLUE])
ax.bar_label(bars, labels=[f"{c:,} samples ({c / N:.1%})" for c in counts], padding=3, fontsize=8)
ax.set_xlim(0, max(counts) * 1.35)
ax.set_title("Class balance (samples)", loc="left")
ax.grid(axis="y", visible=False)
ax = axes[1]
cols = [BLUE if s == "closed" else ORANGE for s in ep["state"]]
bars = ax.bar(ep.index, ep["duration_s"], color=cols)
label_bars(ax, bars, fmt="{:.2f}")
ax.axhline(BLINK_MAX_S, color=INK2, ls=":", lw=1, label=f"blink threshold ({BLINK_MAX_S} s)")
ax.set_xticks(ep.index)
ax.set_xlabel("episode (in time order)")
ax.set_ylabel("duration (s)")
ax.bar(0, 0, color=ORANGE, label="open episode")
ax.bar(0, 0, color=BLUE, label="closed episode")
ax.legend(loc="upper left")
ax.set_title("24 episodes from 0.16 s to 18.8 s long", loc="left")
fig.tight_layout()
save_fig(fig, "01_class_balance_and_episodes")
plt.show()
'''),
md('''
**Finding.** The classes are mildly unbalanced (55% open, 45% closed), so balanced accuracy (BA, chance = 0.5)
is reported alongside accuracy everywhere. The 24 episodes range from a 0.16-s blink to 18.8 s; five closures
are shorter than 0.6 s (blinks). A handful of long episodes hold most samples, so a model that is right on a
few long episodes can look good sample by sample.
'''),
md('''
## 6. The transitions

A *transition* is the first sample of a new eye state. A *closure* goes from open to closed, an *opening* from
closed to open. Transitions within 1 s of the start or 0.5 s of the end cannot be scored by the detectors of
notebook 03 and are marked `scored = False`.
'''),
code('''
events = rec.events_table()
display(save_table(events.round(3), "01_transitions"))
print(events.groupby(["category", "scored"]).size().rename("n").to_string())
'''),
md('''
## 7. Temporal dependence: why random splits leak

Two numbers decide whether shuffling samples into folds is safe: how similar a sample is to its neighbours,
and how likely its neighbours are to carry the same label. The first panel shows the autocorrelation of each
channel; the second the probability that the label `lag` seconds later is the same.
'''),
code('''
lags_s = np.array([1 / FS, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10])
lags = np.round(lags_s * FS).astype(int)
Xc = X - X.mean(0)
acf = np.array([[np.corrcoef(Xc[:-l, j], Xc[l:, j])[0, 1] for l in lags] for j in range(len(SENSORS))])
same = np.array([np.mean(y[:-l] == y[l:]) for l in lags])
acf_tab = pd.DataFrame(acf, index=SENSORS, columns=[f"{s:g} s" for s in lags_s])
acf_tab.loc["label: P(same state)"] = same
save_table(acf_tab.round(3), "01_temporal_dependence")

fig, axes = plt.subplots(2, 1, figsize=(9, 7))
ax = axes[0]
xx = np.arange(len(lags))
med = np.median(acf, 0)
ax.fill_between(xx, acf.min(0), acf.max(0), color=BLUE, alpha=0.15, label="range over 14 channels")
ax.plot(xx, med, "o-", color=BLUE, ms=4, label="median over channels")
label_points(ax, xx, med, fmt="{:.2f}")
ax.set_xticks(xx, [f"{s * 1000:.0f} ms" if s < 1 else f"{s:g} s" for s in lags_s])
ax.set_ylabel("autocorrelation")
ax.set_title("Signal: a sample is almost a copy of its neighbours", loc="left")
ax.legend(loc="lower left")
ax = axes[1]
ax.plot(xx, same, "o-", color=ORANGE, ms=4)
label_points(ax, xx, same, fmt="{:.3f}")
ax.axhline(0.5, color=NEUTRAL, ls=":", lw=1)
ax.set_xticks(xx, [f"{s * 1000:.0f} ms" if s < 1 else f"{s:g} s" for s in lags_s])
ax.set_ylim(0.4, 1.05)
ax.set_xlabel("lag")
ax.set_ylabel("P(label at t + lag = label at t)")
ax.set_title("Labels: neighbours share the state 99.8% of the time", loc="left")
fig.tight_layout()
save_fig(fig, "01_temporal_dependence")
plt.show()
'''),
md('''
**Finding.** At one sample (7.8 ms) apart the channels are almost perfectly correlated, and the label is the same in
99.8% of cases (23 changes in 14,979 steps). If samples are shuffled into folds, nearly every test sample has a
training sample 7.8 ms away with the same label, so a nearest-neighbour rule can "predict" the state without
learning anything about eyes. This is the mechanism notebook 02 tests.
'''),
md('''
## 8. Channel correlation

Correlation of the 14 cleaned channels after removing each channel's slow drift (4-s moving mean), so that the
matrix reflects shared fast activity rather than shared drift.
'''),
code('''
k4 = 4 * FS
kern = np.ones(k4) / k4
Xd = np.column_stack([X[:, j] - np.convolve(np.pad(X[:, j], (k4 // 2, k4 // 2 - 1), mode="edge"), kern, mode="valid")
                      for j in range(len(SENSORS))])
C = np.corrcoef(Xd.T)
save_table(pd.DataFrame(C, index=SENSORS, columns=SENSORS).round(3), "01_channel_correlation")
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
annotate_matrix(ax, C, fmt="{:.2f}", threshold=0.6, fontsize=6.5)
ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=90)
ax.set_yticks(range(len(SENSORS)), SENSORS)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r (drift removed)")
ax.set_title("Channel correlation of fast activity", loc="left")
fig.tight_layout()
save_fig(fig, "01_channel_correlation")
plt.show()
'''),
md('''
**Finding.** Neighbouring electrodes are strongly correlated, and the frontal sites nearest the eyes (AF3, AF4,
F7, F8) share a common component. A common frontal component is what ocular potentials (eye and eyelid
movements) produce; section 10 looks at it directly.
'''),
md('''
## 9. The frontal signal over the whole recording

The AF3+AF4 average (the pair directly above the eyes) with its 4-s moving mean removed. Grey bands are closed
episodes; solid blue lines mark closures and dashed orange lines openings. The second panel zooms into 92–104 s.
'''),
code('''
iF, iP = rec.channels(FRONTAL_PAIR), rec.channels(POSTERIOR)
frontal = X[:, iF].mean(1)
frontal_disp = frontal - np.convolve(np.pad(frontal, (k4 // 2, k4 // 2 - 1), mode="edge"), kern, mode="valid")
fig, axes = plt.subplots(2, 1, figsize=(11, 5.4))
tsec = np.arange(N) / FS
for ax, (lo, hi) in zip(axes, [(0, N / FS), (92, 104)]):
    m = (tsec >= lo) & (tsec < hi)
    for a, b in zip(rec.ep_s[rec.ep_lab == 1], rec.ep_e[rec.ep_lab == 1]):
        ax.axvspan(a / FS, b / FS, color=GRID, lw=0)
    ax.plot(tsec[m], frontal_disp[m], color=INK2, lw=0.6)
    for t, c in zip(rec.TT, rec.TC):
        if lo <= t / FS < hi:
            ax.axvline(t / FS, color=BLUE if c == 1 else ORANGE, lw=1.0, ls="-" if c == 1 else "--")
            if hi - lo < 20:
                ax.annotate(f"{t / FS:.2f} s", (t / FS, frontal_disp[m].max()),
                            xytext=(2, 0), textcoords="offset points", fontsize=7, rotation=90, va="top")
    ax.set_xlim(lo, hi)
    ax.set_ylabel("AF3+AF4 (units,\\n4-s mean removed)")
axes[0].set_title("Frontal signal with annotated transitions (grey bands: eyes closed)", loc="left")
axes[1].set_title("Zoom, 92-104 s: one sustained opening and two blinks (transition times labelled)", loc="left")
axes[1].set_xlabel("time (s)")
axes[0].plot([], [], color=BLUE, lw=1, label="closure (open to closed)")
axes[0].plot([], [], color=ORANGE, lw=1, ls="--", label="opening (closed to open)")
axes[0].legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.3))
fig.tight_layout()
save_fig(fig, "01_frontal_signal_timeline")
plt.show()
'''),
md('''
**Finding.** Large frontal deflections line up with the annotated transitions, while the signal inside long
episodes looks much the same in both states. The eye state seems to be visible mainly *when it changes*.
'''),
md('''
## 10. Where is the eye-state information? (a) At the transitions

Averages time-locked to the annotated transitions, for the frontal pair (AF3, AF4) and a posterior composite
(O1, O2, P7, P8). Each 3-s window has its own mean removed; shading is the 95% confidence interval of the mean.
Two transitions within 1.5 s of an edge of the recording are left out. Closures (top) and openings (bottom) are
stacked vertically; the peak of each curve is labelled.
'''),
code('''
lags_t = np.arange(-int(1.5 * FS), int(1.5 * FS))
full = (rec.TT + lags_t[0] >= 0) & (rec.TT + lags_t[-1] < N)
print(f"{len(rec.TT)} transitions; left out:",
      [f"{'closure' if rec.TC[i] else 'opening'} at {rec.TT[i] / FS:.2f} s" for i in np.flatnonzero(~full)])
rows = []
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, sharey=True)
for ax, c, name in zip(axes, (1, 0), ("closures", "openings")):
    ts = rec.TT[full & (rec.TC == c)]
    for idx, col, lab in ((iF, BLUE, "frontal: AF3, AF4"), (iP, ORANGE, "posterior: O1, O2, P7, P8")):
        sig = X[:, idx].mean(1)
        seg = np.array([sig[t + lags_t] for t in ts])
        seg -= seg.mean(1, keepdims=True)
        mu, se = seg.mean(0), seg.std(0, ddof=1) / np.sqrt(len(ts))
        ax.fill_between(lags_t / FS, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.18, lw=0)
        ax.plot(lags_t / FS, mu, color=col, lw=1.6, label=lab)
        i_max, i_min = np.argmax(mu), np.argmin(mu)
        for i_ in (i_max, i_min):
            ax.plot(lags_t[i_] / FS, mu[i_], "o", color=col, ms=4)
            ax.annotate(f"{mu[i_]:.1f} at {lags_t[i_] / FS:+.2f} s", (lags_t[i_] / FS, mu[i_]),
                        xytext=(5, 4 if i_ == i_max else -10), textcoords="offset points", fontsize=7, color=col)
        rows.append({"transition": name, "composite": lab, "n": len(ts), "peak": mu[i_max],
                     "peak time (s)": lags_t[i_max] / FS, "minimum": mu[i_min], "minimum time (s)": lags_t[i_min] / FS})
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{len(ts)} {name} (mean, 95% CI)", loc="left")
    ax.set_ylabel("recording units (window mean removed)")
    ax.legend(loc="upper left")
axes[1].set_xlabel("time from annotated transition (s)")
fig.tight_layout()
save_fig(fig, "01_transition_locked_averages")
plt.show()
save_table(pd.DataFrame(rows).round(3), "01_transition_locked_peaks")
'''),
md('''
**Finding.**
- **Closures:** a frontal positive transient of about +97 units that begins 0.3–0.4 s before the annotation and
  peaks 0.13 s before it.
- **Openings:** a smaller frontal bump (about +68, 0.44 s before the annotation), followed by a negative shift
  that bottoms out about 0.4 s after it.
- **Posterior channels** stay within about ±10 units for both types.

This is the classic ocular artifact in frontal EEG: potentials from the corneo-retinal dipole and eyelid
movement, largest at sites near the eyes (Gratton, 1998). It reflects eye movement, not cortical activity. The
transient peaks just before the annotated change, consistent with an annotation rule that counts partly open
eyes as open.
'''),
md('''
## 11. Where is the eye-state information? (b) Inside the episodes

Resting alpha power (8–13 Hz) is normally higher with the eyes closed (Barry et al., 2007). A single sample cannot
express power in a frequency band, so this is information that per-sample classifiers cannot use. Log alpha
power (Welch, 2-s segments) is compared between open and closed episodes of at least 2 s.
'''),
code('''
from scipy.signal import welch

alpha, psd_rows = [], []
for a, b, lab in zip(rec.ep_s, rec.ep_e, rec.ep_lab):
    if b - a >= 2 * FS:
        f, Pw = welch(X[a:b] - X[a:b].mean(0), fs=FS, nperseg=2 * FS, axis=0)
        alpha.append((lab, np.log10(Pw[(f >= 8) & (f <= 13)].mean(0))))
        psd_rows.append((lab, np.log10(Pw[:, iP].mean(1))))
al = np.array([r[1] for r in alpha])
alab = np.array([r[0] for r in alpha])
print(f"episodes of at least 2 s: {int((alab == 1).sum())} closed, {int((alab == 0).sum())} open")
diff = al[alab == 1].mean(0) - al[alab == 0].mean(0)
alpha_tab = pd.DataFrame({"closed mean log10 alpha": al[alab == 1].mean(0), "open mean log10 alpha": al[alab == 0].mean(0),
                          "closed - open": diff}, index=SENSORS)
display(save_table(alpha_tab.round(3), "01_alpha_power_by_state"))

fig, axes = plt.subplots(2, 1, figsize=(9, 7.5))
ax = axes[0]
bars = ax.bar(SENSORS, diff, color=[BLUE if d > 0 else ORANGE for d in diff])
label_bars(ax, bars, fmt="{:+.2f}")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_ylim(-0.12, 0.12)
ax.set_ylabel("closed - open, mean log10 alpha power")
ax.set_title("No consistent alpha increase with the eyes closed", loc="left")
ax = axes[1]
Pp = np.array([r[1] for r in psd_rows])
for lab, col, name in ((1, BLUE, "closed episodes"), (0, ORANGE, "open episodes")):
    m = Pp[alab == lab].mean(0)
    ax.plot(f, m, color=col, label=f"{name} (n = {(alab == lab).sum()})")
    for fq in (2, 10, 20, 40):
        k = np.argmin(np.abs(f - fq))
        ax.annotate(f"{m[k]:.2f}", (f[k], m[k]), xytext=(0, 6 if lab else -12), textcoords="offset points",
                    fontsize=7, color=col, ha="center")
ax.axvspan(8, 13, color=GRID, lw=0, label="alpha band, 8-13 Hz")
ax.set_xlim(0, 64)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("log10 power, posterior mean")
ax.set_title("Posterior (O1, O2, P7, P8) spectrum by state; labels at 2, 10, 20, 40 Hz", loc="left")
ax.legend(loc="upper right")
fig.tight_layout()
save_fig(fig, "01_alpha_power_by_state")
plt.show()
'''),
md('''
**Finding.** The closed-minus-open difference is within ±0.06 log₁₀ units at every channel, with no consistent
sign at occipital and parietal sites, and the posterior spectra of the two states lie on top of each other. With
7 closed and 10 open episodes this is a weak test: it rules out a large alpha effect, not a small one.
'''),
md('''
## 12. Summary of the exploratory analysis

| # | Finding | Consequence for modelling |
|---|---|---|
| 1 | Four transmission errors (robust z in the hundreds+) | Interpolate them; check whether published results kept any (notebook 02) |
| 2 | Open and closed value distributions overlap in every channel | Single samples carry little state information |
| 3 | Neighbouring samples are near-copies and share the label 99.8% of the time | Shuffled cross-validation leaks; validation must respect time and episodes |
| 4 | 24 episodes, 23 transitions, five blinks | The units of replication are episodes/transitions, not 14,980 samples |
| 5 | Large frontal transients (+97 / +68 units) at closures and openings; posterior channels flat | The usable information is ocular and sits at the transitions |
| 6 | No alpha difference inside the episodes | No evidence of a steady cortical state signal in this recording |

Notebook 02 tests what finding 3 implies for the published 97% accuracy; notebook 03 builds on finding 5.
'''),
code('''
print(f"notebook runtime: {time.time() - T0:.0f} s")
'''),
]
