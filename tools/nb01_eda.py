"""Specification of notebooks/01_EDA.ipynb."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 01 · Exploratory data analysis: where does the eye signal sit?

This project starts from one 117-second EEG recording with camera-labelled eye states and ends with three tested
changes to a published army helmet that reads blinks to detect drowsiness (Kim et al., 2009).

| Notebook | Question |
|---|---|
| **01_EDA** (this one) | What is in the recording, and where and when do the eyes show up in the signal? |
| 02_Helmet_Improvements | How much does each change (electrode site, threshold, timing) improve the helmet's blink detector? |
| 03_Validation | How far can the results be trusted? |

**Scope.** One person, 117 seconds, awake, a 14-channel Emotiv EPOC headset with saline electrodes. The recording
contains no drowsiness, so the project improves how a helmet *detects and times eye events*. Whether that improves
*drowsiness detection* needs a new study.

Every figure is saved to `figures/` and every table to `results/`. Panels are stacked vertically and carry exact values.
'''),
md('''
## 1. Setup

The setup cell finds the project root, imports the shared code in `src/`, and loads the recording. One random
generator (seed 42) feeds every random draw, in a fixed order, so a rerun reproduces every number.
'''),
code(SETUP + '''
rng = np.random.default_rng(SEED)
'''),
md('''
## 2. Data card

The UCI repository describes one continuous 117-second recording from an Emotiv EEG Neuroheadset. Someone watched a
video of the eyes afterwards and typed the eye state into the file (Roesler, 2013). This copy calls the P7 channel `P`
and codes the state 1/2 instead of 0/1. The loader renames the channel and keeps a 0/1 target with 1 = closed.
Section 9 confirms from the signals themselves that code 2 means closed.
'''),
code('''
ep = rec.episodes()
card = pd.DataFrame({"value": {
    "file": "dataset/eeg-headset.csv", "rows (samples)": N, "channels": ", ".join(SENSORS),
    "rows / 117 s (samples per second)": round(N / 117, 2), "duration (s)": round(N / FS, 2),
    "label codes in the file (count)": str(rec.codes), "open samples": int((y == 0).sum()),
    "closed samples": int((y == 1).sum()), "closed share": f"{y.mean():.1%}", "episodes": len(ep),
    "label changes": len(rec.TT), "missing values": int(rec.raw.isna().sum().sum()),
    "duplicated rows": int(rec.raw.duplicated().sum()), "glitch rows": str(rec.glitch.tolist())}})
save_table(card, "01_data_card")
'''),
md('''
The arithmetic matches the headset: 14,980 rows over 117 s gives 128 samples per second. The eyes are closed in 45% of
the samples. No values are missing and no rows repeat.

## 3. Data quality: four glitches

The channel maxima tell a different story from the clean counts above. Seven channels reach values 33 to 164 times
their median.
'''),
code('''
summary = pd.DataFrame({"median": np.median(rec.Xraw, 0), "min": rec.Xraw.min(0), "max": rec.Xraw.max(0)}, index=SENSORS)
summary["max / median"] = summary["max"] / summary["median"]
save_table(summary.round(1), "01_channel_ranges")
'''),
md('''
Every sample is measured against its channel median in units of a robust standard deviation (1.4826 × the median
absolute deviation). The outliers we look for would inflate the ordinary standard deviation.
'''),
code('''
G, zmax = rec.glitch, rec.Z.max(1)
for thr in (10, 20, 50, 100):
    rows = np.flatnonzero(zmax > thr)
    print(f"rows with any |z| > {thr:>3}: {len(rows):3d}  first few: {rows[:8].tolist()}")
others = np.setdiff1d(np.arange(N), G)
print(f"largest |z| outside the four rows: {zmax[others].max():.1f}; smallest inside: {zmax[G].min():.0f}")
save_table(pd.DataFrame({"row": G, "time (s)": G / FS, "channels with |z| > 10": (rec.Z[G] > 10).sum(1),
                         "max |z|": zmax[G].round(0)}), "01_glitches", index=False)
'''),
code('''
t = np.arange(N) / FS
fig, axes = plt.subplots(3, 1, figsize=(10, 9), height_ratios=[1.3, 1, 1])
ax = axes[0]
ax.semilogy(t, np.maximum(zmax, .3), color=NEUTRAL, lw=.7)
ax.plot(t[G], zmax[G], "o", color=CLOSE, ms=7)
for g, (dx, ha) in zip(G, [(8, "left"), (-8, "right"), (8, "left"), (8, "left")]):
    label(ax, t[g], zmax[g], f"row {g}, {t[g]:.2f} s\\n|z| = {zmax[g]:,.0f}", dx=dx, dy=0, ha=ha, va="center")
ax.axhline(GLITCH_Z, color=INK, ls="--", lw=1)
label(ax, 36, GLITCH_Z, f"repair limit {GLITCH_Z}")
m = others[np.argmax(zmax[others])]
ax.plot(t[m], zmax[m], "s", color=INK, ms=5)
label(ax, t[m], zmax[m], f"largest other value {zmax[m]:.1f}", dy=16, arrowprops=dict(arrowstyle="-", lw=.6))
ax.set(ylabel="largest |z| over 14 channels", xlabel="time (s)", xlim=(0, N / FS), ylim=(.5, 5e5))
ax.set_title("Four samples stand apart by orders of magnitude")
seg = slice(G[0] - 3 * FS, G[0] + 3 * FS)
for ax, data, name in [(axes[1], rec.Xraw, "as recorded"), (axes[2], X, "after the repair")]:
    v = data[:, IX["AF4"]]
    ax.plot(t[seg], v[seg], color=INK, lw=1)
    ax.plot(t[G[0]], v[G[0]], "o", color=CLOSE, ms=7)
    label(ax, t[G[0]], v[G[0]], f"{v[G[0]]:,.0f} µV", dx=14, dy=0 if data is rec.Xraw else 42, ha="left", va="center",
          arrowprops=dict(arrowstyle="-", lw=.8))
    ax.set(title=f"AF4 around {t[G[0]]:.2f} s, {name}", ylabel="µV", xlabel="time (s)")
save_fig(fig, "01_glitches")
plt.show()
'''),
md('''
**Finding.** At any cut-off between 20 and 100 the same four rows appear, and each one hits many channels at once. That
points to a transmission or converter fault, not to a brain or an eye. The gap is wide, 12 robust SDs outside these rows
against 228 for the smallest glitch. At a cut-off of 10, real eye events start to appear, so 20 is a safe line.

**Decision.** Each of the four rows becomes the mean of its two neighbours (0.03% of the data). The raw copy is kept,
because notebook 02 uses these glitches to test the published threshold rule.

## 4. Channel values by eye state

Each channel's own median is subtracted so that all 14 share one axis. The dot is the median of a state and the bar is
its 5th to 95th percentile range.
'''),
code('''
rows = [{"channel": c, "state": CLASS_NAMES[s], "mean": X[y == s, j].mean(), "sd": X[y == s, j].std(ddof=1),
         "min": X[y == s, j].min(), "median": np.median(X[y == s, j]), "max": X[y == s, j].max()}
        for j, c in enumerate(SENSORS) for s in (0, 1)]
desc = pd.DataFrame(rows).pivot(index="channel", columns="state").reindex(SENSORS)
desc.columns = [f"{a} ({b})" for a, b in desc.columns]
display(save_table(desc.round(1), "01_channel_stats_by_state"))

fig, ax = plt.subplots(figsize=(9, 8))
for j, c in enumerate(SENSORS):
    v = X[:, j] - np.median(X[:, j])
    for s, col, off in ((0, OPEN, -.19), (1, CLOSE, .19)):
        q5, q50, q95 = np.percentile(v[y == s], [5, 50, 95])
        ax.plot([q5, q95], [j + off] * 2, color=col, lw=2.5, alpha=.55)
        ax.plot(q50, j + off, "o", color=col, ms=6, label=f"{CLASS_NAMES[s]} (dot median, bar 5th to 95th percentile)" if j == 0 else None)
        label(ax, q95, j + off, f"{q50:+.1f}  [{q5:.0f}, {q95:.0f}]", dx=5, dy=0, ha="left", va="center", color=col, fs=8.5)
ax.set_yticks(range(14), SENSORS)
ax.invert_yaxis()
ax.axvline(0, color=INK2, lw=.8, ls=":")
ax.set(xlabel="value minus channel median (µV), labels give median [5th, 95th percentile]", xlim=(-75, 135))
ax.set_title("Open and closed overlap in every channel", pad=26)
ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncols=2)
save_fig(fig, "01_channel_distributions")
plt.show()
'''),
md('''
**Finding.** In every channel the two states overlap almost entirely. No single voltage level separates them.

### Correlation between channels
'''),
code('''
C = np.corrcoef(X.T)
save_table(pd.DataFrame(C, SENSORS, SENSORS).round(3), "01_channel_correlation")
fig, ax = plt.subplots(figsize=(8.6, 7.6))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
matrix_values(ax, C, limit=.65)
ax.set_xticks(range(14), SENSORS)
ax.set_yticks(range(14), SENSORS)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=.8, label="Pearson correlation")
ax.set_title("Correlation between channels, repaired data")
save_fig(fig, "01_channel_correlation")
plt.show()
k = np.argwhere(np.triu(np.ones((14, 14)), 1))
best = k[np.argmax([C[a, b] for a, b in k])]
print(f"most similar pair: {SENSORS[best[0]]} and {SENSORS[best[1]]}, r = {C[tuple(best)]:.2f}; AF3 and AF4: r = {C[IX['AF3'], IX['AF4']]:.2f}")
'''),
md('''
Neighbouring channels carry related signals because all of them are measured against one reference electrode. Later
sections therefore look at pairs, where subtracting two channels cancels the reference.

## 5. The label as a time series

The target is a sequence of episodes, not a set of independent samples.
'''),
code('''
display(save_table(ep.round(3), "01_episodes"))
print(f"{len(rec.TT)} label changes, {len(ep)} episodes ({(ep.state == 'closed').sum()} closed, {(ep.state == 'open').sum()} open)")
fig, axes = plt.subplots(3, 1, figsize=(10, 8.4), height_ratios=[.8, .8, 2])
counts = [int((y == 0).sum()), int((y == 1).sum())]
hbars(axes[0], ["open", "closed"], counts, color=[OPEN, CLOSE], texts=[f"{c:,} samples ({c / N:.1%})" for c in counts])
axes[0].set(xlim=(0, 10500), xlabel="samples", title="Class balance")
shade_closed(axes[1], rec, alpha=.6)
axes[1].set(yticks=[], xlim=(0, N / FS), xlabel="time (s)", title="Eye state over the recording (shaded, closed)")
d = ep["duration (s)"]
axes[2].bar(ep.index, d, color=[CLOSE if s == "closed" else OPEN for s in ep.state])
label_points(axes[2], ep.index, d)
axes[2].set_xticks(ep.index)
axes[2].set(xlabel="episode, in time order (blue open, orange closed)", ylabel="duration (s)", title="Duration of the 24 episodes")
save_fig(fig, "01_episodes")
plt.show()
'''),
md('''
**Finding.** Twenty-three label changes split the recording into 24 episodes. Seven closures last 2.4 to 18.8 s, four last
0.21 to 0.56 s, the length of a blink, and the end of the file cuts one more short.

Two consequences follow. The recording holds about 20 usable eye events, so every statistic below rests on a small
sample. Neighbouring samples share their label and almost the same values, which makes a random train/test split
misleading. The next section measures how misleading.

## 6. A leakage check before any modelling

A k-nearest-neighbour classifier on single samples, scored two ways. First a random 75/25 split, then four contiguous
blocks of time where the model never sees the block it predicts.
'''),
code('''
Xs = StandardScaler().fit_transform(X)
knn = KNeighborsClassifier(n_neighbors=5)
Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.25, random_state=SEED, stratify=y)
acc_random = accuracy_score(yte, knn.fit(Xtr, ytr).predict(Xte))
pred = np.empty(N, int)
for b in np.array_split(np.arange(N), 4):
    train = np.setdiff1d(np.arange(N), b)
    pred[b] = knn.fit(Xs[train], y[train]).predict(Xs[b])
leak = pd.Series({"random 75/25 split, accuracy": acc_random, "4 contiguous blocks, accuracy": accuracy_score(y, pred),
                  "4 contiguous blocks, balanced accuracy": balanced_accuracy_score(y, pred),
                  "always answering open, accuracy": 1 - y.mean()}, name="score")
save_table(leak.to_frame().round(4), "01_leakage_check")
fig, ax = plt.subplots(figsize=(9, 2.9))
hbars(ax, leak.index, leak, fmt="{:.3f}", color=[CLOSE, NEUTRAL, NEUTRAL, NEUTRAL])
ax.axvline(.5, color=INK, ls="--", lw=1)
ax.set(xlim=(0, 1.1), xlabel="score (dashed line, 0.5)", title="5-NN on single samples, the random split only looks good")
save_fig(fig, "01_leakage_check")
plt.show()
'''),
md('''
**Finding.** A random split gives 96% accuracy and contiguous blocks give 53%, about the 55% of always answering *open*.
With a random split each test sample has a training sample one row away, with the same label and almost the same
voltages. The classifier recognises the neighbour and learns nothing about the eyes. This can explain near-perfect
accuracies reported for this dataset.

**Rule for the rest of the project.** Every model trains and tests on separate stretches of time, with a 2-s gap
between them.

## 7. A first look at all channels

Each channel is scaled to robust z units. Shading marks the spans labelled closed.
'''),
code('''
rob = (X - np.median(X, 0)) / robust_sd(X)
fig, ax = plt.subplots(figsize=(11, 10))
for k, c in enumerate(SENSORS):
    ax.plot(t, np.clip(rob[:, k], -8, 8) - 18 * k, lw=.5, color=FORE if c in ("AF3", "AF4") else INK)
    ax.text(N / FS + .8, -18 * k, f"{rob[:, k].min():+.1f} to {rob[:, k].max():+.1f}", va="center", fontsize=8.5, color=INK2)
shade_closed(ax, rec)
for s in (83, 91):
    ax.annotate(f"all channels, near {s} s", (s, 13), xytext=(s - 6 if s == 83 else s + 4, 22), ha="right" if s == 83 else "left",
                fontsize=9, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
ax.set_yticks(-18 * np.arange(14), SENSORS)
ax.set(xlim=(0, N / FS), ylim=(-18 * 13 - 12, 28), xlabel="time (s), range of robust z at the right")
ax.grid(False)
ax.set_title("All 14 channels, drawn clipped at ±8, closed periods shaded")
save_fig(fig, "01_all_channels")
plt.show()
'''),
md('''
Two features stand out. Sharp deflections appear at the edges of the shaded spans on AF3, AF4 and a few lateral frontal
channels, while the back-of-head channels drift over seconds without an obvious step. Near 83 s and 91 s all 14 channels
jump together. A deflection that size on every channel points to head movement or the shared reference, not to the eyes.
We leave it in and watch for it later.

## 8. Does the steady signal tell open from closed?

The classic expectation is that alpha power (8 to 13 Hz) at the back of the head rises when the eyes close (Barry et al.,
2007). We compare open and closed episodes of at least 2 s and skip the first half second after each change, so the eye
movement itself does not count.
'''),
code('''
def segments(state, min_s=2.0, skip_s=0.5):
    return [(s + int(skip_s * FS), e) for s, e in zip(rec.ep_start, rec.ep_end) if y[s] == state and (e - s) / FS >= min_s]

def bandpower(sig, segs, band):
    out = []
    for s, e in segs:
        f, P = welch(sig[s:e] - sig[s:e].mean(), fs=FS, nperseg=min(256, e - s))
        out.append(np.log10(P[(f >= band[0]) & (f <= band[1])].mean()))
    return np.array(out)

S_open, S_closed = segments(0), segments(1)
print(f"episodes used: {len(S_open)} open, {len(S_closed)} closed")
rows = []
for c in SENSORS:
    v = X[:, IX[c]]
    a, b = bandpower(v, S_open, (8, 13)), bandpower(v, S_closed, (8, 13))
    flank = .5 * (bandpower(v, S_open, (5, 7)) + bandpower(v, S_open, (15, 18)))
    diff, pooled = b.mean() - a.mean(), np.r_[a, b]
    perm = np.array([pooled[p[len(a):]].mean() - pooled[p[:len(a)]].mean()
                     for p in (rng.permutation(len(pooled)) for _ in range(5000))])
    rows.append({"channel": c, "alpha, closed minus open (log10)": diff,
                 "permutation p": (1 + np.sum(np.abs(perm) >= abs(diff))) / 5001, "alpha peak index (open)": np.mean(a - flank)})
alpha = save_table(pd.DataFrame(rows).set_index("channel"), "01_alpha_by_state")
fig, ax = plt.subplots(figsize=(9, 5.6))
v, p = alpha.iloc[:, 0], alpha["permutation p"]
hbars(ax, SENSORS, v, color=[FORE if c in ("O1", "O2", "P7", "P8") else NEUTRAL for c in SENSORS],
      texts=[f"{a:+.3f} (p = {b:.3f})" for a, b in zip(v, p)])
ax.axvline(0, color=INK, lw=.8)
ax.set(xlim=(-.075, .16), xlabel="alpha power, closed minus open (log10), green marks the back of the head")
ax.set_title("Alpha does not rise when the eyes close")
save_fig(fig, "01_alpha_by_state")
plt.show()
'''),
code('''
fig, axes = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
F40 = np.arange(1, 41)
for ax, c in zip(axes, ["O1", "O2", "P7", "P8"]):
    PS = [np.mean([np.interp(F40, *welch(X[s:e, IX[c]] - X[s:e, IX[c]].mean(), fs=FS, nperseg=min(256, e - s))) for s, e in segs], 0)
          for segs in (S_open, S_closed)]
    for P, other, name, col in [(PS[0], PS[1], "open", OPEN), (PS[1], PS[0], "closed", CLOSE)]:
        ax.semilogy(F40, P, color=col, label=name)
        for f in (3, 10, 20, 30, 40):
            up = P[f - 1] > other[f - 1]
            ax.plot(f, P[f - 1], "o", color=col, ms=5)
            label(ax, f, P[f - 1], f"{P[f - 1]:.2f}", dx=14 if f == 3 and up else -12 if f == 3 else 0, dy=13 if up else -13,
                  va="bottom" if up else "top", color=col, fontweight="bold")
    ax.axvspan(8, 13, color=INK, alpha=.07)
    ax.set(title=c, ylabel="power (µV²/Hz)")
    ax.margins(y=.22)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("frequency (Hz), grey band 8 to 13 Hz, values at 3, 10, 20, 30 and 40 Hz")
save_fig(fig, "01_alpha_spectra")
plt.show()
'''),
md('''
No channel shows the expected rise. The largest difference sits at T7 (p = 0.07, before any correction for 14 channels),
and O1 and O2 show almost none. The alpha rhythm does exist here, because in open episodes O1, O2 and P8 carry a peak
about 0.2 log units above the neighbouring frequencies, but it does not respond to eye closure in this recording.

A model can still find combinations that one band misses. We test a logistic regression on 1-s windows of all 14
channels (band powers, variability and level change), with contiguous blocks and a null from labels shifted in time.
'''),
code('''
tW = np.arange(3 * FS, N, FS // 4)                       # one 1-s window every 0.25 s
FW = window_features(X, tW)
ba_state = blocked_ba(FW, y[tW - 1], tW, N)
null_state = np.array([blocked_ba(FW, np.roll(y, s)[tW - 1], tW, N) for s in rng.integers(10 * FS, N - 10 * FS, 100)])
p95, p_state = np.percentile(null_state, 95), (1 + np.sum(null_state >= ba_state)) / 101
save_table(pd.DataFrame({"value": {"balanced accuracy": ba_state, "null median": np.median(null_state),
                                   "null 95th percentile": p95, "p": p_state}}).round(4), "01_steady_state_decoding")
fig, ax = plt.subplots(figsize=(9, 3.8))
h, e, _ = ax.hist(null_state, bins=12, color="#C9CDC9", ec="white")
[label(ax, (a + b) / 2, q, f"{int(q)}", dy=2) for q, a, b in zip(h, e[:-1], e[1:]) if q]
ax.set_ylim(0, h.max() * 1.45)
for v, col, name, up, side in [(ba_state, CLOSE, "real labels", 1.36, -1), (p95, INK, "95th percentile", 1.2, 1)]:
    ax.axvline(v, color=col, lw=2, ls="-" if col == CLOSE else "--")
    ax.annotate(f"{name} {v:.3f}", (v, h.max() * up), xytext=(5 * side, 0), textcoords="offset points",
                ha="left" if side > 0 else "right", va="center", color=col, fontweight="bold")
ax.set(xlabel="balanced accuracy with time-shifted labels (100 shifts)", ylabel="shifts", title=f"The steady signal is at chance (p = {p_state:.2f})")
save_fig(fig, "01_steady_state_null")
plt.show()
'''),
md('''
Balanced accuracy is 0.52, inside the range that time-shifted labels produce (p = 0.39).

> **Finding F1.** In this recording the steady EEG carries no usable information about whether the eyes are open. If the
> eye state leaves a trace, it must sit at the moments of change.

## 9. What happens when the eyes close or open?

The signal is aligned on each label change and reduced to one number per event and channel, the mean level around the
label (−0.1 to +0.2 s) minus the mean level about a second earlier (−1.1 to −0.8 s). Dividing by the spread of the same
measure at 3,000 random quiet times puts all channels on one scale, so a value of 4 means *four times larger than a
typical random fluctuation*. Two label changes sit too close to the ends of the file, which leaves 21 events.

The channel score is the median absolute value over the 21 events. Its p-value comes from 5,000 sets of 21 random
times, with a Holm correction for 14 channels.
'''),
code('''
EV_T, EV_C = rec.EV_T, rec.EV_C
print(f"usable events: {len(EV_T)} ({(EV_C == 1).sum()} closures, {(EV_C == 0).sum()} openings)")
pool = np.flatnonzero(rec.far)
pool = pool[(pool >= 2 * FS) & (pool < N - 2 * FS)]
NULL_T = rng.choice(pool, 3000, replace=False)            # random times away from any label change
S_null = steps(X, NULL_T)
NULL_SD = robust_sd(S_null)
Z_ev = steps(X, EV_T) / NULL_SD                           # events x channels, in units of the null spread
chan_score = np.median(np.abs(Z_ev), 0)
null_scores = np.array([np.median(np.abs(S_null[rng.choice(len(NULL_T), len(EV_T), replace=False)] / NULL_SD), 0)
                        for _ in range(5000)])
p_raw = (1 + (null_scores >= chan_score).sum(0)) / 5001
order, p_holm, run = np.argsort(p_raw), np.empty(14), 0
for r, j in enumerate(order):
    run = max(run, min(1, (14 - r) * p_raw[j]))
    p_holm[j] = run
chan = pd.DataFrame({"median |z|": chan_score, "median z (closures)": np.median(Z_ev[EV_C == 1], 0),
                     "median z (openings)": np.median(Z_ev[EV_C == 0], 0), "p (Holm)": p_holm,
                     "degrees from the nearest eye": [eye_distance(c) for c in SENSORS]}, index=SENSORS).sort_values("median |z|", ascending=False)
save_table(chan, "01_channel_event_size").round(3)
'''),
code('''
fig, axes = plt.subplots(2, 1, figsize=(9, 10.5))
no_event = np.median(null_scores)
hbars(axes[0], chan.index, chan["median |z|"], color=[FORE if c in ("AF3", "AF4") else NEUTRAL for c in chan.index],
      texts=[f"{a:.2f} (p = {b:.3f})" for a, b in zip(chan["median |z|"], chan["p (Holm)"])])
axes[0].axvline(no_event, color=INK, ls=":", lw=1.2)
axes[0].set(xlim=(0, 5), xlabel=f"median |z| over 21 events (dotted line, no-event level {no_event:.2f})", title="Size of the eye event by channel")
hbars(axes[1], chan.index, chan["median z (closures)"], color=CLOSE, height=.38, offset=-.2, label="closures")
hbars(axes[1], chan.index, chan["median z (openings)"], color=OPEN, height=.38, offset=.2, label="openings")
axes[1].axvline(0, color=INK, lw=.8)
axes[1].set(xlim=(-5, 6), xlabel="median z", title="Closures push the frontal channels up, openings pull them down")
axes[1].legend(loc="lower right")
save_fig(fig, "01_channel_event_size")
plt.show()
'''),
md('''
AF3 and AF4 lead at about four times the random spread, followed by F8, F4 and the other frontal channels. The back of the
head sits near the no-event level. The heat maps show the average course of every channel, with its strongest value
written at the right.
'''),
code('''
LAG = np.arange(int(-1.5 * FS), int(1.0 * FS))
def locked(sig, times):
    return np.stack([sig[u + LAG] - sig[u + PRE[0]:u + PRE[1]].mean(0) for u in times])
names = chan.index.tolist()
fig, axes = plt.subplots(2, 1, figsize=(10, 10.5), sharex=True)
for ax, cls, name in [(axes[0], 1, "closures"), (axes[1], 0, "openings")]:
    M = (locked(X, EV_T[EV_C == cls]).mean(0) / NULL_SD)[:, [IX[c] for c in names]].T
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-6, vmax=6, extent=[LAG[0] / FS, LAG[-1] / FS, 13.5, -.5])
    for k in range(14):
        j = np.argmax(np.abs(M[k]))
        ax.plot(LAG[j] / FS, k, "o", color=INK, ms=4)
        ax.text(1.02, k, f"{M[k, j]:+.1f} at {LAG[j] / FS:+.2f} s", va="center", fontsize=8.5)
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.set_yticks(range(14), names)
    ax.grid(False)
    ax.set_title(f"Average of {(EV_C == cls).sum()} {name}, dots mark the strongest value")
    fig.colorbar(im, ax=ax, pad=.16, label="change / null spread")
axes[1].set_xlabel("time from the label change (s)")
save_fig(fig, "01_event_heatmaps")
plt.show()
'''),
code('''
af, occ = forehead(X), X[:, [IX["O1"], IX["O2"]]].mean(1)
fig, axes = plt.subplots(2, 1, figsize=(9, 8.4), sharex=True)
for ax, cls, col, name in [(axes[0], 1, CLOSE, "closures"), (axes[1], 0, OPEN, "openings")]:
    W, o = locked(af, EV_T[EV_C == cls]), locked(occ, EV_T[EV_C == cls]).mean(0)
    m = W.mean(0)
    ax.plot(LAG / FS, W.T, color=col, lw=.8, alpha=.35)
    ax.plot(LAG / FS, m, color=col, lw=3, label="AF3/AF4, average")
    ax.plot(LAG / FS, o, color=INK, lw=1.8, ls="--", label="O1/O2, average")
    for k in ([np.argmax(m)] if cls else [np.argmax(m), np.argmin(m)]):
        ax.plot(LAG[k] / FS, m[k], "o", color=INK, ms=7, zorder=5)
        ax.annotate(f"{m[k]:.0f} µV at {LAG[k] / FS:.2f} s", (LAG[k] / FS, m[k]), xytext=(-1.4, 130) if m[k] > 0 else (.3, -140),
                    va="center", fontweight="bold", arrowprops=dict(arrowstyle="-", lw=.8))
    k = np.argmax(np.abs(o))
    ax.annotate(f"back of the head, at most {abs(o[k]):.0f} µV", (LAG[k] / FS, o[k]), xytext=(-1.4, -110), va="center", arrowprops=dict(arrowstyle="-", lw=.8))
    ax.axvline(0, color=INK, lw=1, ls=":")
    ax.set(ylabel="µV, relative to 1 s earlier", ylim=(-180, 250), title=f"Every one of {len(W)} {name} (thin) and the average")
axes[0].legend(loc="upper right")
axes[1].set_xlabel("time from the label change (s)")
save_fig(fig, "01_event_locked")
plt.show()
'''),
md('''
Nine of ten closures produce a rise of about 120 to 200 µV at the forehead a few tenths of a second before the label, while
the back of the head stays flat. The tenth, at 111.07 s, rises after its label (section 11 explains why). Openings show a
fall, often after a brief positive bump.

If these deflections come from the eyes, their size should fall with distance from the eyes. We place the 14 sites on a
spherical head (approximate coordinates) and test that.
'''),
code('''
dist, size = chan["degrees from the nearest eye"], chan["median |z|"]
rho = stats.spearmanr(dist, size)[0]
perm = np.array([stats.spearmanr(dist, rng.permutation(size.values))[0] for _ in range(5000)])
p_rho = (1 + np.sum(perm <= rho)) / 5001
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.scatter(dist, size, s=70, color=[FORE if c in ("AF3", "AF4") else NEUTRAL for c in chan.index], zorder=3)
off = {"AF3": (8, 6, "left"), "AF4": (8, -7, "left"), "F7": (-8, 0, "right"), "FC5": (8, 5, "left"), "P7": (-8, 4, "right"),
       "O2": (-8, 6, "right"), "O1": (-8, -6, "right")}
for c in chan.index:
    dx, dy, ha = off.get(c, (8, 0, "left"))
    label(ax, dist[c], size[c], f"{c}  {size[c]:.2f}", dx=dx, dy=dy, ha=ha, va="center", fs=10)
ax.axhline(no_event, color=INK, ls=":", lw=1)
label(ax, 22, no_event, f"no-event level {no_event:.2f}", ha="left", dy=4)
ax.set(xlabel="angular distance from the nearest eye (degrees, approximate)", ylabel="event size, median |z|", ylim=(0, 4.6), xlim=(20, 150))
ax.set_title(f"Event size falls with distance from the eyes (Spearman rho = {rho:.2f}, p = {p_rho:.4f})")
save_fig(fig, "01_distance_from_eyes")
plt.show()
'''),
md('''
Event size falls with distance from the eyes. The source sits at the eyes, which makes this the electro-oculogram (EOG).
The eye behaves like a battery with the cornea positive (Kim et al., 2009). When the lid closes it slides over the cornea,
and during a deliberate closure the eyeball rolls upward (Suzuki et al., 2016). Both bring the positive field closer to the
forehead. AF3 and AF4 are the EPOC's closest sites to the eyes. This also settles the label coding, because the state coded
2 follows positive frontal steps, as closures should.

> **Finding F2.** Every change of eye state produces a large deflection at AF3 and AF4 that fades with distance from the eyes.

## 10. Do the other 12 channels add information?

We train a three-class logistic regression (nothing, closure, opening) every 31 ms on the waveform from −1.0 to +0.75 s in
0.125-s bins, with blocked cross-validation. The score for *a label change is within 0.25 s* is P(closure) + P(opening).
'''),
code('''
tB = np.arange(FS, N - FS, 4)                             # candidate times every 31 ms
cls3 = np.zeros(len(tB), int)
for u, c in zip(rec.TT, rec.TC):
    cls3[np.abs(tB - u) <= .25 * FS] = 1 if c == 1 else 2
BIN, wave = FS // 8, []
for u in tB:
    s = X[u - FS:u + int(.75 * FS)]
    wave.append((s - s.mean(0))[:(len(s) // BIN) * BIN].reshape(-1, BIN, 14).mean(1))
wave = np.array(wave)                                     # candidates x bins x channels

def blocked_auc(chs):
    F, p = wave[:, :, [IX[c] for c in chs]].reshape(len(tB), -1), np.zeros(len(tB))
    for te, tr in blocked_folds(tB, N):
        q = logreg().fit(F[tr], cls3[tr]).predict_proba(F[te])
        p[te] = q[:, 1] + q[:, 2]
    return roc_auc_score(cls3 > 0, np.convolve(p, np.ones(5) / 5, mode="same"))

SETS = {"AF3 + AF4": ["AF3", "AF4"], "F7 + F8": ["F7", "F8"], "F3 + F4": ["F3", "F4"], "O1 + O2 + P7 + P8": ["O1", "O2", "P7", "P8"], "all 14": SENSORS}
auc = save_table(pd.DataFrame({"channels": [len(v) for v in SETS.values()], "ROC AUC (blocked)": [blocked_auc(v) for v in SETS.values()]}, index=list(SETS)), "01_channel_sets_auc")
fig, ax = plt.subplots(figsize=(9, 3.4))
hbars(ax, auc.index, auc["ROC AUC (blocked)"], fmt="{:.3f}", color=[FORE, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL])
ax.axvline(.5, color=INK, ls="--", lw=1)
ax.set(xlim=(0, 1.02), xlabel="ROC AUC on held-out blocks (dashed line, chance 0.5)", title="Two forehead electrodes do as well as all 14")
save_fig(fig, "01_channel_sets_auc")
plt.show()
'''),
md('''
AF3 + AF4 reach an AUC of 0.866 and all 14 channels 0.857, so the other twelve add nothing. The back of the head stays near
chance. The lateral pair F7 + F8 does as well (0.874), because it sits beside the eyes and the model can combine mixed
shapes. The difference lies in form. AF3 and AF4 deliver one large step of consistent sign, which is what a small helmet
that thresholds a single signal needs.

## 11. Timing and shape of the eye events

For each event we take the steepest edge of the expected sign on the AF3/AF4 average (10-Hz low-pass) and time it at 10%,
50% and 90% of its own height.
'''),
code('''
AF = lowpass(af, 10)
edges = label_edges(rec, AF)
save_table(edges.round(4), "01_event_edges", index=False)
E, lag_ms, dur = edges, 1000 * edges["label minus 50% point (s)"], edges["10-90% time (ms)"]
xs, cl = np.arange(len(E)), (E.type == "closure").to_numpy()
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for ax, v, yl, title in [(axes[0], lag_ms, "label delay (ms)", "Label time minus edge time, rings mark events off the common delay"),
                         (axes[1], dur, "10 to 90% time (ms)", "Duration of the edge")]:
    for mask, col, mk, name in [(cl, CLOSE, "o", "closure"), (~cl, OPEN, "s", "opening")]:
        ax.plot(xs[mask], v[mask], mk, color=col, ms=8, label=name)
    [label(ax, i, v[i], f"{v[i]:.0f}", dy=8) for i in xs]
    ax.set(ylabel=yl, title=title)
off = E["off the common delay"].to_numpy()
axes[0].plot(xs[off], lag_ms[off], "o", ms=16, mfc="none", mec=INK)
axes[0].axhline(0, color=INK, lw=.8)
axes[0].set_ylim(-430, 520)
axes[1].set_ylim(0, 420)
axes[0].legend(loc="lower left", ncols=2)
axes[1].set_xticks(xs, [f"{v:.1f}" for v in E["label (s)"]], rotation=45)
axes[1].set_xlabel("time of the label change (s)")
save_fig(fig, "01_label_delay")
plt.show()
'''),
code('''
ok = ~E["off the common delay"]
c_, o_ = E[ok & (E.type == "closure")], E[ok & (E.type == "opening")]
col = "label minus 50% point (s)"
bf = stats.levene(c_[col], o_[col], center="median").pvalue
a, b = c_["10-90% time (ms)"], o_["10-90% time (ms)"]
diff, both = b.median() - a.median(), np.r_[a.values, b.values]
perm = np.array([np.median(p[len(a):]) - np.median(p[:len(a)]) for p in (rng.permutation(both) for _ in range(10000))])
p_med, p_rank = (1 + np.sum(perm >= diff)) / 10001, stats.mannwhitneyu(b, a, alternative="greater").pvalue
timing = pd.DataFrame({"events": [len(c_), len(o_)], "mean label delay (ms)": [1000 * c_[col].mean(), 1000 * o_[col].mean()],
                       "SD of the delay (ms)": [1000 * c_[col].std(), 1000 * o_[col].std()],
                       "median 10-90% time (ms)": [a.median(), b.median()]}, index=["closures", "openings"])
print(f"delay scatter differs, Brown-Forsythe p = {bf:.3f}")
print(f"openings slower by {diff:.0f} ms, permutation of medians p = {p_med:.3f}, rank test p = {p_rank:.3f}")
save_table(timing.round(1), "01_edge_timing")
'''),
md('''
- **The camera labels trail the forehead edge by about 0.3 s**, for closures and openings alike (298 and 317 ms). A constant
  delay points to the video annotation or to an offset between the two clocks.
- **Labels around openings scatter more** (SD 82 against 32 ms, p = 0.03).
- **Reopening edges tend to be slower** (median 168 against 102 ms). A test on medians gives p = 0.006 and a rank test only
  p = 0.11, so we treat this as a tendency.

Two events, the closure at 111.07 s and the opening at 111.63 s, sit about 0.5 s off the common delay.

> **Finding F3.** The labels lag the eyes by about 0.3 s and scatter more around openings. Reopening tends to be the slower movement.

## 12. Eye events the labels missed

If the labels are incomplete, the forehead signal should show blink-like events where no label changes. We remove slow
drift with a 1-s running median and look for fast positive peaks (40 to 400 ms wide) at least 0.8 s from any label change.
*Blink-sized* means at least half the size of the smallest well-aligned labelled blink, a limit fixed before looking.
'''),
code('''
lab_blinks, cand, MISSED, BLINK_MIN, eligible = find_blinks(rec, AF, edges)
display(save_table(lab_blinks.round(2), "01_labelled_blinks", index=False))
n_open = int((MISSED.state == "open").sum())
share_open = 1 - y[eligible].mean()
p_binom = stats.binomtest(n_open, len(MISSED), share_open, alternative="greater").pvalue
p_size = stats.mannwhitneyu(cand.loc[cand.state == "open", "prominence (µV)"], cand.loc[cand.state == "closed", "prominence (µV)"], alternative="greater").pvalue
print(f"blink-sized means at least {BLINK_MIN:.0f} µV")
print(f"fast transients: {(cand.state == 'open').sum()} in open and {(cand.state == 'closed').sum()} in closed periods "
      f"(largest in closed periods {cand.loc[cand.state == 'closed', 'prominence (µV)'].max():.0f} µV; size test p = {p_size:.3f})")
print(f"blink-sized: {len(MISSED)}, {n_open} in open periods (open share of eligible time {share_open:.2f}, binomial p = {p_binom:.3f})")
save_table(MISSED.round(2), "01_unlabelled_blinks", index=False)
'''),
code('''
W = np.arange(int(-.6 * FS), int(.6 * FS))
ref = lab_blinks.loc[lab_blinks["on common delay"], "peak (s)"].iloc[0]
items = [(ref, "labelled", CLOSE)] + [(u, "no label", INK) for u in MISSED["time (s)"]]
fig, axes = plt.subplots(len(items), 1, figsize=(8, 1.75 * len(items)), sharex=True, sharey=True)
for ax, (u, name, col) in zip(axes, items):
    i = int(round(u * FS))
    v = AF[i + W] - np.median(AF[i + W[:FS // 4]])
    ax.plot(W / FS, v, color=col)
    k = FS // 4 + np.argmax(v[FS // 4:-FS // 4])
    ax.plot(W[k] / FS, v[k], "o", color=col, ms=6)
    label(ax, W[k] / FS, v[k], f"{v[k]:.0f} µV", dx=0, dy=5, fontweight="bold")
    ax.set_title(f"{u:.2f} s, {name}", fontsize=10)
    ax.set_ylabel("µV")
    ax.margins(y=.28)
axes[-1].set_xlabel("time from the peak (s)")
save_fig(fig, "01_unlabelled_blinks")
plt.show()
'''),
md('''
Six blink-sized events appear, all in periods labelled open, where blinking is possible. If they fell at random over the
eligible time they would all land in open periods only 2% of the time (p = 0.023). Their shape matches the labelled blink in
the top panel.

> **Finding F4.** The labels miss short blinks. Without the video we cannot confirm them, so notebook 02 counts them against
> the detector, and every detection of a missed blink scores as a false alarm.

## 13. What the exploration found

| | Finding | Evidence | Strength |
|---|---|---|---|
| F1 | The steady EEG does not reveal the eye state, and alpha does not rise with closed eyes | balanced accuracy 0.52 (p = 0.39) | consistent null, one person |
| F2 | Each eye-state change gives a large deflection at AF3/AF4 that fades with distance from the eyes | about 4 random spreads (p ≤ 0.003), ρ = −0.82 | strong within this recording |
| F2b | The other 12 channels add nothing | AUC 0.866 for two against 0.857 for 14 | moderate |
| F3 | Labels trail the eyes by about 0.3 s, and reopening tends to be slower | 298 and 317 ms; 168 against 102 ms | delay strong, speed moderate |
| F4 | The labels miss short blinks and misplace one | 6 unlabelled blink-sized events (p = 0.023) | moderate, no video to confirm |

**Where this is useful.** A pair of electrodes above the eyes gives a large eye-event signal that can be timed without a
camera. Blink duration and reopening time are established drowsiness markers, which is why Kim and colleagues built a
helmet that reads them for soldiers. Notebook 02 asks whether these findings improve that helmet.
'''),
code('''
save_carry("01_carry", rng, null_t=NULL_T, acc_random=acc_random, acc_blocks=accuracy_score(y, pred), ba_state=ba_state, p_state=p_state,
           rho=rho, p_rho=p_rho, p_holm={c: p_holm[IX[c]] for c in SENSORS}, p_scatter=bf, p_speed_median=p_med, p_speed_rank=p_rank,
           n_open=n_open, n_missed=len(MISSED), p_binom=p_binom)
print(f"total run time: {time.time() - T0:.0f} s")
'''),
]
