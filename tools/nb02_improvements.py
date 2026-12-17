"""Specification of notebooks/02_Helmet_Improvements.ipynb."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 02 · From findings to a better helmet: site, threshold and timing

Notebook 01 found that the eyes show up as large deflections at the two electrodes above the eyes, at the moments they
close or open. This notebook reads a published helmet prototype, picks the gaps this data can test, implements its blink
detector, and measures what each of three changes gains. The three changes together are called **FORTE** in the paper
(Forehead-Referenced Robust Threshold with Edge timing).

| Change | Published helmet | Ours | Section |
|---|---|---|---|
| 1. Electrode site | left temple to jaw | above both eyes, side pads as reference | 5 |
| 2. Threshold | 0.8 × the largest slope of the recording | running median ± k robust SDs of the past 20 s | 6 |
| 3. Timing | peak to peak on the filtered signal | from the edges of the blink | 7 |
'''),
md('''
## 1. Setup

The same setup as notebook 01. The random generator continues where notebook 01 stopped (`results/01_carry.json`), so the
numbers do not depend on how the analysis is split over files.
'''),
code(SETUP + '''
rng, n1 = load_carry("01_carry")
AF_RAW, AF_CLEAN = forehead(rec.Xraw), forehead(X)
AF = lowpass(AF_CLEAN, 10)
edges = label_edges(rec, AF)
lab_blinks, _, MISSED, _, _ = find_blinks(rec, AF, edges)
EV_T, EV_C = rec.EV_T, rec.EV_C
NULL_T = np.array(n1["null_t"])
'''),
md('''
## 2. The published prototype

Kim, Baek, Kim, Lee, Choi and Park (2009), *Helmet-based physiological signal monitoring system*, Eur J Appl Physiol
105:365-372.

| Part | What the paper did |
|---|---|
| Hardware | six dry electrodes at five places on a Korean army helmet (both temples, forehead, upper and lower jaw strip) |
| Eye channel | vertical EOG from the left temple (+) to the lower jaw strip (−) |
| Front end | analogue high-pass at 0.5 Hz, low-pass at 35 Hz, 200 Hz sampling |
| Blink detection | smoothing, 4-Hz low-pass, slope, thresholds at 0.8 × the maximum and 0.8 × the minimum of the whole recording |
| Blink features | closing = start to positive peak; reopening = positive to negative peak; duration = start to negative peak |
| Experiment | 3 men, 12 min sitting, 09:00 against 16:00 |
| Result | alert to drowsy, reopening time 187 to 231 ms and duration 350 to 398 ms; closing time and alpha did not change |

These details come from the project's reading notes. Check them against the full text before quoting them elsewhere.

## 3. Gaps, and which ones this data can test

| | Gap | Can this recording test it? |
|---|---|---|
| G1 | **Timing.** The reopening time ends at a negative peak that comes mainly from the 0.5-Hz high-pass, and it includes the time the lid stays closed | yes (section 7) |
| G2 | **Placement.** The vertical channel runs from the temple to the jaw, far from the eyes | in part, the recording has no jaw electrode (section 5) |
| G3 | **Threshold.** One large artifact or one large blink sets the bar for the whole recording | yes (section 6) |
| G4 | **Validation.** Group means only, no held-out data, and Table 5's percentages appear to carry the wrong names (below) | shapes how we evaluate (notebook 03) |
| G5 | **Alpha** did not follow drowsiness | notebook 01 finds the same non-response to eye closure |
| G6 | Three participants, all men, drowsiness defined by time of day | no |

Table 5 of the paper compares the helmet with the video on 10-s epochs of two people. We recompute its percentages from the
counts in the reading notes.
'''),
code('''
tp, fn, fp, tn = 73, 8, 19, 26                 # counts from the reading notes of Table 5, to be checked against the paper
t5 = pd.Series({"sensitivity, TP / (TP + FN)": tp / (tp + fn), "specificity, TN / (TN + FP)": tn / (tn + fp), "precision, TP / (TP + FP)": tp / (tp + fp),
                "negative predictive value, TN / (TN + FN)": tn / (tn + fn), "accuracy, (TP + TN) / all": (tp + tn) / (tp + fn + fp + tn)}) * 100
print("The paper reports agreement 90.1, sensitivity 79.3 and specificity 76.4 (%)")
save_table(t5.to_frame("recomputed (%)").round(1), "02_paper_table5")
'''),
md('''
With these counts, the value reported as agreement is the sensitivity (90.1), the one reported as sensitivity is the
precision (79.3), and the one reported as specificity is close to the negative predictive value (76.5). The specificity
would be 57.8% and the accuracy 78.6%, so the helmet flags many alert epochs as drowsy.

## 4. Re-implementing the published detector

Where the paper leaves a detail open, we choose and state it. Notebook 03 varies each choice.

- **High-pass 0.5 Hz**, first order and causal, like an analogue RC stage.
- **Smoothing**, a 0.1-s moving average.
- **Low-pass 4 Hz**, second-order Butterworth, zero phase.
- **Events.** Each run of the slope above the upper threshold gives one closing, each run below the lower one reopening.
- **Scoring.** A detection counts if it has the right direction and falls 0.3 s before to 0.7 s after a label change, which
  allows for the 0.3-s label delay. Matching is one to one, and detections of the six unlabelled blinks count as false
  alarms. The first and last second are not scored, which leaves 22 events.

We run it on the AF3/AF4 average, so that this section isolates the rule itself.
'''),
code('''
res = []
for name, sig in [("raw file", AF_RAW), ("after glitch repair", AF_CLEAN)]:
    _, d = paper_chain(sig)
    up, lo = paper_rule(d)
    res.append({"data": name, "upper threshold (µV/s)": up, **score(rec, *detect(d, up, lo))})
save_table(pd.DataFrame(res).set_index("data"), "02_published_rule").round(2)
'''),
md('''
On the raw file the four glitches set the threshold about 200 times higher than on the repaired data, and the detector finds
1 of 22 events. After the repair it finds 5 of 22 without false alarms, which still misses three events in four.

## 5. Change 1 · Put the eye electrodes above the eyes

We compare the sites a helmet can reach on the upper head, alone and in pairs. All EPOC channels share one reference, so
subtracting two channels gives a valid pair. For each site we report the median event step (as in notebook 01), how often
the step has the expected sign, how consistent the shape is (correlation of each event with the average of the others), and
the detection F1 with the running threshold of section 6, its sensitivity k chosen on held-out time blocks.
'''),
code('''
MONT = montages(X)
WIN = np.arange(int(-1.0 * FS), int(0.4 * FS))
def site_metrics(sig):
    z, want, r = steps(sig, EV_T) / robust_sd(steps(sig, NULL_T)), np.where(EV_C == 1, 1, -1), []
    for cls in (1, 0):
        W = np.stack([sig[u + WIN] - sig[u + PRE[0]:u + PRE[1]].mean() for u in EV_T[EV_C == cls]])
        r += [np.corrcoef(W[i], np.delete(W, i, 0).mean(0))[0, 1] for i in range(len(W))]
    det = nested_robust(rec, paper_chain(sig)[1])
    return {"closing step (z)": np.median(z[EV_C == 1]), "reopening step (z)": np.median(z[EV_C == 0]),
            "expected sign": np.mean(np.sign(z) == want), "shape consistency (r)": np.median(r), "F1": det["F1"],
            "found": det["hits"], "false alarms": det["false alarms"], "k per block": det["k chosen per block"]}
sites = pd.DataFrame({k: site_metrics(v) for k, v in MONT.items()}).T
emg = {c: welch(X[rec.far, IX[c]] - X[rec.far, IX[c]].mean(), fs=FS, nperseg=256) for c in ("F7", "F8", "T7", "T8", "AF3", "AF4")}
print("20 to 40 Hz power away from events (µV²/Hz):", {c: round(float(P[(f >= 20) & (f <= 40)].mean()), 2) for c, (f, P) in emg.items()})
save_table(sites, "02_electrode_sites")
'''),
code('''
fig, ax = plt.subplots(figsize=(7.6, 7.4))
ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=2, ec=INK))
ax.plot([-.1, 0, .1], [.995, 1.12, .995], color=INK)
for sx in (-1, 1):
    ax.add_patch(plt.Circle((sx * .33, 1.0), .085, color=INK, alpha=.25))
ev = pd.read_csv(RES_DIR / "01_channel_event_size.csv", index_col=0)["median |z|"]
for c in SENSORS:
    pol, az = POS[c]
    px, py = -pol / 95 * np.sin(np.radians(az)), pol / 95 * np.cos(np.radians(az))
    col = FORE if c in ("AF3", "AF4") else PAPER if c in ("F7", "F8") else TUNED if c in ("T7", "T8") else NEUTRAL
    ax.scatter(px, py, s=1150, color=col, zorder=3)
    ax.text(px, py, f"{c}\\n{ev[c]:.2f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=4)
for k, (txt, col) in enumerate([("above the eyes (ours)", FORE), ("temples (published)", PAPER), ("side pads (our reference)", TUNED), ("other sites", NEUTRAL)]):
    ax.scatter([], [], s=90, color=col, label=txt)
ax.text(0, 1.16, "nose", ha="center")
ax.legend(loc="upper center", bbox_to_anchor=(.5, .02), ncols=2)
ax.set(xlim=(-1.2, 1.2), ylim=(-1.1, 1.28), aspect="equal", title="Head from above, value = event size (median |z|)")
ax.axis("off")
save_fig(fig, "02_electrode_map")
plt.show()
'''),
code('''
names, green = sites.index, [FORE if k == "AF3/AF4 - T7/T8" else NEUTRAL for k in sites.index]
fig, axes = plt.subplots(3, 1, figsize=(9.5, 15), height_ratios=[1.35, 1, 1])
hbars(axes[0], names, sites["closing step (z)"], color=CLOSE, height=.38, offset=-.2, label="closing")
hbars(axes[0], names, sites["reopening step (z)"], color=OPEN, height=.38, offset=.2, label="reopening")
axes[0].axvline(0, color=INK, lw=.8)
axes[0].set(xlim=(-5.2, 7.2), xlabel="median step (units of the null spread)", title="Size of the eye event by site")
axes[0].legend(loc="upper left")
hbars(axes[1], names, sites["F1"], color=green, texts=[f"{a:.2f} ({b} of 22 found, {c} false alarms)" for a, b, c in zip(sites["F1"], sites["found"], sites["false alarms"])])
axes[1].set(xlim=(0, 1.15), xlabel="detection F1, running threshold, k chosen on held-out blocks", title="Detection by site")
hbars(axes[2], names, sites["expected sign"], color=green, texts=[f"{round(a * 21)} of 21 (shape r = {b:.2f})" for a, b in zip(sites["expected sign"], sites["shape consistency (r)"])])
axes[2].set(xlim=(0, 1.15), xlabel="share of events with the expected sign", title="Consistency by site")
save_fig(fig, "02_electrode_sites")
plt.show()
'''),
md('''
- Over each eye, AF3 and AF4 give a closing step near 5, the expected sign in 18 of 21 events and F1 of 0.71 to 0.72.
- **The temples disagree with each other.** F8 comes close to the forehead (3.70), but F7, where the paper places its
  positive electrode, gives 0.52 with the expected sign in only 12 of 21 events.
- **Pairs that span left to right cancel the blink**, because a blink moves both sides the same way.
- **The forehead against the side pads** reaches a step of 6.12 and F1 0.71 with 5 false alarms.

AF3 alone has a marginally higher F1 (0.72), so the side reference is chosen for its larger step and its cancellation of
signals common to the whole head, not for a better F1. The recording has no jaw electrode, so the paper's real vertical
channel cannot be rebuilt. We also expected more muscle noise at the temples, but the 20 to 40 Hz power printed above does
not show it in this quiet recording.

**Change for the prototype.** One electrode above each eye in the front pad, with their average referenced to the side pads.

## 6. Change 2 · A threshold that follows the background

The published threshold depends on one number, the steepest slope anywhere in the recording. We replace it with the running
median of the slope ± k robust SDs over the past 20 s. The sensitivity k is the only value we tune, and to avoid tuning on
the data we score, k is chosen on five time blocks and scored on the sixth, for each block in turn.
'''),
code('''
rows = []
for name, sig in [("raw file", AF_RAW), ("after glitch repair", AF_CLEAN)]:
    _, d = paper_chain(sig)
    rows.append({"data": name, "rule": "published, 0.8 x max", **score(rec, *detect(d, *paper_rule(d)))})
    rows.append({"data": name, "rule": "running threshold", **nested_robust(rec, d)})
rules = save_table(pd.DataFrame(rows), "02_threshold_rules", index=False)
display(rules.round(2))
K = int(pd.Series(rules.iloc[3]["k chosen per block"]).mode()[0])
fig, ax = plt.subplots(figsize=(9, 3.2))
hbars(ax, [f"{a}\\n{b}" for a, b in zip(rules["data"], rules["rule"])], rules["F1"], color=[PAPER, FORE] * 2,
      texts=[f"{f:.2f} ({h} of 22 found, {fa} false alarms)" for f, h, fa in zip(rules["F1"], rules["hits"], rules["false alarms"])])
ax.set(xlim=(0, 1), xlabel="F1, AF3/AF4 mean", title="The running threshold on the forehead signal")
save_fig(fig, "02_threshold_rules")
plt.show()
print(f"k used for the forehead mean from here on: {K}")
'''),
md('''
On the raw file the running threshold finds 16 of 22 events where the published rule finds 1, at the price of 23 false
alarms. After the repair it finds 15 of 22 with 8 false alarms, F1 0.67 against 0.37. The held-out blocks chose k = 7 or 8.
The next figure shows why the published rule misses so much even on clean data.
'''),
code('''
_, d = paper_chain(AF_CLEAN)
up_r, _lo = robust_thresholds(d, K)
up_p, lo_p = paper_rule(d)
slope = np.array([d[u - int(.7 * FS):u + int(.3 * FS)].max() if c == 1 else -d[u - int(.7 * FS):u + int(.3 * FS)].min() for u, c in zip(EV_T, EV_C)])
save_table(pd.DataFrame({"label (s)": EV_T / FS, "type": np.where(EV_C == 1, "closing", "reopening"), "steepest slope (µV/s)": slope}), "02_event_slopes", index=False)
o, ys = np.argsort(-slope), np.arange(len(slope))
fig, ax = plt.subplots(figsize=(9, 8))
for cls, col, mk, name in [(1, CLOSE, "o", "closing edge"), (0, OPEN, "s", "reopening edge")]:
    m = EV_C[o] == cls
    ax.hlines(ys[m], 0, slope[o][m], color=col, lw=1.2, alpha=.5)
    ax.plot(slope[o][m], ys[m], mk, color=col, ms=8, label=name)
for v, col, ls, name in [(up_p, PAPER, "-", f"0.8 x largest rise, {up_p:.0f}"), (-lo_p, PAPER, "--", f"0.8 x largest fall, {-lo_p:.0f}"),
                         (np.median(up_r), FORE, "-", f"running threshold, k = {K}, median {np.median(up_r):.0f}")]:
    ax.axvline(v, color=col, ls=ls, label=name, zorder=1)
for i in ys:
    label(ax, slope[o][i], i, f"{slope[o][i]:.0f}", dx=8, dy=0, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=.8), zorder=5)
ax.set_yticks(ys, [f"{u:.1f} s" for u in EV_T[o] / FS])
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set(xlim=(0, slope.max() * 1.1), xlabel="steepest slope of the filtered forehead signal (µV/s)", title="The published threshold sits above most real eye events")
ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor="none")
save_fig(fig, "02_event_slopes")
plt.show()
print(f"above the published threshold: {(slope[EV_C == 1] > up_p).sum()} of 10 closings, {(slope[EV_C == 0] > -lo_p).sum()} of 11 reopenings")
'''),
md('''
The published rule sits above 8 of 10 closings and 9 of 11 reopenings. Lowering the fraction would catch more, and
notebook 03 shows that 0.5 × max reaches F1 0.71 on clean data. Any rule based on the maximum still shares a second
weakness, because one artifact larger than the eye events moves the bar for the whole recording.

**Stress test.** We add one artifact at a random quiet time, 30 times per size, and score the published rule, a re-tuned
0.5 × max rule and the running threshold on the same signals.
'''),
code('''
EVENT = edges.loc[~edges["off the common delay"], "edge size (µV)"].abs().median()
gs = np.abs(AF_RAW[rec.glitch] - AF_CLEAN[rec.glitch])
print(f"typical eye-event edge: {EVENT:.0f} µV; the four recorded glitches measure {np.round(gs / EVENT).astype(int).tolist()} times that")
mc = pd.DataFrame(stress_test(rec, AF_CLEAN, EVENT, K, rng))
stress = mc.groupby(["artifact", "rule", "size"])[["recall", "false alarms"]].mean().reset_index()
save_table(stress, "02_stress_test", index=False)
for col, name, title, lim in [("recall", "02_stress_recall", "Recall after one", (-.07, .92)), ("false alarms", "02_stress_false_alarms", "False alarms after one", (-1.2, 13))]:
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.4), sharex=True)
    for ax, kind in zip(axes, KINDS):
        g = {r: stress[(stress.artifact == kind) & (stress.rule == r)][col].to_numpy() for r in ("running", "0.5 x max", "0.8 x max")}
        xs = np.arange(len(LEVELS))
        for r, c, mk, lab in [("0.8 x max", PAPER, "s", "published, 0.8 x max"), ("0.5 x max", TUNED, "^", "re-tuned, 0.5 x max"), ("running", FORE, "o", f"running threshold, k = {K}")]:
            ax.plot(xs, g[r], mk + "-", color=c, ms=7, label=lab)
        for i in xs:                                         # one label per distinct value, spread so they do not collide
            vals = sorted({round(float(g[r][i]), 2 if col == "recall" else 1) for r in g}, reverse=True)
            for j, v in enumerate(vals):
                own = [c for r, c in (("running", FORE), ("0.5 x max", TUNED), ("0.8 x max", PAPER)) if round(float(g[r][i]), 2 if col == "recall" else 1) == v]
                near = j > 0 and vals[j - 1] - v < .09 * (lim[1] - lim[0])
                label(ax, i, v, f"{v:.2f}" if col == "recall" else f"{v:.1f}", dy=-8 if near else 7, va="top" if near else "bottom", color=own[0] if len(own) == 1 else INK, fontweight="bold")
        ax.set(ylabel=f"{col}, mean of 30 runs", ylim=lim, title=f"{title} {kind}")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.08), ncols=3)
    axes[1].set_xticks(xs, [f"{v:g}" for v in LEVELS])
    axes[1].set_xlabel(f"artifact size (multiples of a typical eye event, {EVENT:.0f} µV), black labels are shared by two or three rules")
    save_fig(fig, name)
    plt.show()
'''),
md('''
A single movement bump twice the size of an eye event cuts the published rule's recall to almost zero, and five times the
size defeats the re-tuned rule as well. A one-sample glitch defeats both at 30 eye events, and the four glitches in this
file measure 24 to 2,764. The running threshold keeps a recall of 0.65 or more at every size. Its false alarms rise from
about 6 to 8 or 10, and most of the extra ones sit on the artifact's own edges.

**Change for the prototype.** Repair isolated glitches, then detect against a running median ± k robust SDs of the past 20 s.

## 7. Change 3 · Time the blink from its edges

The paper's drowsiness result rests on timing. Reopening time rose by 44 ms while closing time stayed flat. We test how well
a camera can serve as the timing reference, what the published definition measures on real blinks, and whether it can tell a
longer closure from a slower reopening.

### 7.1 The camera as a reference

The camera's offset is estimated from the closures alone and then applied to every event.
'''),
code('''
A = edges[~edges["off the common delay"]]
cl, op = [A.loc[A.type == k, "label minus 50% point (s)"].to_numpy() for k in ("closure", "opening")]
offset = np.median(cl)
loo = 1000 * np.array([cl[i] - np.median(np.delete(cl, i)) for i in range(len(cl))])
rest = 1000 * (op - offset)
align = pd.DataFrame({"events": [len(loo), len(rest)], "residual mean (ms)": [loo.mean(), rest.mean()],
                      "residual SD (ms)": [loo.std(ddof=1), rest.std(ddof=1)], "largest |residual| (ms)": [np.abs(loo).max(), np.abs(rest).max()]},
                     index=["closures (leave-one-out)", "openings"])
print(f"offset estimated from the closures: {1000 * offset:.0f} ms")
display(save_table(align.round(1), "02_camera_residuals"))
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharey=True)
for ax, v, col, mk, k in [(axes[0], loo, CLOSE, "o", "closure"), (axes[1], rest, OPEN, "s", "opening")]:
    ax.axhspan(-44, 44, color=INK, alpha=.08, lw=0)
    ax.axhline(0, color=INK, lw=.8)
    ax.plot(np.arange(len(v)), v, mk, color=col, ms=9)
    for i, q in enumerate(v):
        label(ax, i, q, f"{q:.0f}", dy=8 if q >= 0 else -8, va="bottom" if q >= 0 else "top")
    ax.set_xticks(np.arange(len(v)), [f"{u:.1f}" for u in A.loc[A.type == k, "label (s)"]])
    ax.set(ylabel="residual (ms)", ylim=(-210, 190), title=f"{k.capitalize()} labels after alignment, SD {v.std(ddof=1):.0f} ms")
axes[1].set_xlabel("time of the label change (s), grey band = the 44-ms drowsiness effect")
save_fig(fig, "02_camera_residuals")
plt.show()
'''),
md('''
Closure labels still scatter by 35 ms and opening labels by 82 ms. The drowsiness effect on reopening is 44 ms. A camera
reference of this quality can confirm that an eye event happened, but it cannot time its phases.

### 7.2 Blink phases on real blinks

We take the nine blinks with trustworthy timing (three labelled, six unlabelled) and measure each two ways.

- **Edge timing (ours).** Closing = 10 to 90% of the rising edge. Closed plateau = rising edge at 90% to falling edge at 90%.
  Reopening = 90 to 10% of the falling edge.
- **Published.** Closing = start to positive peak. Reopening = positive to negative peak of the filtered signal.
'''),
code('''
BL = pd.concat([lab_blinks.loc[lab_blinks["on common delay"], ["peak (s)"]].assign(source="labelled"),
                MISSED[["time (s)"]].rename(columns={"time (s)": "peak (s)"}).assign(source="unlabelled")], ignore_index=True)
SIG_P, _d = paper_chain(AF_CLEAN)
ph = pd.DataFrame([{"blink at (s)": u, "source": s, **edge_phases(AF, u), **paper_phases(SIG_P, u)} for u, s in zip(BL["peak (s)"], BL["source"])])
display(save_table(ph.round(1), "02_blink_phases", index=False))
slower, ties = int((ph["reopening (ms)"] > ph["closing (ms)"]).sum()), int((ph["reopening (ms)"] == ph["closing (ms)"]).sum())
p_sign, ratio = stats.binomtest(slower, len(ph) - ties, .5).pvalue, np.median(ph["published reopening (ms)"] / ph["reopening (ms)"])
print(f"reopening slower than closing in {slower} of {len(ph)} blinks (sign test p = {p_sign:.2f}); published reopening is {ratio:.1f} times the movement")
fig, axes = plt.subplots(2, 1, figsize=(9.5, 11), height_ratios=[1, 1.7])
i, W = int(round(BL["peak (s)"].iloc[0] * FS)), np.arange(int(-.5 * FS), int(.8 * FS))
base = slice(i - int(.45 * FS), i - int(.25 * FS))
for s, col, name in [(AF, INK, "as recorded (0.2-Hz high-pass)"), (SIG_P, PAPER, "published chain (0.5-Hz high-pass)")]:
    v = s[i + W] - np.median(s[base])
    axes[0].plot(W / FS, v, color=col, label=name)
    for k in [np.argmax(v)] + ([np.argmin(v)] if col == PAPER else []):
        axes[0].plot(W[k] / FS, v[k], "o", color=col, ms=7)
        hi = v[k] > 0
        label(axes[0], W[k] / FS, v[k], f"{v[k]:.0f} µV at {W[k] / FS:.2f} s", dx=(-22 if col == PAPER else -8) if hi else 0, dy=0 if hi else -8,
              ha="right" if hi else "center", va="center" if hi else "top", color=col, fontweight="bold")
axes[0].axhline(0, color=NEUTRAL, lw=.8)
axes[0].set(ylim=(-62, 160), xlabel=f"time from the blink peak at {BL['peak (s)'].iloc[0]:.2f} s (s)", ylabel="µV", title="The negative peak comes from the filter")
axes[0].legend(loc="upper right")
ax, pos, left = axes[1], np.arange(len(ph)), np.zeros(len(ph))
for c, col, tc in [("closing (ms)", CLOSE, "white"), ("closed plateau (ms)", "#CFCFCF", INK), ("reopening (ms)", OPEN, "white")]:
    v = ph[c].to_numpy()
    ax.barh(pos - .2, v, .38, left=left, color=col, label=c.replace(" (ms)", ""))
    [ax.text(a + b / 2, q - .2, f"{b:.0f}", ha="center", va="center", color=tc, fontsize=9) for a, b, q in zip(left, v, pos)]
    left += v
hbars(ax, [f"{u:.1f} s" for u in ph["blink at (s)"]], ph["published reopening (ms)"], fmt="{:.0f}", color=PAPER, height=.38, offset=.2, label="published reopening time")
ax.set(xlabel="duration (ms)", xlim=(0, ph["published reopening (ms)"].max() * 1.12))
ax.set_title("Phases of nine blinks, the first three are labelled", pad=26)
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=4)
save_fig(fig, "02_blink_phases")
plt.show()
'''),
md('''
The recorded signal returns to the baseline, while the 0.5-Hz high-pass pushes it below. The published reopening time
therefore ends at a point the filter largely creates. On these nine blinks it runs about four times longer than the
reopening movement itself. Reopening was slower than closing in 7 of 9 blinks, which does not settle the question in so
small a sample (p = 0.18).

### 7.3 Can the published measure tell a longer closure from a slower reopening?

Drowsy blinks can lengthen in two ways. The lid stays down longer, or it rises more slowly. We build blinks with known
phases, pass them through the EPOC's 0.2-Hz high-pass, add them to real quiet stretches of this recording, and measure them
both ways, with 60 noise draws per setting.
'''),
code('''
amp = lab_blinks.loc[lab_blinks["on common delay"], "prominence (µV)"].median()
c0, r0 = ph["closing (ms)"].median(), ph["reopening (ms)"].median()
sim_a = pd.DataFrame(sum([simulate_blinks(rec, AF_CLEAN, c0, p, r0, amp, rng) for p in (0, 50, 100, 150, 200)], []))
sim_b = pd.DataFrame(sum([simulate_blinks(rec, AF_CLEAN, c0, 50, r, amp, rng) for r in (60, 90, 120, 150, 180)], []))
COLS = [("published reopening (ms)", PAPER, "s", "published reopening"), ("edge reopening (ms)", OPEN, "o", "edge reopening (ours)"), ("edge plateau (ms)", "#666666", "^", "edge plateau (ours)")]
save_table(pd.concat([D.groupby(["plateau set (ms)", "reopening set (ms)"])[[c[0] for c in COLS]].agg(["mean", "std"]) for D in (sim_a, sim_b)]).round(1), "02_blink_simulation")
slope_p, slope_e = [np.polyfit(sim_a["plateau set (ms)"], sim_a[c], 1)[0] for c in ("published reopening (ms)", "edge reopening (ms)")]
fig, axes = plt.subplots(2, 1, figsize=(9.5, 10))
for ax, D, xc, title, xl in [(axes[0], sim_a, "plateau set (ms)", f"Longer closure, reopening fixed at {r0:.0f} ms", "true closed plateau (ms)"),
                             (axes[1], sim_b, "reopening set (ms)", "Slower reopening, plateau fixed at 50 ms", "true reopening time (ms)")]:
    g = D.groupby(xc)
    M = {c[0]: g[c[0]].mean() for c in COLS}
    for c, col, mk, name in COLS:
        ax.errorbar(M[c].index, M[c], yerr=g[c].std(), fmt=mk + "-", color=col, ms=8, capsize=4, elinewidth=1.2, label=name)
        for x0, v in M[c].items():
            up = c == COLS[0][0] or v > M[COLS[2][0] if c == COLS[1][0] else COLS[1][0]][x0]
            label(ax, x0, v, f"{v:.0f}", dx=13, dy=4 if up else -4, va="bottom" if up else "top", color=col, fontweight="bold")
    ax.margins(x=.07)
    ax.set(ylim=(0, 365), xlabel=xl, ylabel="measured (ms), mean and SD", title=title)
axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.07), ncols=3)
save_fig(fig, "02_blink_simulation")
plt.show()
print(f"per extra ms of closure, the published reopening changes by {slope_p:.2f} ms and the edge reopening by {slope_e:.2f} ms")
'''),
md('''
**Top.** With the reopening speed fixed, a longer closure raises the published reopening time by about half a millisecond
per millisecond, while the edge measure stays flat and the edge plateau follows the true plateau. **Bottom.** When the
reopening slows, the edge measure follows it and the published measure follows only in part.

The 44-ms rise in the paper could therefore mean a slower lid, a longer closure, or both. Edge timing tells them apart.

**Change for the prototype.** Keep the high-pass corner low (0.2 Hz or less), time closing, plateau and reopening from the
edges, and use the camera only to check event counts.

## 8. The improved prototype, end to end

The grid crosses the electrode site with the detection rule, so each change shows its own contribution.
'''),
code('''
rows = []
for site, name in [("F7, left temple", "left temple"), ("AF3/AF4 mean", "above the eyes"), ("AF3/AF4 - T7/T8", "above the eyes, side reference")]:
    _, d = paper_chain(MONT[site])
    for rule, s in [("published, 0.8 x max", score(rec, *detect(d, *paper_rule(d)))), ("running threshold", nested_robust(rec, d))]:
        rows.append({"site": name, "rule": rule, "found": s["hits"], "events": 22, "false alarms": s["false alarms"], "precision": s["precision"],
                     "recall": s["recall"], "F1": s["F1"], "k per block": s.get("k chosen per block")})
_, d = paper_chain(rec.Xraw[:, IX["F7"]])
before = score(rec, *detect(d, *paper_rule(d)))
grid = save_table(pd.DataFrame(rows), "02_ablation", index=False)
display(grid.round(2))
print(f"published set-up on the raw file (temple, 0.8 x max): {before['hits']} of 22, {before['false alarms']} false alarms")
fig, ax = plt.subplots(figsize=(9.5, 4.8))
hbars(ax, [f"{a}\\n{b}" for a, b in zip(grid.site, grid.rule)], grid.F1, color=[PAPER, FORE] * 3,
      texts=[f"{f:.2f} ({h} of 22 found, {fa} false alarms)" for f, h, fa in zip(grid.F1, grid.found, grid["false alarms"])])
ax.set(xlim=(0, 1.1), xlabel="F1 on glitch-repaired data", title="What each change adds")
save_fig(fig, "02_ablation")
plt.show()
'''),
md('''
Over the temple, the running threshold raises F1 from 0.15 to 0.55. Moving to the forehead raises it to 0.67, and the side
reference to 0.71 with 5 false alarms. **The fair baseline is 2 of 22**, the published rule on the same repaired data. On the
raw file it finds 0 of 22, because the glitches set its threshold.

**The sensitivity k belongs to a montage.** The held-out blocks chose k = 7 or 8 for the forehead mean, but k = 10 in all six
blocks for the final montage. With k = 8 the final montage scores F1 0.64 (notebook 03). `improved_eye_events` therefore uses
k = 10. It takes a frame in the EPOC format and returns each eye event with its direction and edge timing.
'''),
code('''
events, bad = improved_eye_events(rec.raw)
print(f"repaired rows: {bad.tolist()}; events detected: {len(events)}")
save_table(events.round(3), "02_detected_events", index=False)
display(events.head(10).round(1))
sig = lowpass(MONT["AF3/AF4 - T7/T8"], 10)
sig, t = sig - np.median(sig), np.arange(N) / FS
fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharey=True)
for k, ax in enumerate(axes):
    a, b = k * 30, min((k + 1) * 30, N / FS)
    shade_closed(ax, rec)
    ax.plot(t, sig, color=INK, lw=1)
    for u, kind in zip(events["time (s)"], events["event"]):
        if a <= u < b:
            v, c = sig[int(u * FS)], CLOSE if kind == "closing" else OPEN
            ax.plot(u, v, "^" if kind == "closing" else "v", color=c, ms=10, zorder=5)
            side = -1 if kind == "closing" else 1                   # closings to the left of the rise, reopenings to the right
            label(ax, u, v, f"{u:.1f} s", dx=7 * side, dy=0, ha="right" if side < 0 else "left", va="center", color=c, fontweight="bold")
    ax.set(xlim=(a, a + 30), ylabel="µV", title=f"{a} to {a + 30} s")
axes[0].plot([], [], "^", color=CLOSE, ms=9, label="detected closing")
axes[0].plot([], [], "v", color=OPEN, ms=9, label="detected reopening")
axes[0].legend(loc="lower center", bbox_to_anchor=(.6, 1.0), ncols=2)
axes[-1].set_xlabel("time (s), shaded = labelled closed (labels trail the eyes by about 0.3 s)")
save_fig(fig, "02_detected_events")
plt.show()
'''),
md('''
## 9. Proposed changes to the helmet

| Element | Published | Improved | Evidence |
|---|---|---|---|
| Eye electrodes | left temple (+) to jaw (−) | one above each eye, average referenced to the side pads | step 6.12 against 0.52 |
| Front-end high-pass | 0.5 Hz | 0.2 Hz or less | section 7.2, the 0.5-Hz stage creates the negative peak |
| Artifact handling | none described | repair isolated glitches | section 4 |
| Detection | 0.8 × whole-recording maximum, after the fact | running median ± k robust SDs of the past 20 s, k set per montage | 15 against 4 of 22 at the same montage; recall holds under artifacts |
| Blink timing | peak to peak on the filtered signal | closing, plateau and reopening from the edges | 0.48 against 0.03 ms per ms of closure |
| Camera | reference for blinks | check of event counts after alignment | residual SD 35 to 82 ms against a 44-ms effect |

The 4-Hz low-pass used here is zero-phase, and the glitch rule uses the whole recording, so the pipeline is not yet fully
causal. Both need a causal version before real-time use.
'''),
code('''
save_carry("02_carry", rng, k_forehead=K, slower=slower, n_blinks=len(ph), p_sign=p_sign, ratio=ratio, slope_published=slope_p, slope_edge=slope_e,
           blink_peaks=BL["peak (s)"].tolist(), before_hits=before["hits"], before_false_alarms=before["false alarms"])
print(f"total run time: {time.time() - T0:.0f} s")
'''),
]
