"""Specification of notebooks/03_Validation.ipynb."""
from nbtools import SETUP, code, md

CELLS = [
md('''
# 03 · Validation: how far can the results be trusted?

Six checks, from the data upward.

| Check | Question | Section |
|---|---|---|
| V1 | Are the data and labels what we think they are? | 2 |
| V2 | Does the forehead finding survive other reasonable analyses? | 3 |
| V3 | Do the claims beat chance? | 4 |
| V4 | Do the results depend on choices we made? | 5 |
| V5 | Did tuning or overfitting inflate a score? | 6 |
| V6 | What can this recording not show? | 7 |
'''),
md('''
## 1. Setup

The random generator continues where notebook 02 stopped.
'''),
code(SETUP + '''
_, n1 = load_carry("01_carry")
rng, n2 = load_carry("02_carry")
EV_T, EV_C, NULL_T = rec.EV_T, rec.EV_C, np.array(n1["null_t"])
AF = lowpass(forehead(X), 10)
edges = label_edges(rec, AF)
Z_ev = steps(X, EV_T) / robust_sd(steps(X, NULL_T))
MONT = montages(X)
D_AF, D_FORTE = paper_chain(MONT["AF3/AF4 mean"])[1], paper_chain(MONT["AF3/AF4 - T7/T8"])[1]
'''),
md('''
## 2. V1 · Data and label integrity
'''),
code('''
pair = Z_ev[:, [IX["AF3"], IX["AF4"]]].mean(1)
zmax = rec.Z.max(1)
checks = pd.DataFrame({
    "glitch rows identical at |z| > 20, 50 and 100": all(np.array_equal(np.flatnonzero(zmax > v), rec.glitch) for v in (20, 50, 100)),
    "rows / 117 s (EPOC rate is 128 Hz)": f"{N / 117:.2f}",
    "closures with a positive forehead step": f"{(pair[EV_C == 1] > 0).sum()} of {(EV_C == 1).sum()}",
    "openings with a negative forehead step": f"{(pair[EV_C == 0] < 0).sum()} of {(EV_C == 0).sum()}",
    "unlabelled blink-sized events inside open periods": f"{n1['n_open']} of {n1['n_missed']}",
    "label changes that share the common camera delay": f"{(~edges['off the common delay']).sum()} of {len(edges)}"}, index=["result"]).T
save_table(checks, "03_integrity")
'''),
md('''
The three openings without a negative step end the three labelled blinks (22.9, 99.8 and 111.6 s). Their *before* window
falls before the blink began, when the eyes were open, so no net step is expected.

## 3. V2 · Does the forehead finding survive other analyses?

We resample the 21 events with replacement, split the recording in halves, separate closures from openings, shift the
measurement windows, and leave the glitches in.
'''),
code('''
def event_size(sig, pre=PRE, post=POST):
    return np.median(np.abs(steps(sig, EV_T, pre, post) / robust_sd(steps(sig, NULL_T, pre, post))), 0)
def top(v, k=3):
    return [SENSORS[j] for j in np.argsort(v)[::-1][:k]]
def w(a, b):
    return int(a * FS), int(b * FS)
half = EV_T < N // 2
med = lambda m: np.median(np.abs(Z_ev[m]), 0)
variants = {"all 21 events (main analysis)": med(slice(None)), "first half of the recording": med(half), "second half of the recording": med(~half),
            "closures only": med(EV_C == 1), "openings only": med(EV_C == 0),
            "windows 0.2 s earlier": event_size(X, w(-1.3, -1.0), w(-.3, 0)), "windows 0.1 s later": event_size(X, w(-1.0, -.7), w(0, .3)),
            "glitch rows left in": event_size(rec.Xraw)}
pairs, first = np.zeros(14), 0
for _i in range(2000):
    two = top(np.median(np.abs(Z_ev[rng.integers(0, len(EV_T), len(EV_T))]), 0), 2)
    pairs[[IX[c] for c in two]] += 1
    first += two[0] in ("AF3", "AF4")
V = pd.DataFrame(variants, index=SENSORS).T
V["top three"] = [", ".join(top(v)) for v in variants.values()]
display(save_table(V.round(3), "03_robust_sites")[["top three"]])
share = pd.Series(pairs / 2000, SENSORS).sort_values(ascending=False)
save_table(share.to_frame("share of resamples in the top two"), "03_bootstrap_top_two")
print(f"AF3 or AF4 is first in {first / 20:.1f}% of 2000 resamples")
fig, axes = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[1.1, 1])
M = V[SENSORS].to_numpy(float)
im = axes[0].imshow(M, cmap="Greens", vmin=0, vmax=6, aspect="auto")
matrix_values(axes[0], M, limit=3.4)
axes[0].set_xticks(range(14), SENSORS)
axes[0].set_yticks(range(len(V)), V.index)
axes[0].grid(False)
axes[0].set_title("Event size (median |z|) under eight analyses")
hbars(axes[1], share.index, share, color=[FORE if c in ("AF3", "AF4") else NEUTRAL for c in share.index], texts=[f"{v:.1%}" for v in share])
axes[1].set(xlim=(0, 1.12), xlabel="share of 2,000 bootstrap resamples", title="How often each channel is among the two strongest")
save_fig(fig, "03_robust_sites")
plt.show()
'''),
md('''
AF3 and AF4 take the first two places in every variant and in most bootstrap resamples. F8 is the steady third, except in the
second half of the recording.

## 4. V3 · Do the claims beat chance?

The final montage is scored against 1,000 circular shifts of the labels. This test uses the fixed value k = 8 (chosen for the
forehead mean before this montage was scored), so it carries no tuning on the montage it tests.
'''),
code('''
K = n2["k_forehead"]
dt, dp = detect(D_FORTE, *robust_thresholds(D_FORTE, K))
inside, keep = rec.scorable[dt], rec.scorable[rec.TT]
dt, dp, lt, lc = dt[inside], dp[inside], rec.TT[keep], rec.TC[keep]
f1_obs = score_against(dt, dp, lt, lc)
f1_null = np.array([score_against(dt, dp, (lt + rng.integers(5 * FS, N - 5 * FS) - FS) % (N - 2 * FS) + FS, lc) for _i in range(1000)])
p95, p_det = np.percentile(f1_null, 95), (1 + np.sum(f1_null >= f1_obs)) / 1001
fig, ax = plt.subplots(figsize=(9, 4))
h, e, _p = ax.hist(f1_null, bins=np.arange(-.02, .42, .04), color="#C9CDC9", ec="white")
[label(ax, (a + b) / 2, q, f"{int(q)}", dy=2) for q, a, b in zip(h, e[:-1], e[1:]) if q]
for v, col, ls, name in [(p95, INK, "--", "95th percentile of the null"), (f1_obs, FORE, "-", f"real labels, k = {K}")]:
    ax.axvline(v, color=col, ls=ls)
    ax.annotate(f"{name}\\n{v:.2f}", (v, h.max() * 1.05), xytext=(6, 0), textcoords="offset points", va="center", color=col, fontweight="bold")
ax.set(xlim=(-.04, .95), ylim=(0, h.max() * 1.2), xlabel="F1 with labels shifted in time (1,000 shifts)", ylabel="shifts", title=f"The detector beats chance (p = {p_det:.3f})")
save_fig(fig, "03_chance_detector")
plt.show()
H = n1["p_holm"]
claims = pd.DataFrame([
    ["eye-event steps at AF3 / AF4 exceed random times", f"p (Holm) = {H['AF3']:.3f} / {H['AF4']:.3f}", "5,000 random-time draws"],
    ["event size falls with distance from the eyes", f"rho = {n1['rho']:.2f}, p = {n1['p_rho']:.4f}", "permutation, 14 channels"],
    ["open or closed readable from a 1-s window", f"BA = {n1['ba_state']:.3f}, p = {n1['p_state']:.2f}", "time-shifted labels"],
    ["opening labels scatter more than closing labels", f"p = {n1['p_scatter']:.3f}", "Brown-Forsythe"],
    ["reopening edges slower than closing edges", f"p = {n1['p_speed_median']:.3f} (medians), {n1['p_speed_rank']:.3f} (ranks)", "permutation, Mann-Whitney"],
    ["reopening slower than closing within blinks", f"{n2['slower']} of {n2['n_blinks']}, p = {n2['p_sign']:.2f}", "sign test"],
    ["unlabelled blink-sized events only in open periods", f"{n1['n_open']} of {n1['n_missed']}, p = {n1['p_binom']:.3f}", "binomial"],
    ["improved detector beats chance", f"F1 = {f1_obs:.2f}, null 95th percentile {p95:.2f}, p = {p_det:.3f}", "labels shifted in time"]],
    columns=["claim", "result", "test"], index=range(1, 9))
save_table(claims, "03_claims_vs_chance")
'''),
md('''
Claims 1, 2, 4, 7 and 8 clear chance at the 5% level. Claim 3 is the null result for the steady signal, a finding in its own
right. The reopening speed (5 and 6) depends on the test, so it stays a tendency throughout. The p-values are not corrected
across the eight claims.

## 5. V4 · Do the results depend on our choices?

We vary each assumption of notebook 02 on the forehead mean: smoothing, filter order, the 0.8 fraction, the length of the
running window and the matching window.
'''),
code('''
sens = []
for sm in (.05, .1, .2):
    for order in (2, 4):
        _, d = paper_chain(MONT["AF3/AF4 mean"], smooth_s=sm, lp_order=order)
        sens.append([f"smoothing {sm} s, filter order {order}", score(rec, *detect(d, *paper_rule(d)))["F1"], nested_robust(rec, d)["F1"]])
for fr in (.3, .5):
    sens.append([f"published rule at {fr} x max", score(rec, *detect(D_AF, *paper_rule(D_AF, fr)))["F1"], np.nan])
for ws in (10, 40):
    sens.append([f"running window {ws} s", np.nan, nested_robust(rec, D_AF, win_s=ws)["F1"]])
for m in ((-.2, .6), (-.5, .9)):
    sens.append([f"matching window {m[0]} to {m[1]} s", score(rec, *detect(D_AF, *paper_rule(D_AF)), window=m)["F1"], nested_robust(rec, D_AF, window=m)["F1"]])
sens = save_table(pd.DataFrame(sens, columns=["choice", "published rule F1", "running threshold F1"]).set_index("choice"), "03_sensitivity")
fig, ax = plt.subplots(figsize=(9.5, 8))
hbars(ax, sens.index, sens["published rule F1"], color=PAPER, height=.38, offset=-.2, label="published rule")
hbars(ax, sens.index, sens["running threshold F1"], color=FORE, height=.38, offset=.2, label="running threshold")
ax.set(xlim=(0, .9), xlabel="F1 on the forehead mean (main setting: smoothing 0.1 s, order 2, window 20 s)")
ax.set_title("Sensitivity to the assumptions", pad=26)
ax.legend(loc="lower center", bbox_to_anchor=(.4, 1.0), ncols=2)
save_fig(fig, "03_sensitivity")
plt.show()
p28 = pd.DataFrame([edge_phases(AF, u, fracs=(.2, .8)) for u in n2["blink_peaks"]])
print(f"blink phases at 20 and 80% levels: reopening slower in {(p28['reopening (ms)'] > p28['closing (ms)']).sum()} of {len(p28)} blinks")
'''),
md('''
The running threshold stays between 0.62 and 0.76 under every variant, and the 0.8 rule between 0.31 and 0.37. Changing the
matching window changes nothing.

**One result calls for a caveat.** On clean data a lower fraction (0.5 × max) brings the published rule to 0.71, above our 0.67
at the same site and level with the final montage. The case for the running threshold therefore rests on its robustness to
artifacts (the stress test of notebook 02), not on clean-data F1.

## 6. V5 · Did tuning or overfitting inflate a score?

Two questions. First, how does F1 change with k, and does the held-out choice lose anything against hindsight? Second, how far
do training scores sit above held-out scores?
'''),
code('''
names = {"left temple": MONT["F7, left temple"], "above the eyes": MONT["AF3/AF4 mean"], "above the eyes, side reference": MONT["AF3/AF4 - T7/T8"]}
curve = pd.DataFrame({k: [score(rec, *detect(d, *robust_thresholds(d, q)))["F1"] for q in K_GRID] for k, d in ((k, paper_chain(v)[1]) for k, v in names.items())}, index=pd.Index(K_GRID, name="k"))
save_table(curve, "03_f1_by_k")
nested = {k: nested_robust(rec, paper_chain(v)[1])["F1"] for k, v in names.items()}
fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True, sharey=True)
for ax, (k, col) in zip(axes, zip(names, (PAPER, NEUTRAL, FORE))):
    ax.plot(range(len(K_GRID)), curve[k], "o-", color=col, ms=8)
    label_points(ax, range(len(K_GRID)), curve[k], "{:.2f}", fontweight="bold")
    ax.axhline(nested[k], color=INK, ls="--", lw=1)
    ax.set(ylabel="F1, all data", ylim=(0, .92), title=f"{k.capitalize()}, best in hindsight {curve[k].max():.2f} at k = {curve[k].idxmax()}, held-out choice {nested[k]:.2f} (dashed)")
axes[-1].set_xticks(range(len(K_GRID)), K_GRID)
axes[-1].set_xlabel("sensitivity k (robust SDs)")
save_fig(fig, "03_f1_by_k")
plt.show()
'''),
code('''
out, log = nested_robust(rec, D_FORTE, details=True)
log = save_table(pd.DataFrame(log), "03_train_vs_heldout", index=False)
display(log.round(2))
print(f"pooled held-out F1 = {out['F1']:.2f}; mean training F1 = {log['training F1'].mean():.2f}")
tW = np.arange(3 * FS, N, FS // 4)
ba_te, ba_tr = blocked_ba(window_features(X, tW), y[tW - 1], tW, N, with_train=True)
fig, axes = plt.subplots(2, 1, figsize=(9, 8.4), height_ratios=[1.6, 1])
xs = np.arange(len(log))
for off, c, col in [(-.2, "training F1", NEUTRAL), (.2, "held-out F1", FORE)]:
    axes[0].bar(xs + off, log[c], .38, color=col, label=c)
    label_points(axes[0], xs + off, log[c], "{:.2f}")
axes[0].set_xticks(xs, [f"block {b}\\nk = {k}\\n{h} of {n} found\\n{f} false" for b, k, h, n, f in zip(log.block, log.k, log.found, log.events, log["false alarms"])])
axes[0].set(ylabel="F1", ylim=(0, 1.2), title=f"FORTE by time block, pooled held-out F1 {out['F1']:.2f}")
axes[0].legend(loc="upper right", ncols=2)
hbars(axes[1], ["5-NN on samples, random split", "5-NN on samples, time blocks", "logistic regression, training blocks", "logistic regression, held-out blocks"],
      [n1["acc_random"], n1["acc_blocks"], ba_tr, ba_te], fmt="{:.3f}", color=[CLOSE, NEUTRAL, CLOSE, NEUTRAL])
axes[1].axvline(.5, color=INK, ls="--", lw=1)
axes[1].set(xlim=(0, 1.12), xlabel="accuracy (5-NN) and balanced accuracy (logistic regression)", title="Steady-signal classifiers overfit")
save_fig(fig, "03_overfitting")
plt.show()
save_table(pd.DataFrame({"score": {"logistic regression, training blocks": ba_tr, "logistic regression, held-out blocks": ba_te}}), "03_steady_state_overfitting")
'''),
md('''
**The detector.** Choosing k on held-out blocks gives the same F1 as choosing it with hindsight for the final montage, and the
same k in every block. One tuned number leaves little room to overfit. The held-out score still varies from block to block,
because each block holds only a few events.

**The steady-signal classifiers.** They score far better on their own training data than on held-out time, which is the
signature of overfitting and the reason notebook 01 reports blocked scores only.

The method itself (which changes to test, and the side reference) was developed on this one recording. Blocked scoring of k
does not remove that. Only new recordings can.

## 7. V6 · What this recording cannot show

| Claim | Level of evidence |
|---|---|
| AF3 and AF4 carry the largest, most consistent eye-event signal on the EPOC | verified in this recording |
| The camera labels trail the eyes by about 0.3 s, with more scatter around openings | verified in this recording |
| A running threshold keeps finding eye events when artifacts appear, and maximum-based rules do not | verified on real glitches and controlled artifacts |
| The published reopening time mixes closure length with reopening speed | verified in simulation on real noise |
| A forehead pair beats the paper's temple-to-jaw channel | inference, the jaw electrode is absent here |
| Temple sites suffer more muscle noise | not supported in this quiet recording |
| Reopening is slower than closing in this person | tendency |
| These changes improve drowsiness detection | hypothesis, no drowsiness in the data |

## 8. Discussion

**What the findings change.** The helmet reads drowsiness from blinks, so its value depends on finding each blink and timing it
right. Electrodes above the eyes give a larger and more consistent signal than the temples. A threshold tied to the
background keeps working when the helmet bumps or the radio drops a sample. Edge timing measures the reopening movement
separately from the time the lid stays closed.

**Why the timing matters.** The paper's central result is a 44-ms rise in reopening time. Under its definition that rise could
come from a longer closure, a slower lid, or the filter's response to either. A monitor that separates them would show which of
the two drowsiness produces.

**Limitations.**

- One person, 117 seconds, alert, seated, deliberate eye closures.
- Saline electrodes instead of dry ones, and no jaw site.
- Labels from video with a 0.3-s delay and some omissions.
- Our version of the published detector rests on details the paper leaves open.
- The blink-phase analysis uses nine blinks.
- The 4-Hz filter and the glitch rule are not causal yet.

**A study that would test the drowsiness claim.** The improved helmet with a motion sensor, at least 20 women and men with
ordinary hair, sleep restriction or long time on task, sleepiness ratings, reaction-time lapses and a high-frame-rate eye
camera as ground truth, and whole participants held out with thresholds fixed before scoring.

## 9. Conclusion

1. **Site.** Electrodes above the eyes, referenced to the side pads, give a closing step of 6.12 against 0.52 at the published
   left-temple site, and raise F1 from 0.55 to 0.71 with the same threshold.
2. **Threshold.** The running threshold finds 15 of 22 eye events on the forehead where the published rule finds 5, and keeps a
   recall of 0.65 or more after a single artifact of any tested size.
3. **Timing.** Edge timing separates closure length from reopening speed, which the published measure mixes.

Together they take detection on the same repaired data from 2 of 22 events (F1 0.15) to 15 of 22 with 5 false alarms (F1 0.71).
Whether this improves drowsiness detection is a hypothesis for the study above.
'''),
code('''
headline = {"published rule, left temple, raw file": f"{n2['before_hits']} of 22", "FORTE, held-out F1": out["F1"], "FORTE, found": out["hits"],
            "FORTE, false alarms": out["false alarms"], f"FORTE with k = {K}, F1": f1_obs, "null 95th percentile": p95, "p": p_det}
display(save_table(pd.DataFrame({"value": headline}), "03_headline"))
print(f"total run time: {time.time() - T0:.0f} s")
'''),
md('''
## References

- Barry RJ, Clarke AR, Johnstone SJ, Magee CA, Rushby JA (2007). EEG differences between eyes-closed and eyes-open resting conditions. *Clinical Neurophysiology* 118(12):2765-2773. https://doi.org/10.1016/j.clinph.2007.07.028
- Emotiv. EPOC user manual, technical specifications. https://emotiv.gitbook.io/epoc-user-manual/introduction-1/technical_specifications
- Kim YS, Baek HJ, Kim JS, Lee HB, Choi JM, Park KS (2009). Helmet-based physiological signal monitoring system. *European Journal of Applied Physiology* 105:365-372. https://doi.org/10.1007/s00421-008-0912-6
- Kong X, Wilson G (1998). A new EOG-based eyeblink detection algorithm. *Behavior Research Methods, Instruments, & Computers* 30:713-719. Cited by Kim et al. for the smoothing step, not consulted here.
- Roesler O (2013). EEG Eye State [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J
- Suzuki Y, Kiyosawa M, Ishiwata K, Oda K, Ishii K (2016). Cerebral functional response during eyelid opening/closing with Bell's phenomenon and volitional vertical eye movements in humans. *Tohoku Journal of Experimental Medicine* 240(2):141-146.
'''),
]
