"""Check that a local run reproduces the reference results.

Usage (from the project root, after tools/run_notebooks.py):
    python tools/validate_results.py

It verifies the dataset checksum and compares the key numbers in results/ with the reference run
(tolerance 0.005 unless stated). Exit code 0 = all checks passed.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA_SHA256 = "15996fffe9f5e9200bc36b08aaa28b1451f69e822363b2897744b4c8674ff185"


def load(name, **kw):
    path = RES / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"results/{name}.csv is missing; run the notebooks first")
    return pd.read_csv(path, **kw)


CHECKS = []


def check(label, value, expected, tol=0.005):
    ok = abs(float(value) - expected) <= tol
    CHECKS.append((ok, label, float(value), expected, tol))


def main():
    digest = hashlib.sha256((ROOT / "dataset" / "eeg-headset.csv").read_bytes()).hexdigest()
    CHECKS.append((digest == DATA_SHA256, "dataset SHA-256", digest[:16] + "...", DATA_SHA256[:16] + "...", 0))

    card = load("01_data_card", index_col=0)["value"]
    check("rows", card["rows (samples)"], 14980, 0)
    check("episodes", card["eye-state episodes"], 24, 0)
    check("transitions", card["transitions"], 23, 0)

    rep = load("02_replication_shuffled_10fold", index_col=0)["error, our replication"]
    check("KStar b=20 error, shuffled 10-fold (paper 3.2%)", rep["KStar b=20 (default)"], 0.0324, 0.002)
    check("KStar b=40 error, shuffled 10-fold (paper 2.7%)", rep["KStar b=40 (tuned)"], 0.0272, 0.002)

    ctrl = load("02_no_eeg_control", index_col=0)
    check("1-NN on sample index only, shuffled CV", ctrl.loc["sample index only (no EEG)", "shuffled 10-fold"], 0.999)
    check("1-NN on 14 channels, episode-blocked", ctrl.loc["14 EEG channels", "episode-blocked (section 5)"], 0.493)

    hon = load("02_honest_result", index_col=0)
    check("KStar b=40 honest accuracy", hon.loc["KStar b=40", "accuracy, honest"], 0.492)
    check("KStar b=40 honest BA", hon.loc["KStar b=40", "BA, honest"], 0.476)

    main_tab = load("03_main_result", index_col=0)
    f1 = {k.split(":")[0]: v for k, v in main_tab["F1"].items()}
    check("KStar baseline event F1", f1["KStar baseline"], 0.250)
    check("Step (frontal step detector) event F1", f1["Step"], 0.809)
    check("sLDA (shrinkage-LDA template) event F1", f1["sLDA"], 0.837)

    null = load("03_null_average_precision", index_col=0)
    check("Step average precision", null.loc["Step", "observed AP"], 0.830)
    check("sLDA average precision", null.loc["sLDA", "observed AP"], 0.798)
    check("Step null p", null.loc["Step", "p (one-sided)"], 0.005, 0.0001)
    check("sLDA null p", null.loc["sLDA", "p (one-sided)"], 0.005, 0.0001)

    st = load("03_state_decoding", index_col=[0, 1])["balanced accuracy"]
    check("sLDA + latch BA, leave-one-transition-out", st[("leave-one-transition-out", "sLDA + latch")], 0.865)
    check("sLDA + latch BA, episode pairs", st[("episode pairs (notebook 02 folds)", "sLDA + latch")], 0.748)

    stress = ["03_design_multiverse", "03_learning_curve_transitions", "03_equivalence_slda_step",
              "03_latch_initial_state", "03_perturbations"]
    present = all((RES / f"{n}.csv").exists() for n in stress)
    CHECKS.append((present, "stress-test tables of notebook 03 present", str(present), "True", 0))

    width = max(len(c[1]) for c in CHECKS)
    for ok, label, value, expected, tol in CHECKS:
        print(f"[{'PASS' if ok else 'FAIL'}] {label:<{width}}  got {value}  expected {expected}"
              + (f" (+-{tol})" if tol else ""))
    n_fail = sum(not c[0] for c in CHECKS)
    print(f"\n{len(CHECKS) - n_fail}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
