"""Check that a local run reproduces the reference results.

Usage (from the project root, after tools/run_notebooks.py):
    python tools/validate_results.py

It verifies the dataset checksum and compares the key numbers in results/ with the reference run, which are also the
numbers in the paper and the slides. Exit code 0 = all checks passed.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA_SHA256 = "15996fffe9f5e9200bc36b08aaa28b1451f69e822363b2897744b4c8674ff185"
CHECKS = []


def load(name, **kw):
    path = RES / name
    if not path.exists():
        raise FileNotFoundError(f"results/{name} is missing; run tools/run_notebooks.py first")
    return json.loads(path.read_text(encoding="utf-8")) if name.endswith(".json") else pd.read_csv(path, **kw)


def check(label, value, expected, tol=0.005):
    CHECKS.append((abs(float(value) - expected) <= tol, label, float(value), expected, tol))


def main():
    digest = hashlib.sha256((ROOT / "dataset" / "eeg-headset.csv").read_bytes()).hexdigest()
    CHECKS.append((digest == DATA_SHA256, "dataset SHA-256", digest[:16] + "...", DATA_SHA256[:16] + "...", 0))

    # notebook 01
    c1 = load("01_carry.json")
    check("5-NN accuracy, random split", c1["acc_random"], 0.962)
    check("5-NN accuracy, time blocks", c1["acc_blocks"], 0.531)
    check("steady signal, balanced accuracy", c1["ba_state"], 0.521)
    check("distance from the eyes, Spearman rho", c1["rho"], -0.824)
    size = load("01_channel_event_size.csv", index_col=0)["median |z|"]
    check("event size at AF3", size["AF3"], 4.07)
    check("event size at AF4", size["AF4"], 4.04)
    edge = load("01_edge_timing.csv", index_col=0)
    check("label delay, closures (ms)", edge.loc["closures", "mean label delay (ms)"], 297.7, 0.5)
    check("label delay, openings (ms)", edge.loc["openings", "mean label delay (ms)"], 317.2, 0.5)

    # notebook 02
    sites = load("02_electrode_sites.csv", index_col=0)["closing step (z)"]
    check("closing step, left temple", sites["F7, left temple"], 0.52)
    check("closing step, forehead - side pads", sites["AF3/AF4 - T7/T8"], 6.12)
    grid = load("02_ablation.csv").set_index(["site", "rule"])
    pub, run = "published, 0.8 x max", "running threshold"
    for site, rule, hits, alarms, f1 in [
            ("left temple", pub, 2, 2, 0.154), ("left temple", run, 13, 12, 0.553),
            ("above the eyes", pub, 5, 0, 0.370), ("above the eyes", run, 15, 8, 0.667),
            ("above the eyes, side reference", pub, 4, 1, 0.296), ("above the eyes, side reference", run, 15, 5, 0.714)]:
        row = grid.loc[(site, rule)]
        check(f"found, {site}, {rule}", row["found"], hits, 0)
        check(f"false alarms, {site}, {rule}", row["false alarms"], alarms, 0)
        check(f"F1, {site}, {rule}", row["F1"], f1)
    stress = load("02_stress_test.csv").set_index(["artifact", "rule", "size"])["recall"]
    bump = "0.2-s movement bump"
    check("recall after a 5x movement bump, running threshold", stress[(bump, "running", 5)], 0.679)
    check("recall after a 5x movement bump, 0.8 x max", stress[(bump, "0.8 x max", 5)], 0.0)
    check("recall after a 5x movement bump, 0.5 x max", stress[(bump, "0.5 x max", 5)], 0.0)
    c2 = load("02_carry.json")
    check("published reopening, ms per ms of closure", c2["slope_published"], 0.477)
    check("edge reopening, ms per ms of closure", c2["slope_edge"], 0.034)

    # notebook 03
    top = load("03_bootstrap_top_two.csv", index_col=0).iloc[:, 0]
    check("AF4 among the two strongest (bootstrap)", top["AF4"], 0.967)
    check("AF3 among the two strongest (bootstrap)", top["AF3"], 0.872)
    head = load("03_headline.csv", index_col=0)["value"]
    check("FORTE, held-out F1", head["FORTE, held-out F1"], 0.714)
    check("FORTE with k = 8, F1", head["FORTE with k = 8, F1"], 0.642)
    check("null 95th percentile", head["null 95th percentile"], 0.226)
    check("p against shifted labels", head["p"], 0.001, 0.0001)

    width = max(len(c[1]) for c in CHECKS)
    for ok, label, value, expected, tol in CHECKS:
        shown = value if isinstance(value, str) else round(value, 4)
        print(f"[{'PASS' if ok else 'FAIL'}] {label:<{width}}  got {shown}  expected {expected}" + (f" (+-{tol})" if tol else ""))
    n_fail = sum(not c[0] for c in CHECKS)
    print(f"\n{len(CHECKS) - n_fail}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
