#!/usr/bin/env python3
"""
compare.py — Run base.R, base.py, dense (Rust), and sparse (Rust) on each
test file in both abundance and presence-absence modes.  Compare outputs
against the R baseline and report timing.
"""

import os
import subprocess
import sys
import time
import pandas as pd
import numpy as np

MAX_DIFF = 10e-12

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
DATA_TEST_DIR = os.path.join(ROOT, "data", "test")
OUT_DIR = os.path.join(ROOT, "out")
RUST_DENSE = os.path.join(ROOT, "dist_simpson", "target", "release", "dense")
RUST_SPARSE = os.path.join(ROOT, "dist_simpson", "target", "release", "sparse")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Runners — each returns (success: bool, elapsed_seconds: float)
# ---------------------------------------------------------------------------

def run_r(file_in, file_out, presence_absence=False):
    cmd = ["Rscript", os.path.join(SCRIPTS_DIR, "base.R"), file_in, file_out]
    if presence_absence:
        cmd.append("--presence-absence")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=SCRIPTS_DIR)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"    [R ERROR] {result.stderr.strip()}", file=sys.stderr)
        return False, elapsed
    return True, elapsed


def run_py(file_in, file_out, presence_absence=False):
    cmd = [sys.executable, os.path.join(SCRIPTS_DIR, "base.py"), file_in, file_out]
    if presence_absence:
        cmd.append("--presence-absence")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=SCRIPTS_DIR)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"    [PY ERROR] {result.stderr.strip()}", file=sys.stderr)
        return False, elapsed
    return True, elapsed


def run_rust(binary, file_in, file_out, presence_absence=False):
    cmd = [binary, file_in, file_out]
    if presence_absence:
        cmd.append("--presence-absence")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"    [RUST ERROR] {result.stderr.strip()}", file=sys.stderr)
        return False, elapsed
    return True, elapsed

# ---------------------------------------------------------------------------
# Comparison helper
# ---------------------------------------------------------------------------

def load_and_normalise(path):
    df = pd.read_csv(path, sep="\t")
    swap = df["sample_1"] > df["sample_2"]
    df.loc[swap, ["sample_1", "sample_2"]] = df.loc[swap, ["sample_2", "sample_1"]].values
    return df.sort_values(["sample_1", "sample_2"]).reset_index(drop=True)


def compare_pair(ref_df, test_df):
    """Compare test_df against ref_df (R baseline). Returns dict of stats."""
    merged = pd.merge(ref_df, test_df, on=["sample_1", "sample_2"],
                      suffixes=("_ref", "_test"))
    n_ref = len(ref_df)
    n_test = len(test_df)
    n_common = len(merged)

    stats = {
        "rows_ref": n_ref,
        "rows_test": n_test,
        "matched": n_common,
        "only_ref": n_ref - n_common,
        "only_test": n_test - n_common,
    }

    if n_common == 0:
        stats.update(max_abs=None, mean_abs=None, median_abs=None, pearson=None, worst=[])
        return stats

    diff = (merged["distance_ref"] - merged["distance_test"]).abs()
    stats["max_abs"] = diff.max()
    stats["mean_abs"] = diff.mean()
    stats["median_abs"] = diff.median()
    stats["pearson"] = np.corrcoef(merged["distance_ref"], merged["distance_test"])[0, 1]

    worst = merged.assign(_d=diff).nlargest(3, "_d")
    stats["worst"] = [
        (row["sample_1"], row["sample_2"],
         row["distance_ref"], row["distance_test"], row["_d"])
        for _, row in worst.iterrows()
    ]
    return stats


def print_stats(name, elapsed, stats):
    print(f"    {name:16s}  time={elapsed:7.2f}s  rows={stats['rows_test']}", end="")
    if stats["max_abs"] is not None:
        passed = stats["max_abs"] <= MAX_DIFF
        status = "PASS" if passed else "FAIL"
        print(f"  max_diff={stats['max_abs']:.2e}  mean_diff={stats['mean_abs']:.2e}  "
              f"r={stats['pearson']:.10f}  [{status}]")
        if stats["worst"] and not passed:
            for s1, s2, vr, vt, d in stats["worst"]:
                print(f"      {s1} vs {s2}: ref={vr:.10f}  test={vt:.10f}  diff={d:.2e}")
    else:
        print("  (no common pairs)")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    test_files = sorted(f for f in os.listdir(DATA_TEST_DIR) if f.endswith(".tsv") or f.endswith(".parquet"))
    if not test_files:
        print("No test files found in data/test/")
        sys.exit(1)

    runners = [
        ("R",           lambda fi, fo, pa: run_r(fi, fo, pa)),
        ("Python",      lambda fi, fo, pa: run_py(fi, fo, pa)),
        ("Rust-dense",  lambda fi, fo, pa: run_rust(RUST_DENSE, fi, fo, pa)),
        ("Rust-sparse", lambda fi, fo, pa: run_rust(RUST_SPARSE, fi, fo, pa)),
    ]

    modes = [
        ("abundance",        False),
        ("presence-absence", True),
    ]

    print(f"Test files: {test_files}")
    print(f"Runners   : {[r[0] for r in runners]}")
    print(f"Modes     : {[m[0] for m in modes]}\n")

    for fname in test_files:
        stem = os.path.splitext(fname)[0]
        file_in = os.path.join(DATA_TEST_DIR, fname)

        print(f"{'='*70}")
        print(f"File: {fname}")

        for mode_name, pa_flag in modes:
            suffix = "pa" if pa_flag else "abund"
            print(f"\n  Mode: {mode_name}")

            # Run all runners, collect outputs & timings
            results = {}  # name -> (ok, elapsed, out_path)
            for rname, rfunc in runners:
                tag = rname.lower().replace("-", "_")
                out_path = os.path.join(OUT_DIR, f"{stem}_{suffix}_{tag}.tsv")
                ok, elapsed = rfunc(file_in, out_path, pa_flag)
                results[rname] = (ok, elapsed, out_path)

            # Load R baseline
            r_ok, r_elapsed, r_path = results["R"]
            if not r_ok:
                print("    R baseline FAILED — skipping comparisons.")
                continue

            r_df = load_and_normalise(r_path)
            print(f"    {'R (baseline)':16s}  time={r_elapsed:7.2f}s  rows={len(r_df)}")

            # Compare others against R
            for rname, _ in runners:
                if rname == "R":
                    continue
                ok, elapsed, path = results[rname]
                if not ok:
                    print(f"    {rname:16s}  FAILED")
                    continue
                test_df = load_and_normalise(path)
                stats = compare_pair(r_df, test_df)
                print_stats(rname, elapsed, stats)

    print(f"\n{'='*70}")
    print("Done.")


if __name__ == "__main__":
    main()
