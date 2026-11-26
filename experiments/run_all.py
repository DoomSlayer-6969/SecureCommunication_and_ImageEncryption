"""Regenerate every table and figure in results/, then REPORT.md.

    python -m experiments.run_all            # full run (~30 min on 16 cores)
    python -m experiments.run_all --report   # only rebuild REPORT.md from the existing tables

Each step runs in its own interpreter (the experiments use process pools). The LLE table (Stage 1) is produced
by its slow test, so that test is run as one step. Image key signals are recomputed (--fresh), not read from cache.
"""
import argparse
import subprocess
import sys
import time

from belsync.config import ROOT

STEPS = (
    ("lle table (Stage 1)", ["-m", "pytest", "-q", "-m", "slow", "tests/test_stage01_systems.py", "-k", "lle"]),
    ("e0_attractors", ["-m", "experiments.e0_attractors"]),
    ("e0_bases", ["-m", "experiments.e0_bases"]),
    ("e1_calibrate", ["-m", "experiments.e1_calibrate"]),
    ("e1_sync_compare", ["-m", "experiments.e1_sync_compare"]),
    ("e2_fair_sweep", ["-m", "experiments.e2_fair_sweep"]),
    ("e3_secure_comm", ["-m", "experiments.e3_secure_comm"]),
    ("e4_encrypted_comm", ["-m", "experiments.e4_encrypted_comm"]),
    ("e5_image_security", ["-m", "experiments.e5_image_security", "--fresh"]),
)
REPORT_STEP = ("make_report", ["-m", "experiments.make_report"])


def run(steps):
    for name, args in steps:
        t0 = time.perf_counter()
        print(f"==> {name}", flush=True)
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        print(f"    done in {time.perf_counter() - t0:.0f} s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only rebuild REPORT.md")
    args = ap.parse_args(argv)
    run(((REPORT_STEP,) if args.report else (*STEPS, REPORT_STEP)))


if __name__ == "__main__":
    main()
