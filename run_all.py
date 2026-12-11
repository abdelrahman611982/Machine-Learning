"""Reproduce every number, table and figure of the paper with one command:  python run_all.py"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.makedirs("results", exist_ok=True)

import experiment
import make_report

t0 = time.time()
print("Step 1/2: running experiments (about 2-3 minutes on a laptop CPU)...")
experiment.run("results/raw_results.csv")
print("Step 2/2: building tables and figures...")
make_report.main()
print(f"Done in {time.time() - t0:.0f}s. See results/tables and results/figures.")
