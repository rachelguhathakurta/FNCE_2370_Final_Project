"""Run the whole study in order, stopping at the procedure gate if it fails.

    python run_all.py              # real data in data/raw (after step0_extract_wrds.py)
    python run_all.py --synthetic  # build synthetic planted-truth data and run everything on it
"""

import argparse
import os
import subprocess
import sys
import time

STEPS = ["step1_build_option_panel.py", "step2_build_characteristics.py", "step3_procedure_checks.py",
         "step4_test_hypotheses.py", "step5_communicate.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--from-step", type=int, default=1)
    a = ap.parse_args()
    env = dict(os.environ, RUN_TAG="synth" if a.synthetic else "real")
    if a.synthetic and a.from_step <= 1:
        subprocess.run([sys.executable, "step0_make_synthetic.py"], check=True, env=env)
    for i, step in enumerate(STEPS, start=1):
        if i < a.from_step:
            continue
        t0 = time.time()
        print(f"\n======== {step} ========", flush=True)
        r = subprocess.run([sys.executable, step], env=env)
        if r.returncode != 0:
            sys.exit(f"{step} failed (exit {r.returncode}). Fix and re-run with --from-step {i}.")
        print(f"-------- {step}: {time.time() - t0:.0f}s")
    if a.from_step <= len(STEPS):
        env_paper = dict(env, SAMPLE_MODE="paper")
        for step in STEPS[3:]:
            print(f"\n======== {step} (as-published sample) ========", flush=True)
            r = subprocess.run([sys.executable, step], env=env_paper)
            if r.returncode != 0:
                sys.exit(f"{step} (as-published) failed (exit {r.returncode}).")
        print("\n======== step6_figures.py ========", flush=True)
        r = subprocess.run([sys.executable, "step6_figures.py"], env=env)
        if r.returncode != 0:
            sys.exit(f"step6_figures.py failed (exit {r.returncode}). Re-run it alone: python step6_figures.py")
    tag = env["RUN_TAG"]
    print(f"\nSlide figures: output_{tag}/deck_figures (all_figures.pdf to browse)")
    print(f"\nAs-published comparison: output_{tag}_as_published/RESULTS.md")
    print(f"\nDone. Read output_{tag}/RESULTS.md; tables in output_{tag}/tables, figures in output_{tag}/figures.")


if __name__ == "__main__":
    main()
