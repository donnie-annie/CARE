"""Serial runner for multi-seed baseline training, evaluation, and efficiency profiling."""
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable


def run_step(title: str, cmd: list):
    print(f"\n{'='*72}\n[MASTER] START: {title}\nCMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=REPO)
    elapsed_min = (time.perf_counter() - t0) / 60.0
    if res.returncode != 0:
        print(f"[MASTER] FAILED ({res.returncode}): {title} after {elapsed_min:.1f} min", flush=True)
        sys.exit(res.returncode)
    print(f"[MASTER] DONE: {title} in {elapsed_min:.1f} min", flush=True)


def main():
    # Step 1: FlagVNE-Adapted (3 independent training seeds, resumable)
    run_step(
        "Phase 2: FlagVNE-Adapted (3 train seeds x 50 ep + 90 formal evals)",
        [PYTHON, os.path.join(REPO, "scripts", "run_phase2_flagvne.py"), "--train-seeds", "0", "20261", "20262", "--epochs", "50"],
    )
    # Step 2: EFA-VNE (B2) & PPO-DualGAT-Matched (B1) (3 independent training seeds, resumable)
    run_step(
        "Phase 4: EFA-VNE (B2) & PPO-DualGAT-Matched (B1) (3 train seeds x 50 ep + 180 formal evals)",
        [PYTHON, os.path.join(REPO, "scripts", "run_phase4_multiseed.py"), "--models", "b2", "b1", "--train-seeds", "0", "20261", "20262", "--epochs", "50"],
    )
    # Step 3: Phase 5 Computational Efficiency & 7-Part Latency Breakdown
    run_step(
        "Phase 5: Computational Efficiency & 7-Part Online Latency Breakdown",
        [PYTHON, os.path.join(REPO, "scripts", "run_phase5_efficiency.py")],
    )
    print("\n[MASTER] ALL P0 GPU BASELINE PHASES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
