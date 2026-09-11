"""
Master experiment runner: executes all 7 experiments and collects results.
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exp.run_exp1 import run_exp1
from exp.run_exp2 import run_exp2
from exp.run_exp3 import run_exp3
from exp.run_exp4 import run_exp4
from exp.run_exp5 import run_exp5
from exp.run_exp6 import run_exp6
from exp.run_exp7 import run_exp7


def main() -> None:
    os.makedirs("results", exist_ok=True)

    experiments = [
        ("Exp 1: Coarse-Signal Wedge Identity", run_exp1),
        ("Exp 2: Single-Period Kyle Model", run_exp2),
        ("Exp 3: Glosten-Milgrom Privacy Channel", run_exp3),
        ("Exp 4: Continuous-Time Kyle-Back", run_exp4),
        ("Exp 5: Fee Break-Even and Deadweight Loss", run_exp5),
        ("Exp 6: Endogenous Privacy Choice", run_exp6),
        ("Exp 7: Appendix Tables and Plots", run_exp7),
    ]

    statuses = []
    for name, fn in experiments:
        print(f"\n{'='*70}")
        print(f"RUNNING: {name}")
        print(f"{'='*70}")
        t0 = time.time()
        try:
            fn()
            elapsed = time.time() - t0
            status = f"PASS ({elapsed:.1f}s)"
            print(f"\n>>> {name}: {status}")
        except Exception as e:
            elapsed = time.time() - t0
            status = f"FAIL ({elapsed:.1f}s): {e}"
            print(f"\n>>> {name}: {status}")
            import traceback
            traceback.print_exc()
        statuses.append((name, status))

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    for name, status in statuses:
        print(f"  {name}: {status}")

    n_pass = sum(1 for _, s in statuses if s.startswith("PASS"))
    print(f"\n{n_pass}/{len(statuses)} experiments completed successfully.")


if __name__ == "__main__":
    main()
