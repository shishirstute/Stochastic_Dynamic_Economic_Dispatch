# SAA_driver_subprocess.py
import os
import subprocess
import numpy as np
from scipy.stats import t

def compute_CI(data, confidence_level=0.95):
    vals = np.array(data, dtype=float)
    n = len(vals)
    mean = vals.mean()
    s = vals.std(ddof=1)
    se = s / np.sqrt(n)

    alpha = 1 - confidence_level
    tcrit = t.ppf(1 - alpha / 2, df=n - 1)

    ci_low = mean - tcrit * se
    ci_high = mean + tcrit * se
    return mean, ci_low, ci_high

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)

    # ---- YOU CONTROL THIS LOOP ----
    # If you want exactly 20 SAA replications, use range(1, 21)
    # Your old code used range(1, 20) which gives 19 runs.
    start_rep = 1
    end_rep = 20   # inclusive
    # --------------------------------

    results = []

    python_exe = "python"  # uses the current environment's python if launched from that env

    for rep in range(start_rep, end_rep + 1):
        # Write whatever SAA_main.py reads (you were using temp.txt)
        with open(os.path.join(base, "temp.txt"), "w") as f:
            f.write(str(rep))

        # Run one EF solve in a fresh process
        out = subprocess.check_output(
            [python_exe, os.path.join(base, "test.py")],
            cwd=base,
            text=True
        )
        import re

        nums = re.findall(r"[-+]?\d*\.\d+|\d+", out)
        val = float(nums[-1])
        val = float(out.strip())
        print(f"Replication {rep}: objective = {val}")
        results.append(val)

    mean, lo, hi = compute_CI(results, confidence_level=0.95)

    print("\n==============================")
    print("SAA objective values:", results)
    print("n =", len(results))
    print("mean =", mean)
    print(f"95% CI = [{lo}, {hi}]")
    print("==============================")

if __name__ == "__main__":
    main()
