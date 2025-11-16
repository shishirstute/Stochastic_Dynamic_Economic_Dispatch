
import matplotlib.pyplot as plt
from collections import defaultdict
import os
import time
import pickle

def plot_value_function(value_function_cost, save_dir="plots//temp",  show=True, pause_sec=0.5):
    """
    value_function_cost[(gen, time, decision)] = cost
    Creates/updates one figure per (gen, time).
    """
    # group data by (gen, time)
    grouped = defaultdict(list)
    for (g, t, d), v in value_function_cost.items():
        grouped[(g, t)].append((d, v))


    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for (g, t), pts in sorted(grouped.items()):
        pts.sort(key=lambda p: p[0])  # sort by decision
        xs = [d for d, _ in pts]
        ys = [v for _, v in pts]

        # use figure number based on (gen,time) so the same window is reused
        fig_num = 1000 + g*10 + t   # unique ID per (gen,time)
        fig = plt.figure(num=fig_num)
        # plt.clf()  # clear previous contents
        plt.plot(xs, ys)
        plt.xlabel("Decision")
        plt.ylabel("Value function cost")
        plt.title(f"Generator {g}, Time {t}")
        plt.grid(True)

        if save_dir:
            fname = os.path.join(save_dir, f"vfunc_g{g}_t{t}.png")
            try:
                fig.savefig(fname, bbox_inches="tight")
            except Exception:
                # fallback to plt.savefig if fig.savefig fails
                plt.savefig(fname, bbox_inches="tight")

        if show:
            try:
                plt.show(block=False)
                plt.pause(pause_sec)
            except Exception:
                # if showing fails, give a short delay so saving can complete
                time.sleep(pause_sec)

        plt.close(fig)

    # plt.pause(0.001)  # refresh plots

def load_and_average_value_functions(seed_start=1, seed_end=18, file_template="vfa_value_function_cost_seed_{seed}.pkl"):
    """
    Read pickle files `vfa_value_function_cost_seed_{seed}.pkl` for seeds in the
    given range, average values per key (averaging over seeds where the key appears),
    and return a dict mapping key -> averaged float.
    """
    sums = defaultdict(float)
    counts = defaultdict(int)

    for seed in range(seed_start, seed_end + 1):
        path = file_template.format(seed=seed)
        with open(path, "rb") as f:
            data = pickle.load(f)
        for k, v in data.items():
            sums[k] += float(v)
            counts[k] += 1

    averaged = {k: sums[k] / counts[k] for k in sums if counts[k] > 0}
    return averaged


# for loading specific seed vfa cost function
# with open("vfa_value_function_cost_seed_3.pkl", "rb") as f:
#     value_function_cost = pickle.load(f)

#
# value_function_cost = load_and_average_value_functions(seed_start=1, seed_end=17, file_template="vfa_results/vfa_value_function_cost_seed_{seed}.pkl")
# value_function_slope = load_and_average_value_functions(seed_start=1, seed_end=17, file_template="vfa_results/vfa_value_function_slope_seed_{seed}.pkl")
# with open(f"vfa_results/vfa_value_function_cost_averaged.pkl", "wb") as f:
#     pickle.dump(value_function_cost, f)
#
# with open(f"vfa_results/vfa_value_function_slope_averaged.pkl", "wb") as f:
#     pickle.dump(value_function_slope, f)
# plot_value_function(value_function_cost)