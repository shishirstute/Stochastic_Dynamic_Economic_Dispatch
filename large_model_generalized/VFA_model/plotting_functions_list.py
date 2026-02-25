import matplotlib.pyplot as plt
from collections import defaultdict
import os
import time
import pickle
import numpy as np

from post_results_functions_list import *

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


def plot_averaging_obj_value_seeds(from_seed = None, to_seed = None,file_template = None, save_average_file_flag = False, save_average_file_template = None, data_to_plot = None,  semilogy_flag = False, show_plot = False):
    '''' loads expected value/objective value with respect to iteration for each seed and average them and then plot
    if data to plot is passed, then it will just plot data if it is not None'
    returns averaged value'''

    if data_to_plot is None:
        all_values = []
        for seed in range(from_seed, to_seed):
            path = file_template.format(seed=seed)
            with open(path, "rb") as f:
                values = pickle.load(f)   # this should be a list,
                if values[0] == 0:
                    values = values[1:]  # remove first element if it is zero which occurs in simulated cost.
            all_values.append(values)
        # average values across seeds
        # shape: (num_seeds, num_iterations)
        arr = np.array(all_values)
        avg_values = np.mean(arr, axis=0)
    else:
        # directly use passed data to plot
        avg_values = data_to_plot
    # plot
    if show_plot == True:
        iterations = range(1, len(avg_values) + 1)
        plt.figure()
        if semilogy_flag == True:
            plt.semilogy(iterations, avg_values)
        else:
            plt.plot(iterations, avg_values)
        plt.xlabel("Iteration")
        plt.ylabel("Averaged Objective Value")
        plt.title("Averaged Objective Value vs Iterations")
        plt.show()
    if save_average_file_flag:
        with open(save_average_file_template , "wb") as f:
            pickle.dump(avg_values, f)

    return avg_values



def learned_function_plot(vfa_function_cost_collections,bus_index_list, decision_space_set, iteration_list):
    ''' plots cost of function with respect to iteration '''
    for bus in bus_index_list:
        fig, ax = plt.subplots()
        for iteration in iteration_list:
            x = [int(_) for _ in decision_space_set]
            y = [vfa_function_cost_collections[bus,_][iteration] for _ in decision_space_set]
            ax.plot(x,y,color = 'red', alpha = 1/len(iteration_list)*(iteration+1))
        ax.set_title(f'bus {bus}')
        plt.show()



def plot_value_function_iterations(value_function_cost_iters, num_iterations=5, iterations=None,
                                   save_dir="plots//temp_iterations", show=True, pause_sec=0.5,
                                   cmap_name='viridis', gen_index_list=None, time_index_list=None,
                                   filter_fn=None, gen_resolutions = None):
    """
    Plot value function cost across multiple iterations on the same axes.

    Parameters
    - value_function_cost_iters: dict where keys are (gen, time, decision) and
      values are a list/sequence of cost values indexed by iteration (0-based).
      It also accepts scalar values and will treat them as length-1 lists.
    - num_iterations: default number of earliest iterations to plot (used when
      `iterations` is None).
    - iterations: explicit list of iteration indices to plot (overrides
      num_iterations).
    - gen_index_list: optional list (or single int) of generator indices to plot; if None, plot all.
    - time_index_list: optional list (or single int) of time indices to plot; if None, plot all.
    - filter_fn: optional callable taking (g,t) and returning True/False; applied after gen/time filters.
    - save_dir, show, pause_sec, cmap_name: plotting/saving options.

    Behavior: for each (gen, time) a single figure is created where the value
    function (cost vs decision) is drawn for each requested iteration. Colors
    are taken from a colormap and alpha decreases for earlier iterations so
    later iterations appear more prominent.
    """
    # normalize inputs and build grouped structure keyed by (gen,time)
    grouped = defaultdict(list)
    max_iters = 0
    for (g, t, d), v in value_function_cost_iters.items():
        # ensure v is indexable sequence
        if hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
            length = len(v)
        else:
            # scalar -> treat as single iteration
            v = [v]
            length = 1
        grouped[(g, t)].append((d, v))
        if length > max_iters:
            max_iters = length

    if iterations is None:
        iterations = list(range(min(num_iterations, max_iters)))
    else:
        # filter only available iterations (>=0)
        iterations = [i for i in iterations if 0 <= i < max_iters]
    if not iterations:
        raise ValueError("No valid iterations to plot (check num_iterations/iterations and data length).")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    # prepare colormap
    try:
        cmap = plt.get_cmap(cmap_name)
    except Exception:
        cmap = plt.get_cmap('viridis')

    n_iter = len(iterations)
    saved_files = []

    for (g, t), pts in sorted(grouped.items()):
        # Apply generator/time filtering if requested
        if gen_index_list is not None:
            if isinstance(gen_index_list, (list, tuple, set)):
                if g not in gen_index_list:
                    continue
            else:
                if g != gen_index_list:
                    continue
        if time_index_list is not None:
            if isinstance(time_index_list, (list, tuple, set)):
                if t not in time_index_list:
                    continue
            else:
                if t != time_index_list:
                    continue
        if filter_fn is not None:
            try:
                if not filter_fn(g, t):
                    continue
            except Exception:
                # if filter function errors, skip this pair
                continue

        # sort by the decision coordinate (third element)
        # decisions may be numeric or string; normalize to number for sorting and x-axis
        def _to_number(x):
            try:
                # prefer integer when possible for nicer x-axis ticks
                xi = int(x)
                return xi
            except Exception:
                try:
                    return float(x)
                except Exception:
                    return x  # fallback: leave as-is (string)

        pts.sort(key=lambda p: _to_number(p[0]))  # sort by decision
        xs = [_to_number(d) for d, _ in pts]

        fig_num = 2000 + g*10 + t  # different base number to avoid colliding with single-iteration plots
        fig, ax = plt.subplots(num=fig_num, layout='constrained', dpi=300)

        # choose a single base color for this (g,t) pair; keep same hue while varying alpha
        # derive an index from (g,t) so different (g,t) pairs get different base colors
        try:
            color_idx = ((g * 31 + t * 17) % 100) / 100.0
        except Exception:
            color_idx = 0.5
        base_color = cmap(color_idx)

        # Plot each requested iteration. Use same base_color but change alpha so later iterations
        # appear more prominent.
        for idx, it in enumerate(iterations):
            ys = []
            for _, vlist in pts:
                try:
                    ys.append(float(vlist[it]))
                except Exception:
                    # if index missing, append nan so plotting maintains alignment
                    ys.append(float('nan'))

            # alpha: earlier iterations lighter; scale so last iteration has alpha=1.0
            alpha = (idx + 1) / n_iter
            # use same base_color but with varying alpha; if base_color is RGBA, replace alpha
            try:
                r, gcol, b, _ = base_color
                plot_color = (r, gcol, b, alpha)
            except Exception:
                plot_color = base_color
            xs_scaled = [_*gen_resolutions[g] for _ in xs]  # scale by generator resolution if provided
            ax.plot(xs_scaled[:-3], ys[:-3], color=plot_color, alpha=alpha, label=f'iter {it}')

        ax.set_xlabel("Decision", fontsize=7,  labelpad = 0)
        ax.set_ylabel("Value function cost", fontsize=7,  labelpad = 0)
        ax.set_title(f"Generator {g}, Time {t})")
        ax.grid(True)
        # ax.legend()

        if save_dir:
            fname = os.path.join(save_dir, f"vfunc_iters_g{g}_t{t}.png")
            try:
                fig.savefig(fname, bbox_inches="tight")
            except Exception:
                plt.savefig(fname, bbox_inches="tight")
            saved_files.append(os.path.abspath(fname))

        if show:
            try:
                plt.show(block=False)
                plt.pause(pause_sec)
            except Exception:
                time.sleep(pause_sec)

        plt.close(fig)

    return saved_files




def plot_quality_approximation(vfa_actual_expected_cost_list_dict = None, seed_number = None,\
                                               plot_dir = None, save_plot_flag = False, actual_value = None):
    ''' this function plots the quality of function approximation indirectly, note that actual value from extended method is reqired
    so done only for 123 bus with 100 scenarios to show how much error is there'''

    plots_dir = plot_dir + "/post_plots"
    os.makedirs(plots_dir, exist_ok=True)

    # iterations = list(range(len(vfa_actual_expected_cost_list)))
    iterations = list(range(150))
    fig, ax = plt.subplots(figsize=(3.5/2, 2.5/2), layout='constrained', dpi=300) #   "step rule 2": r'$\alpha = \frac{1}{k}$',
    alpha_labels = {
        "step rule 1": r'$\alpha = \frac{20}{40+k}$',
        "step rule 2": r'$\alpha = \min\left(0.5,\frac{20}{k}\right)$',
        "step rule 3": r'$\alpha = 0.5$'
    }
    for step_size, vfa_actual_expected_cost_list in vfa_actual_expected_cost_list_dict.items():
        quality = 100 - 100*abs(actual_value - vfa_actual_expected_cost_list[:len(iterations)])/actual_value
        ax.plot(iterations, quality, marker='o', \
                linewidth='1', markersize=0, label=alpha_labels[step_size])

    ax.set_xlabel("# Iteration", fontsize=7,  labelpad = 0) # 10, 8
    ax.set_ylabel(" % Quality", fontsize=7,  labelpad = 0) # 10, 8
    ax.tick_params(axis='both', labelsize=6) # 8
    ax.set_yticks([95,97,99])
    ax.grid(visible=True, linestyle='--', \
            linewidth=0.5, alpha=0.7)
    ax.legend(loc="best", fontsize=7, handletextpad=0.4,
              borderpad=0.3,labelspacing=0.2,columnspacing=0.5, handlelength=0.6) # 8
    # if seed_number != None:
    #     ax.set_title(f"seed number - {seed_number}", fontsize=12) # 12

    if save_plot_flag == True:
        figurename = f"vfa_quality_approximation_seed_{seed_number}"
        plt.savefig(f"{plots_dir}/{figurename}.png", dpi=300, bbox_inches="tight")

    # figurename = "expected_function_voltage_123_avg_seed_plots_different_step_size"
    # plt.savefig(f"figures\\{figurename}.jpg", dpi = 300, bbox_inches = "tight")
    plt.show()




def plot_convergence_all_alphas(vfa_tolerance_values_list_dict = None, seed_number = None,\
                                               plot_dir = None, save_plot_flag = False,):
    ''' this function plots the quality of function approximation indirectly, note that actual value from extended method is reqired
    so done only for 123 bus with 100 scenarios to show how much error is there'''

    plots_dir = plot_dir + "/post_plots"
    os.makedirs(plots_dir, exist_ok=True)

    # iterations = list(range(len(vfa_actual_expected_cost_list)))
    iterations = list(range(148))
    fig, ax = plt.subplots(figsize=(3.5/2, 2.5/2), layout='constrained', dpi=300) #  "step rule 2": r'$\alpha = \frac{1}{k}$',
    alpha_labels = {
        "step rule 1": r'$\alpha = \frac{20}{40+k}$',
        "step rule 2": r'$\alpha = \min\left(1,\frac{20}{k}\right)$',
        "step rule 3": r'$\alpha = 0.5$'
    }
    for step_size, convergence_values_list in vfa_tolerance_values_list_dict .items():
        ax.semilogy(iterations, convergence_values_list[:len(iterations)], marker='o', \
                linewidth='1', markersize=0, label=alpha_labels[step_size])

    ax.set_xlabel("# Iteration", fontsize=7, labelpad = 0) # 10, 8, 7
    ax.set_ylabel(" Metric", fontsize=7, labelpad = 0) # 10, 8, 7
    ax.tick_params(axis='both', labelsize=6) # 8, 6
    # ax.set_yticks([95,97,99])
    ax.margins(x=0.01)
    ax.grid(visible=True, linestyle='--', \
            linewidth=0.5, alpha=0.7)
    ax.legend(loc="best", fontsize=7, borderpad=0.3,labelspacing=0.2,
              columnspacing=0.5, handlelength=0.6, handletextpad=0.4) # 8, was 6, 5
    # if seed_number != None:
    #     ax.set_title(f"seed number - {seed_number}", fontsize=12) # 12

    if save_plot_flag == True:
        figurename = f"simu_convergence_plot_averaged"
        plt.savefig(f"{plots_dir}/{figurename}.png", dpi=300, bbox_inches="tight")

    # figurename = "expected_function_voltage_123_avg_seed_plots_different_step_size"
    # plt.savefig(f"figures\\{figurename}.jpg", dpi = 300, bbox_inches = "tight")
    plt.show()


def plot_vf_grid(value_function_cost_iters,
                 gens, times,
                 iterations,
                 decision_scale=None,
                 save_path=None,
                 dpi=600,
                 show=True):
    """
    Grid plot: rows=gens, cols=times.
    Earlier iterations: progressively darker pink. Last iteration: red.
    """
    nrows, ncols = len(gens), len(times)

    fig_w = 7.16  # IEEE double-column width (inches)
    fig_h = max(2.5, 1.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=dpi)

    # ---- FIX: make axes ALWAYS a 2D numpy array with shape (nrows, ncols)
    axes = np.array(axes)
    if nrows == 1 and ncols == 1:
        axes = axes.reshape(1, 1)
    elif nrows == 1:
        axes = axes.reshape(1, ncols)
    elif ncols == 1:
        axes = axes.reshape(nrows, 1)

    for r, g in enumerate(gens):
        for c, t in enumerate(times):
            ax = axes[r, c]

            # collect points for this (g,t): (decision, vlist)
            pts = []
            for (gg, tt, d), vlist in value_function_cost_iters.items():
                if gg == g and tt == t:
                    pts.append((float(d), vlist))

            if not pts:
                ax.set_title(f"$i={g},\\ t={t}$", fontsize=8, pad=2)
                ax.axis("off")
                continue

            pts.sort(key=lambda x: x[0])
            xs = [d for d, _ in pts]

            # optional decision scaling
            if decision_scale is not None and g in decision_scale:
                xs = [x * decision_scale[g] for x in xs]

            n_it = len(iterations)

            for k, it in enumerate(iterations):
                ys = []
                for _, vlist in pts:
                    ys.append(vlist[it] if it < len(vlist) else float("nan"))

                # progress from light pink -> dark pink -> red
                frac = k / (n_it - 1) if n_it > 1 else 1.0

                if k < n_it - 1:
                    # interpolate from light pink (1,0.85,0.85) toward red (1,0,0)
                    rcol = 1.0
                    gcol = 0.85 * (1 - frac)
                    bcol = 0.85 * (1 - frac)
                    color = (rcol, gcol, bcol)
                    lw = 1
                else:
                    color = "black" #"(0.85, 0.0, 0.0)  # strong red
                    lw = 1.2

                ax.plot(xs, ys, color=color, linewidth=lw)

            ax.set_title(f"$g={g+1},\\ t={t+1}$", fontsize=8, pad=2)
            ax.grid(True, linewidth=0.3, alpha=0.5)
            ax.tick_params(axis='both', labelsize=7, pad=1)

            # label only outer axes
            # if r == nrows - 1:
            #     ax.set_xlabel("Decision", fontsize=8, labelpad=1)
            # else:
            #     ax.set_xlabel("")
            # if c == 0:
            #     ax.set_ylabel("Cost", fontsize=8, labelpad=1)
            # else:
            #     ax.set_ylabel("")

    plt.tight_layout(pad=0.3)

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)

    if show:
        plt.show()

    return fig, axes


## added to plot different int in one plot to check quality of approximation on 2/2/2026

def load_avg_actual_cost_for_ints(current_working_dir,
                                  test_case_name,
                                  scenario_number,
                                  starting_time_index,
                                  step_size_rule_dict,
                                  int_list=(3, 5, 10),
                                  seed_start=1,
                                  seed_end=20):
    """
    Loads actual objective values for multiple int values,
    averages across seeds, and returns:

    avg_cost_by_int[int_k] = averaged_values (np.array)
    plot_dir_base          = directory used for saving plots
    """

    avg_cost_by_int = {}
    plot_dir_base = None

    for int_k in int_list:
        for step_rule_name in step_size_rule_dict.keys():

            results_dir = (
                    current_working_dir
                    + f"\\..\\vfa_results\\{test_case_name}"
                    + f"\\scenario_{scenario_number}"
                    + f"\\Ts_{starting_time_index}"
                    + f"\\int_{int_k}"
                    + f"\\{step_size_rule_dict[step_rule_name]}\\"
            )

            if plot_dir_base is None:
                plot_dir_base = results_dir.split("\\alpha_")[0]

            file_template = results_dir + "/vfa_actual_obj_cost_collections_seed_{seed}.pkl"

            all_values = []
            for seed in range(seed_start, seed_end + 1):
                path = file_template.format(seed=seed)
                with open(path, "rb") as f:
                    values = pickle.load(f)

                # remove first element if zero (simulated-cost artifact)
                if isinstance(values, list) and len(values) > 0 and values[0] == 0:
                    values = values[1:]

                all_values.append(values)

            arr = np.array(all_values, dtype=float)
            avg_values = np.mean(arr, axis=0)

            avg_cost_by_int[int_k] = avg_values

    return avg_cost_by_int, plot_dir_base


def plot_quality_int_comparison(avg_cost_by_int,
                                actual_value,
                                iterations_to_plot=150,
                                save_plot_flag=False,
                                plot_dir=None,
                                filename="quality_int_3_5_10.png"):
    """
    Single IEEE-style plot:
    % Quality vs Iteration
    Legend: int = 3, int = 5, int = 10
    """

    if plot_dir is not None:
        plots_dir = os.path.join(plot_dir, "post_plots")
        os.makedirs(plots_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.5 / 2, 2.5 / 2),
                           layout='constrained', dpi=300)

    iterations = np.arange(iterations_to_plot)

    for int_k, avg_values in avg_cost_by_int.items():
        L = min(len(avg_values), iterations_to_plot)
        vals = np.array(avg_values[:L], dtype=float)
        it = iterations[:L]

        quality = 100 - 100 * np.abs(actual_value - vals) / actual_value

        ax.plot(it, quality,
                linewidth=1.2,
                label=f"int = {int_k}")

    ax.set_xlabel("# Iteration", fontsize=7, labelpad=0)
    ax.set_ylabel("% Quality", fontsize=7, labelpad=0)
    ax.tick_params(axis='both', labelsize=6)

    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    ax.legend(loc="best",
              fontsize=6,
              handlelength=0.5,
              borderpad=0.3,
              labelspacing=0.1,
              ncol=2)

    # Optional: tight IEEE-style y-range
    # ax.set_yticks([95, 97, 99])

    if save_plot_flag and plot_dir is not None:
        save_path = os.path.join(plots_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()


def plot_iteration_time(time_list, dpi=300, save_path=None, show=True, description = None):
    """
    Plot time per iteration and cumulative time.

    Parameters
    ----------
    time_list : list or array
        Time taken in each iteration
    dpi : int
        Figure resolution
    save_path : str or None
        If provided, saves figure to this path
    show : bool
        Whether to display the figure
    """

    time_array = np.array(time_list)
    iterations = np.arange(1, len(time_array) + 1)
    cumulative_time = np.cumsum(time_array)

    fig, ax1 = plt.subplots(figsize=(8, 6), dpi=dpi)

    # ---- Primary axis: time per iteration ----
    ax1.plot(iterations, time_array, marker='o', linestyle='-')
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Time per Iteration (sec)")
    ax1.grid(True)

    # ---- Secondary axis: cumulative time ----
    ax2 = ax1.twinx()
    ax2.plot(iterations, cumulative_time, linestyle='--')
    ax2.set_ylabel("Cumulative Time (sec)")

    fig.tight_layout()

    if description is not None:
        plt.title(description, fontsize=10)


    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)
