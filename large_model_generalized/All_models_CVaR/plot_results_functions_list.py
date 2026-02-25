import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os
# import random
# import pandas as pd

import matplotlib as mpl
mpl.rcParams['mathtext.fontset'] = 'dejavusans'
mpl.rcParams['mathtext.default'] = 'regular'

cur_wor_dir = os.path.dirname(os.path.abspath(__file__))
results_path = cur_wor_dir + '/results/TPEC/'
os.makedirs(results_path, exist_ok=True)





def plot_cost_HICSS():
    # plotting costs
    # Example cost lists (replace with your actual values)
    cost_static = [293000, 387500, 275000, 262500]
    cost_dynamic = [292500, 275000, 272500, 262500]

    # Time periods
    time_periods = ['T1', 'T2', 'T3', 'T4']

    # Plotting
    plt.figure(figsize=(3.5, 2.5))
    plt.plot(time_periods, cost_static, marker='o', label='SSED')
    plt.plot(time_periods, cost_dynamic, marker='o', label='SDED')

    plt.xlabel('Time Periods')
    plt.ylabel('Cost ($)')
    # plt.title('Comparison of Dispatch Costs Over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{results_path}/SSED_DDED_cost_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_generation_TPEC():


    time = np.arange(4)  # t0, t1, t2, t3

    # λ = 0 (risk-neutral)
    gen9_lambda_0 = [479.2, 363.7, 479.2, 594.7]

    # λ = 0.5 (risk-sensitive)
    gen9_lambda_05 = [707.4, 687.9, 803.4, 707.2]

    # λ = 1 (risk-averse)
    gen9_lambda_1 = [772.3, 716.2, 831.7, 737.4]

    # Bar width
    width = 0.25

    plt.figure(figsize=(3.5, 2.5))  # IEEE single-column size

    plt.bar(time - width, gen9_lambda_0, width=width, label=r'$\lambda = 0$')
    plt.bar(time, gen9_lambda_05, width=width, label=r'$\lambda = 0.5$')
    plt.bar(time + width, gen9_lambda_1, width=width, label=r'$\lambda = 1$')

    plt.xlabel('Time period', fontsize=11)
    plt.ylabel('Generation (MW)', fontsize=11)
    # plt.title(r'Generator 9 dispatch for $\alpha = 0.95$', fontsize=9)

    plt.xticks(time, ['T1', 'T2', 'T3', 'T4'], fontsize=10)
    plt.yticks(fontsize=10)

    plt.legend(fontsize=10, handlelength=1, handletextpad=0.2, bbox_to_anchor=(0.6, 0.55))
    plt.grid(axis = "y", linestyle='--', alpha=0.4)

    plt.tight_layout()

    # Optional save
    plt.savefig(f"{results_path}/gen9_dispatch_TPEC.png", dpi=600, bbox_inches="tight")

    plt.show()


def plot_CVaR_TPEC():
    # -----------------------------
    # Data
    # -----------------------------
    lambdas = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    # CVaR data for each alpha
    cvar_data = {
        0.95: [101908.0, 93188.2, 83483.3, 77958.5, 75644.7],
        0.90: [88005.4, 82493.9, 77022.2, 75811.9, 74481.7],
        0.80: [73812.4, 72867.7, 69758.3, 68233.9, 66857.9],
        0.70: [66791.7, 66404.7, 66033.8, 63780.7, 62913.6],
    }

    alphas = [0.95, 0.90, 0.80, 0.70]

    # -----------------------------
    # CVaR vs λ plot (IEEE single-column)
    # -----------------------------
    plt.figure(figsize=(3.5, 2.5))

    for alpha in alphas:
        plt.plot(
            lambdas,
            cvar_data[alpha],
            marker='o',
            linewidth=1.0,
            label=f'α = {alpha}'
        )

    plt.xlabel('λ', fontsize=11)
    plt.ylabel('CVaR ($)', fontsize=11)
    plt.xticks(lambdas, fontsize=10)
    plt.yticks(fontsize=10)

    # ---- Format y-axis ticks as 100k, 90k, etc. ----
    plt.gca().yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, pos: f'{int(x / 1000)}k')
    )

    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=10, ncol=2, handlelength=1, handletextpad=0.2)
    plt.tight_layout()

    plt.savefig(f"{results_path}/CVaR_lambda_TPEC.png", dpi=600, bbox_inches="tight")

    plt.show()




def plot_total_cost_TPEC():
    # -----------------------------
    # Data
    # -----------------------------
    lambdas = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    # CVaR data for each alpha
    cvar_data = {
        0.95: [434649, 447712.2, 458875.1, 468241.1, 476743.2],
        0.90: [434649, 444520.1, 453392.9, 461625.8, 469612.9],
        0.80: [434649,  441407.0, 447815.4,  453920.0, 459835.7],
        0.70: [434649,  439696.7, 444686.6, 449518.9,  454165.2],
    }

    alphas = [0.95, 0.90, 0.80, 0.70]

    # -----------------------------
    # CVaR vs λ plot (IEEE single-column)
    # -----------------------------
    plt.figure(figsize=(3.5, 2.5))

    for alpha in alphas:
        plt.plot(
            lambdas,
            cvar_data[alpha],
            marker='o',
            linewidth=1.0,
            label=f'α = {alpha}'
        )

    plt.xlabel('λ', fontsize=11)
    plt.ylabel('Objective Value ($)', fontsize=11)
    plt.xticks(lambdas, fontsize=10)
    plt.yticks(fontsize=10)

    # ---- Format y-axis ticks as 100k, 90k, etc. ----
    plt.gca().yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, pos: f'{int(x / 1000)}k')
    )

    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=10, ncol=2, handlelength=1, handletextpad=0.2)
    plt.tight_layout()

    plt.savefig(f"{results_path}/Objective_value_lambda_TPEC.png", dpi=600, bbox_inches="tight")

    plt.show()

# plot_generation_TPEC()
# plot_CVaR_TPEC()
plot_total_cost_TPEC()