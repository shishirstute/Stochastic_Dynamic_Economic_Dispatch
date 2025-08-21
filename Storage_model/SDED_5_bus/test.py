import pickle
import pandas as pd
import matplotlib.pyplot as plt



def plot_cost_HICSS():

    font_size = 9
    label_size = 11
    # plotting costs


    # Example cost lists (replace with your actual values)
    # 20 % penetration
    cost_SSED = [293893, 387548, 275000, 262500]
    cost_SDED = [294361, 275271.5, 272500, 262500]
    tick_params = [[250000, 275000, 300000, 325000, 350000, 375000], ["250k", "275k", "300k", "325k", "350k", "375k"]]

    # 10 % penetration
    # cost_SSED = [293000, 387500, 275000, 262500]
    # cost_SDED = [292500, 275000, 272500, 262500]
    # tick_params = [[250000, 275000, 300000, 325000, 350000, 375000], ["250k", "275k", "300k", "325k", "350k", "375k"]]

    # Time periods
    time_periods = ['T1', 'T2', 'T3', 'T4']

    # Plotting
    fig, ax1 = plt.subplots(figsize=(3, 2.4))
    ax1.plot(time_periods, cost_SSED, marker='o', label='SSED', color='blue')
    ax1.plot(time_periods, cost_SDED, marker='o', label='SDED', color='orange')
    ax1.set_xlabel('Time periods', fontsize=font_size)
    ax1.set_ylabel('Cost ($)', fontsize=font_size)
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.set_yticks(tick_params[0], tick_params[1])
    ax1.tick_params(axis='both', labelsize=label_size)
    ax1.legend(fontsize=font_size)

    plt.tight_layout()
    plt.savefig("SSED_DDED_cost_comparison_2000_bus_20_percent_penetr.png", dpi=400, bbox_inches='tight')
    plt.show()


    # # Plotting
    # plt.figure(figsize=(3.5, 2.5))
    # plt.plot(time_periods, cost_static, marker='o', label='SSED')
    # plt.plot(time_periods, cost_dynamic, marker='o', label='SDED')
    #
    # plt.xlabel('Time Periods')
    # plt.ylabel('Cost ($)')
    # # plt.title('Comparison of Dispatch Costs Over Time')
    # plt.legend()
    # plt.grid(True, linestyle='--', alpha=0.4)
    # plt.tight_layout()
    # # plt.savefig(f"{results_path}/SSED_DDED_cost_comparison.png", dpi=300, bbox_inches='tight')
    # plt.show()

plot_cost_HICSS()
