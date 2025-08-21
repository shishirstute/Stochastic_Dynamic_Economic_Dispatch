import matplotlib.pyplot as plt
import numpy as np
import os
import random
import pandas as pd

cur_wor_dir = os.path.dirname(os.path.abspath(__file__))
results_path = cur_wor_dir + '/../results/Texas_2000_bus/scenario_50/'

def generation_reserves_plot_stack():
    # Create generator list and time periods
    generators = ['G1', 'G2', 'G3', 'G4']
    time_periods = [f'T{i+1}' for i in range(8)]

    ## generation for SED and DED
    # static = {"T1": {"G1": 0,     "G2": 143.6, "G3": 345.0, "G4": 0},
    # "T2": {"G1": 12,    "G2": 170.0, "G3": 423.0, "G4": 30.6},
    # "T3": {"G1": 0,     "G2": 119.0, "G3": 345.0, "G4": 0},
    # "T4": {"G1": 0,     "G2": 147.6, "G3": 310.5, "G4": 0},
    # "T5": {"G1": 0,     "G2": 146.5, "G3": 314.7, "G4": 0},
    # "T6": {"G1": 12,    "G2": 170.0, "G3": 392.6, "G4": 9.1},
    # "T7": {"G1": 0,     "G2": 119.0, "G3": 314.6, "G4": 0},
    # "T8": {"G1": 0,     "G2": 145.6, "G3": 361.5, "G4": 0}}
    #
    # dynamic ={"T1": {"G1": 24,   "G2": 119.6, "G3": 345.0, "G4": 0},
    # "T2": {"G1": 36,   "G2": 170.0, "G3": 372.3, "G4": 57.3},
    # "T3": {"G1": 24,   "G2": 121.4, "G3": 294.3, "G4": 0},
    # "T4": {"G1": 12,   "G2": 135.5, "G3": 310.5, "G4": 0},
    # "T5": {"G1": 0,    "G2": 146.5, "G3": 314.7, "G4": 0},
    # "T6": {"G1": 12,   "G2": 133.6, "G3": 346.6, "G4": 91.3},
    # "T7": {"G1": 0,    "G2": 82.6,  "G3": 268.6, "G4": 0},
    # "T8": {"G1": 12,   "G2": 133.6, "G3": 346.6, "G4": 14.7}}

    #reserves for SED and DED
#     static = {"T1": {"G1": 40,   "G2": 26.3, "G3": 0,    "G4": 0},
#     "T2": {"G1": 28,   "G2": 0,    "G3": 55.4, "G4": 0},
#     "T3": {"G1": 40,   "G2": 24.5, "G3": 0,    "G4": 0},
#     "T4": {"G1": 40,   "G2": 22.4, "G3": 0,    "G4": 0},
#     "T5": {"G1": 40,   "G2": 23.5, "G3": 0,    "G4": 0},
#     "T6": {"G1": 28,   "G2": 0,    "G3": 49.2, "G4": 0},
#     "T7": {"G1": 40,   "G2": 7.3,  "G3": 0,    "G4": 0},
#     "T8": {"G1": 40,   "G2": 24.3, "G3": 0,    "G4": 0}}
#
#     dynamic = {
#     "T1": {"G1": 16,   "G2": 50.3, "G3": 0,    "G4": 0},
#     "T2": {"G1": 4,    "G2": 0,    "G3": 79.4, "G4": 0},
#     "T3": {"G1": 16,   "G2": 48.5, "G3": 0,    "G4": 0},
#     "T4": {"G1": 28,   "G2": 34.4, "G3": 0,    "G4": 0},
#     "T5": {"G1": 40,   "G2": 23.5, "G3": 0,    "G4": 0},
#     "T6": {"G1": 28,   "G2": 36.3, "G3": 12.9, "G4": 0},
#     "T7": {"G1": 40,   "G2": 7.3,  "G3": 0,    "G4": 0},
#     "T8": {"G1": 28,   "G2": 36.3, "G3": 0,    "G4": 0},
# }

    # generation for SSED and SDED

    static = {
        "T1": {"G1": 29.8, "G2": 166.91, "G3": 291.9, "G4": 0},
        "T2": {"G1": 40, "G2": 170.0, "G3": 369.9, "G4": 55.71},
        "T3": {"G1": 28, "G2": 119.8, "G3": 291.9, "G4": 0},
        "T4": {"G1": 28, "G2": 149.5, "G3": 280.6, "G4": 0},
        "T5": {"G1": 28, "G2": 154.2, "G3": 278.9, "G4": 0},
        "T6": {"G1": 40, "G2": 170.0, "G3": 356.9, "G4": 16.8},
        "T7": {"G1": 28, "G2": 119.0, "G3": 278.9, "G4": 0},
        "T8": {"G1": 40, "G2": 170.0, "G3": 297.1, "G4": 0}}
    dynamic = {
    "T1": {"G1": 34.6,  "G2": 150.5,  "G3": 303.4,  "G4": 0},
    "T2": {"G1": 40,    "G2": 170.0,  "G3": 359.7,  "G4": 65.9},
    "T3": {"G1": 33.3,  "G2": 124.7,  "G3": 281.7, "G4": 0},
    "T4": {"G1": 30.3,  "G2": 151.2,  "G3": 276.5,  "G4": 0},
    "T5": {"G1": 28,    "G2": 154.2,  "G3": 278.9,  "G4": 0},
    "T6": {"G1": 40,    "G2": 170.0,  "G3": 282.3,  "G4": 91.3},
    "T7": {"G1": 28,    "G2": 119.0,  "G3": 204.3,  "G4": 0},
    "T8": {"G1": 40,    "G2": 170.0,  "G3": 282.3,  "G4": 14.7}}


    # Colors and hatch patterns for each generator
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    hatches = ['...', '...', '...', '...']

    # Plotting setup
    x = np.arange(len(time_periods))  # [0, 1, ..., 7]
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    # Plot Static (solid)
    for i, gen in enumerate(generators):
        bottoms = [sum(static[t][g] for g in generators[:i]) for t in time_periods]
        heights = [static[t][gen] for t in time_periods]
        ax.bar(x - bar_width/2, heights, bar_width, bottom=bottoms,
               color=colors[i], label=gen if i == 0 else None)

    # Plot Dynamic (hatched)
    for i, gen in enumerate(generators):
        bottoms = [sum(dynamic[t][g] for g in generators[:i]) for t in time_periods]
        heights = [dynamic[t][gen] for t in time_periods]
        ax.bar(x + bar_width/2, heights, bar_width, bottom=bottoms,
               color=colors[i], hatch=hatches[i], edgecolor='black')

    # Aesthetics
    ax.set_xticks(x)
    ax.set_xticklabels(time_periods)
    ax.set_ylabel('MW', fontsize = 10)
    ax.set_xlabel('Time Intervals', fontsize = 10)
    ax.tick_params(axis='both', which='major', labelsize=8)
    # ax.set_title('Static vs Dynamic Stacked Generator Output (Dict-Based Input)')
    ax.legend([plt.Rectangle((0, 0), 1, 2, color=colors[i]) for i in range(len(generators))],
              generators, ncol=2,frameon=True,bbox_to_anchor=(0.5, 0.45), loc = 'center')

    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{results_path}/SSED_SDED_generation.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_cost():
    # plotting costs
    # Example cost lists (replace with your actual values)
    cost_static = [13938/4, 19715/4, 18375/4, 12875/4, 13006/4, 17664/4, 28694/4, 14416/4]
    cost_dynamic = [13950/4, 20174/4, 12415/4, 12881/4, 13006/4, 18215/4, 10305/4, 14570/4]

    # Time periods
    time_periods = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8']

    # Plotting
    plt.figure(figsize=(3.5, 2.5))
    plt.plot(time_periods, cost_static, marker='o', label='SED Cost')
    plt.plot(time_periods, cost_dynamic, marker='o', label='DED Cost')

    plt.xlabel('Time Periods')
    plt.ylabel('Cost ($)')
    # plt.title('Comparison of Dispatch Costs Over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{results_path}/SED_DED_cost_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_load_multiplier(load_scenarios_dict = None, wind_scenarios_dict = None, solar_scenarios_dict = None, area_index_bus_list_dict = None, area_num_name_dict = None,\
                         scenarios_file_path = None,bus_df = None,starting_time_index = None,\
                         scenario_number = None, save_plots = False, relative_time_index_to_plot  = None):
    ''' plots load profile of each bus for scenarios'''
    # note that scenarios file path and other related parameetrs can be given from parameters_data file

    bus_idx_list = [area_index_bus_list_dict[_] for _ in area_num_name_dict.keys()]
    bus_idx_list = [bus for _ in bus_idx_list for bus in _] # getting bus index list
    scenarios_wind_load_solar_multiplier_dict = {}
    time_index = relative_time_index_to_plot

    for scenario_index in load_scenarios_dict.keys():
        scenarios_wind_load_solar_multiplier_dict[scenario_index] = {"load": {}, "wind": {}, "solar":{}}
        for bus_index in bus_idx_list:
            scenarios_wind_load_solar_multiplier_dict[scenario_index]["load"][str(bus_index)] = load_scenarios_dict[scenario_index][bus_index, time_index]
            scenarios_wind_load_solar_multiplier_dict[scenario_index]["wind"][str(bus_index)] = wind_scenarios_dict[scenario_index][bus_index, time_index]
            scenarios_wind_load_solar_multiplier_dict[scenario_index]["solar"][str(bus_index)] = solar_scenarios_dict[scenario_index][bus_index, time_index]

    # getting uniform load multiplier
    # scenarios_load_df = pd.read_csv(scenarios_file_path + "scenarios_load.csv")
    # data_list = scenarios_load_df.iloc[starting_time_index].tolist()
    # uniform_load_multiplier = data_list[1:scenario_number + 1]  # first one is expected value

    # getting uniform wind multiplier
    # scenarios_wind_df = pd.read_csv(scenarios_file_path + "scenarios_wind.csv")
    # data_list = scenarios_wind_df.iloc[starting_time_index].tolist()
    # uniform_wind_multiplier = data_list[1:scenario_number + 1]  # first one is expected value


    # this is just to get rid of monotonically increasing scenario value
    number_list = list(range(1, scenario_number + 1))
    random.seed(1)
    random.shuffle(number_list)
    scenarios_wind_load_solar_multiplier_dict_temp = {}
    # uniform_load_multiplier_temp = []
    # uniform_wind_multiplier_temp = []
    for i, _ in enumerate(number_list):
        scenarios_wind_load_solar_multiplier_dict_temp[f"scenario_{i + 1}"] = scenarios_wind_load_solar_multiplier_dict[f"scenario_{_}"]
        # uniform_load_multiplier_temp.append(uniform_load_multiplier[_ - 1])
        # uniform_wind_multiplier_temp.append(uniform_wind_multiplier[_ - 1])

    scenarios_wind_load_solar_multiplier_dict = scenarios_wind_load_solar_multiplier_dict_temp
    # uniform_load_multiplier = uniform_load_multiplier_temp
    # uniform_wind_multiplier = uniform_wind_multiplier_temp


    fig, ax1 = plt.subplots(figsize=(3.5/2, 2.5/2), layout='constrained', dpi=500)
    # colors = ['skyblue', 'orange', 'green', 'purple', 'red']
    # buses = ["bus1","bus2","bus3","bus4","bus5"]
    for i, bus_index in enumerate(bus_idx_list):
        individual_bus_load_multiplier_data = [scenarios_wind_load_solar_multiplier_dict[_]["load"][str(bus_index)] for _ in scenarios_wind_load_solar_multiplier_dict.keys()]
        ax1.plot(range(len(individual_bus_load_multiplier_data)), individual_bus_load_multiplier_data, \
                 '-', alpha=1, linewidth='0.5') # label = buses[i]
    # ax1.plot(range(len(uniform_load_multiplier)), uniform_load_multiplier, color = "blue", linewidth = 1, label = "uniform")

    ax1.set_xlabel("Scenario index", fontsize=6)
    ax1.set_ylabel("Load multiplier", fontsize=6)
    plt.xticks([0,10,20,30,40,50], [0,10,20,30,40,56], fontsize = 6)
    ax1.tick_params(axis='both', which='major', labelsize=6)
    ax1.grid(visible=True, linestyle='--', \
            linewidth=0.5, alpha=0.7)
    # ax1.legend(ncol = 3,fontsize=5, bbox_to_anchor=(0.5, 0.15), loc = 'center',labelspacing=0.2,\
    #            columnspacing=0.2,borderaxespad=0.1,handletextpad=0.4)
    # plt.tight_layout()
    # saving figure
    if save_plots == True:
        plt.savefig("bus_load_multiplier_subfigure_dpi500.png", dpi=500,bbox_inches = "tight")  # for saving figure

    plt.show()
    # for wind
    fig, ax1 = plt.subplots(figsize=(3.5/2, 2.5/2), layout='constrained', dpi=500)
    colors = ['skyblue', 'orange', 'green', 'purple', 'red']
    for i, bus_index in enumerate(bus_idx_list):
        individual_bus_load_multiplier_data = [scenarios_wind_load_solar_multiplier_dict[_]["wind"][str(bus_index)] for _ in scenarios_wind_load_solar_multiplier_dict.keys()]
        ax1.plot(range(len(individual_bus_load_multiplier_data)), individual_bus_load_multiplier_data, \
                 '-', alpha=1, linewidth='0.5')
    # ax1.plot(range(len(uniform_wind_multiplier)), uniform_wind_multiplier, color = "blue", linewidth = 1, label = "uniform")

    ax1.set_xlabel("Scenario index", fontsize=6)
    ax1.set_ylabel("Wind multiplier", fontsize=6)
    plt.xticks([0,10,20,30,40,50], [0,10,20,30,40,56], fontsize = 6)
    ax1.tick_params(axis='both', which='major', labelsize=6)
    ax1.grid(visible=True, linestyle='--', \
            linewidth=0.5, alpha=0.7)
    # ax1.legend(ncol = 3,fontsize=5, bbox_to_anchor=(0.5, 0.15), loc = 'center',labelspacing=0.2,\
    #            columnspacing=0.2,borderaxespad=0.1,handletextpad=0.4)
    # saving figure
    if save_plots == True:
        plt.savefig("bus_wind_multiplier_subfigure_dpi500.png", dpi=500,bbox_inches = "tight")  # for saving figure
    # plt.tight_layout()
    plt.show()

    # for solar
    fig, ax1 = plt.subplots(figsize=(3.5 / 2, 2.5 / 2), layout='constrained', dpi=500)
    colors = ['skyblue', 'orange', 'green', 'purple', 'red']
    for i, bus_index in enumerate(bus_idx_list):
        individual_bus_load_multiplier_data = [scenarios_wind_load_solar_multiplier_dict[_]["solar"][str(bus_index)] for
                                               _ in scenarios_wind_load_solar_multiplier_dict.keys()]
        ax1.plot(range(len(individual_bus_load_multiplier_data)), individual_bus_load_multiplier_data, \
                 '-', alpha=1, linewidth='0.5')
    # ax1.plot(range(len(uniform_wind_multiplier)), uniform_wind_multiplier, color = "blue", linewidth = 1, label = "uniform")

    ax1.set_xlabel("Scenario index", fontsize=6)
    ax1.set_ylabel("Solar multiplier", fontsize=6)
    plt.xticks([0, 10, 20, 30, 40, 50], [0, 10, 20, 30, 40, 56], fontsize=6)
    ax1.tick_params(axis='both', which='major', labelsize=6)
    ax1.grid(visible=True, linestyle='--', \
             linewidth=0.5, alpha=0.7)
    # ax1.legend(ncol = 3,fontsize=5, bbox_to_anchor=(0.5, 0.15), loc = 'center',labelspacing=0.2,\
    #            columnspacing=0.2,borderaxespad=0.1,handletextpad=0.4)
    # saving figure
    if save_plots == True:
        plt.savefig("bus_solar_multiplier_subfigure_dpi500.png", dpi=500, bbox_inches="tight")  # for saving figure
    # plt.tight_layout()
    plt.show()




def plot_cost_DED_SDED_HICSS():
    # plotting costs
    # Example cost lists (replace with your actual values)
    cost_deterministic = [ 315000, 283750,223125, 189375]
    cost_SDED = [306875, 275625,213750, 178125]
    percentage_difference = [(cost_deterministic[i] - cost_SDED[i]) / cost_SDED[i] * 100 for i in range(len(cost_deterministic))]

    # Time periods
    time_periods = ['10', '20', '30', '40']

    # Plotting
    plt.figure(figsize=(3.5, 2.5))
    plt.plot(time_periods, cost_deterministic, marker='o', label='DED Cost')
    plt.plot(time_periods, cost_SDED, marker='o', label='SDED Cost')
    plt.plot(time_periods, percentage_difference, marker='o', label='% difference')

    plt.xlabel("% Penetration")
    plt.ylabel('Cost ($)')
    # plt.title('Comparison of Dispatch Costs Over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    # plt.savefig(f"{results_path}/SED_DED_cost_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_cost_DED_SDED_HICSS_twinx():

    font_size = 10
    label_size = 12

    cost_deterministic = [315000, 283750, 223125, 189375]
    cost_SDED = [306875, 275625, 213750, 178125]
    percentage_difference = [(cost_deterministic[i] - cost_SDED[i]) / cost_SDED[i] * 100 for i in
                             range(len(cost_deterministic))]

    # Time periods
    time_periods = ['10', '20', '30', '40']

    # Plotting
    fig, ax1 = plt.subplots(figsize=(3.5, 2.5))

    # Plot on the first y-axis
    ax1.plot(time_periods, cost_deterministic, marker='o', label='DDED', color='blue')
    ax1.plot(time_periods, cost_SDED, marker='o', label='SDED', color='orange')
    ax1.set_xlabel('% Penetration', fontsize=font_size)
    ax1.set_ylabel('Cost ($)', fontsize=font_size)
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.set_yticks([175000, 200000, 225000, 250000, 275000, 300000], ["175k", "200k", "225k", "250k", "275k", "300k"])
    ax1.tick_params(axis = 'both', labelsize = label_size)

    # Create a second y-axis
    ax2 = ax1.twinx()
    ax2.plot(time_periods, percentage_difference, marker='|', label='% Increase', color='red')
    ax2.set_ylabel('% Increase', color = 'red', fontsize=font_size)
    ax2.tick_params(axis='y', colors='red', labelsize=label_size)

    # Combine legends from both y-axes
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', fontsize=font_size, handlelength=1, handletextpad=0.25, bbox_to_anchor=(0.3, 0.64))

    plt.tight_layout()
    plt.savefig(f"{results_path}/deterministic_stochastic_cost_comparison_wind_penetration_varying.png", dpi=400, bbox_inches='tight')
    plt.show()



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




def plot_battery_dispatch_stoarage_NAPS():
    # plotting costs
    # Example cost lists (replace with your actual values)
    dispatch_values= [40, 40, 40,40,30,40,-40,32.4]

    # Time periods
    time_periods = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8']

    # Plotting
    plt.figure(figsize=(3.5, 2.5))
    plt.plot(time_periods, dispatch_values, marker='o')

    plt.xlabel('Time Periods')
    plt.ylabel('Dispatch (MW)')
    # plt.title('Comparison of Dispatch Costs Over Time')
    # plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("Battery_dispatch.png", dpi=300, bbox_inches='tight')
    plt.show()



def plot_conventional_generators_dispatch_wind_dispatch_stoarage_NAPS():
    # plotting costs

    font_size = 10
    label_size = 12

    dispatch_values_conventional_generator = [4083, 4259, 3885, 3691, 3723, 3987, 3451, 3414]
    load_values = [4598, 4669, 4379, 4170, 4143, 4399, 3603, 3788]
    wind_generation = [475, 476, 453, 455, 407, 371, 338, 336]

    # Time periods
    time_periods = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8']

    # Plotting
    fig, ax1 = plt.subplots(figsize=(3.5, 2.5))

    # Plot on the first y-axis
    ax1.plot(time_periods, dispatch_values_conventional_generator, marker='o', label='generators dispatch', color='blue')
    ax1.plot(time_periods, load_values, marker='o', label='demand', color='red')
    ax1.set_xlabel('Time Periods', fontsize=font_size)
    ax1.set_ylabel('MW', fontsize=font_size)
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.tick_params(axis='both', labelsize=label_size)

    # Create a second y-axis
    ax2 = ax1.twinx()
    ax2.plot(time_periods, wind_generation, marker='o', label='wind generation', color='green')
    ax2.set_ylabel('MW', color='green', fontsize=font_size)
    ax2.tick_params(axis='y', colors='green', labelsize=label_size)

    # Combine legends from both y-axes
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', fontsize=font_size, handlelength=1, handletextpad=0.25, bbox_to_anchor=(0.3, 0.64))

    plt.tight_layout()
    # plt.savefig("generator_dispatch_Load_wind_power.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_cost_with_storage_size_penetration_level_battery_dispatch_stoarage_NAPS():

    penetration_10_percent  = [793653,770073,751934, 743388,736600, 731526,727348]
    penetration_20_percent = [767344, 743192, 722993, 707626, 700396, 694466, 689795]
    penetration_30_percent = [788953, 760279, 736125, 716968, 708121, 700878, 694980]
    penetration_40_percent = [827725, 774930, 731552, 696016, 672691, 658812, 646841]

    penetration_10_percent_improve = [(793653-_)/793653*100 for _ in penetration_10_percent][1:]
    penetration_20_percent_improve = [(767344-_)/767344*100 for _ in penetration_20_percent][1:]
    penetration_30_percent_improve = [(788953-_)/788953*100 for _ in penetration_30_percent][1:]
    penetration_40_percent_improve = [(827725-_)/827725*100 for _ in penetration_40_percent][1:]

    # Time periods
    time_periods = [ '20', '40', '60', '80', '100', '120']

    # Plotting
    plt.figure(figsize=(3.5, 2.5))
    plt.plot(time_periods, penetration_10_percent_improve, marker='o', label='10%')
    plt.plot(time_periods, penetration_20_percent_improve, marker='o', label='20%')
    plt.plot(time_periods, penetration_30_percent_improve, marker='o', label='30%')
    plt.plot(time_periods, penetration_40_percent_improve, marker='o', label='40%')


    plt.xlabel('BESS Size (MW)')
    plt.ylabel('% Cost Savings')
    # plt.title('Comparison of Dispatch Costs Over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("cost_savings_reduction_with_storage_unit.png", dpi=300, bbox_inches='tight')
    plt.show()



def plot_curtailments_with_storage_size_penetration_level_battery_dispatch_stoarage_NAPS():


    penetration_10_percent_improve = [153.3,73.36, 0,0,0,0,0]
    penetration_20_percent_improve = [226,146.8, 66.8,0,0,0,0]
    penetration_30_percent_improve = [236,157.4,76.6,0,0,0,0]
    penetration_40_percent_improve = [282,202.1,122.3,42.8,0,0,0]

    # Time periods
    time_periods = [ '0', '20', '40', '60', '80', '100', '120']

    # Plotting
    plt.figure(figsize=(3.5, 2.5))
    plt.plot(time_periods, penetration_10_percent_improve, marker='o', label='10%')
    plt.plot(time_periods, penetration_20_percent_improve, marker='o', label='20%')
    plt.plot(time_periods, penetration_30_percent_improve, marker='o', label='30%')
    plt.plot(time_periods, penetration_40_percent_improve, marker='o', label='40%')


    plt.xlabel('BESS Size (MW)')
    plt.ylabel('Wind Curtailment (MW)')
    # plt.title('Comparison of Dispatch Costs Over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("wind_curtailments_with_storage_unit_penetration_level.png", dpi=300, bbox_inches='tight')
    plt.show()



def plot_generator_dispatch(gen_dispatch_values, gen_index):
    plt.plot(gen_dispatch_values)
    plt.title(f'generator index {gen_index}')
    plt.show()



# plot_battery_dispatch_stoarage_NAPS()
# plot_cost_with_storage_size_penetration_level_battery_dispatch_stoarage_NAPS()
# plot_conventional_generators_dispatch_wind_dispatch_stoarage_NAPS()
# plot_curtailments_with_storage_size_penetration_level_battery_dispatch_stoarage_NAPS()