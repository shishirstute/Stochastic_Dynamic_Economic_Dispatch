import os
import pandas as pd
from scipy.io import loadmat
import networkx as nx
import math
import numpy as np
from pyomo.environ import *


from functions_list1 import *
from parameters_data import * # note that all parameters are imported from parameters_data.py file so that it can be utlized in main other file


with open("temp.txt", "r") as f:# just to get automation
    num = int(f.read())  # convert string back to float
hours_ahead =  num / 4 # how much hour you want to look ahead, 1/4 means 15 minutes, 8 is default.

single_scenario_deterministic_flag = False # flag whether to solve for single scenario initially or not, just to check.
simulate_flag = False # if True, fix first stage decision.
fix_previous_time_dispatch_flag = False # if True, fix previous time dispatch for first stage decisions, useful for static sequential dispatch., if false, all time steps decisions are fixed.
method = "ef" # "ph", "deterministic", "ef", required to load file for first stage decisions.

time_steps = int(hours_ahead * 60 / interval_minutes)
if stochastic == True:
    ### first stage calling to create model ####
    model = first_stage_model(bus_df = bus_df, gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = branch_df,\
                                baseMVA = baseMVA, wind_gen_index_list = wind_gen_index_list, wind_gen_expected_power_multiplier_dict = wind_gen_expected_power_multiplier_dict,\
                              time_steps = time_steps, load_expected_power_multiplier_dict = load_expected_power_multiplier_dict,\
                              interval_minutes = interval_minutes, solar_gen_expected_power_multiplier_dict = solar_gen_expected_power_multiplier_dict,\
                              ramp_percentage_dict = ramp_percentage_dict, load_curtail_cost_rate = load_curtail_cost_rate, wind_curtail_cost_rate = wind_curtail_cost_rate,\
                              solar_curtail_cost_rate = solar_curtail_cost_rate, gen_curtail_cost_rate = gen_curtail_cost_rate, solar_gen_index_list = solar_gen_index_list,\
                              consider_only_committed_generator_flag = consider_only_committed_generator_flag, battery_bus_index = battery_bus_index, battery_capacity = battery_capacity,\
                              battery_SOC_min = battery_SOC_min, battery_SOC_max = battery_SOC_max, battery_initial_SOC = battery_initial_SOC, battery_efficiency = battery_efficiency,\
                              battery_charge_cost = battery_charge_cost, battery_discharge_cost = battery_discharge_cost, bat_P_charging_max_rate = bat_P_charging_max_rate)
    #



    # solving first stage only
    # model.objective_overall = Objective(expr=model.first_stage_objective, sense=minimize)
    # solver = SolverFactory('gurobi')
    # solver.solve(model, tee=True)



    # ##################### second stage ################
    wind_power_available_multiplier_dict = wind_scenarios_dict['scenario_0']
    load_power_available_multiplier_dict = load_scenarios_dict['scenario_0']
    solar_power_available_multiplier_dict = solar_scenarios_dict['scenario_0']
    #
    # #
    model = second_stage_model(model = model, wind_power_available_multiplier_dict = wind_power_available_multiplier_dict, solar_power_available_multiplier_dict = solar_power_available_multiplier_dict, generator_up_reserve_cost_multiplier  = generator_up_reserve_cost_multiplier ,\
                               generator_down_reserve_cost_multiplier  = generator_down_reserve_cost_multiplier, load_power_available_multiplier_dict = load_power_available_multiplier_dict,\
                               flat_regulation_cost_flag = flat_regulation_cost_flag, flat_regulation_cost = flat_regulation_cost)
    #
    model.objective_overall = Objective(expr  = model.first_stage_objective + model.second_stage_objective, sense = minimize)
    #
    # if static == True: # fix variable to do sequential dispatch (gen_index, time)
    #     gen_Pg_ss_dict = {(0, 0): 24, (1, 0): 119.6, (2, 0): 345, (3, 0): 0.0, (0, 1): 36, (1, 1): 170.0, (2, 1): 372.3, (3, 1): 57.3, (0, 2): 24, (1, 2): 121.4, (2, 2): 294.3, (3, 2): 0.0, (4, 2): 205.45143480774374, (0, 3): 12, (1, 3): 135.5, (2, 3): 310.5, (3, 3): 0.0, (4, 3): 166.1241205749129, (0, 4): 0, (1, 4): 146.5, (2, 4): 314.7, (3, 4): 0.0, (4, 4): 174.42348895440907, (0, 5): 12, (1, 5): 133.6, (2, 5): 346.6, (3, 5): 91.3, (4, 5): 188.64724695627464, (0, 6): 0, (1, 6): 82.6, (2, 6): 268.6, (3, 6): 0.0, (4, 6): 122.05106074033792, (0,7):12, (1,7):133.6, (2,7):346.6, (3,7):14.7} #{(0, 0): 29.806152187888557, (1, 0): 166.91621321158937, (2, 0): 291.9392334138563, (3, 0): 0.0, (4, 0): 174.9780608166154, (0, 1): 40.0, (1, 1): 170.0, (2, 1): 369.9392334138563, (3, 1): 55.71584639598718, (4, 1): 198.4581837953511, (0, 2): 28.0, (1, 2): 119.84469300574824, (2, 2): 291.9392334138563, (3, 2): 0.0, (4, 2): 205.45143480774374, (0, 3): 28.0, (1, 3): 149.5074323803899, (2, 3): 280.65209028745164, (3, 3): 0.0, (4, 3): 166.1241205749129, (0, 4): 28.0, (1, 4): 154.20227723466502, (2, 4): 278.91921636044145, (3, 4): 0.0, (4, 4): 174.42348895440907, (0, 5): 40.0, (1, 5): 170.0, (2, 5): 356.91921636044145, (3, 5): 16.827885211559718, (4, 5): 188.64724695627464}
    #     for bus_index, time_index in gen_Pg_ss_dict.keys():
    #         model.gen_Pg_ss[bus_index, time_index].fix(gen_Pg_ss_dict[bus_index, time_index])
else:
    ### for dynamic model####, for static with sequential, look static_main.py
    model = first_stage_model_static_dynamic(bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df, branch_df=branch_df, \
                              baseMVA=baseMVA, wind_gen_index_list=wind_gen_index_list, wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict, \
                              time_steps=time_steps, load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, interval_minutes=interval_minutes, \
                              ramp_percentage_dict=ramp_percentage_dict,reserve_cost_multiplier = reserve_cost_multiplier,\
                              load_curtail_cost_rate = load_curtail_cost_rate,wind_curtail_cost_rate=wind_curtail_cost_rate)

    model.objective_overall = Objective(expr=model.first_stage_objective)



## scenarios related pysp model creation
def pysp_instance_creation_callback(scenario_name, node_names):
    ''' this will loads scenario parameter into model for each scenario'''
    instance = model.clone()
    for bus_index in instance.Bus_index: # adding laod uncertain values
        for time_index in instance.Time_index:
            instance.load_power_available_multiplier[bus_index, time_index] = load_scenarios_dict[scenario_name][(bus_index, time_index)]

    for wind_gen_index in instance.wind_Gen_index: # adding wind uncertain values
        for time_index in instance.Time_index:
            instance.wind_power_available_multiplier[wind_gen_index, time_index] = wind_scenarios_dict[scenario_name][(wind_gen_index, time_index)]

    for solar_gen_index in instance.solar_Gen_index: # adding wind uncertain values
        for time_index in instance.Time_index:
            instance.solar_power_available_multiplier[solar_gen_index, time_index] = solar_scenarios_dict[scenario_name][(solar_gen_index, time_index)]

    return instance

def pysp_scenario_tree_model_callback():
    ''' create a nx digraph for scenarios tree'''

    g = nx.DiGraph()

    # first_stage_variables = ["DG_binary_decision_fs[*]", "DG_units_decision_fs[*]", "DG_size_decision_fs[*]", "DG_cost_fs[*]"]
    first_stage_variables = ["gen_Pg_ss[*,*]", "theta_ss[*,*]","Pij_ss[*,*]", "load_curtail_ss[*,*]", "wind_curtail_ss[*,*]",\
                              "solar_curtail_ss[*,*]", "batt_charge_binary_ss[*,*]", "batt_discharge_binary_ss[*,*]",\
                             "gen_curtail_ss[*,*]", "batt_P_charge_ss[*,*]", "batt_P_discharge_ss[*,*]", "batt_SOC_ss[*,*]"]

    second_stage_variables = ["gen_Pg_plus[*,*]", "gen_Pg_minus[*,*]", "theta[*,*]","Pij[*,*]", "P_load_curtail[*,*]",\
                              "wind_power_curtail[*,*]", "solar_power_curtail[*,*]", "batt_charge_binary[*,*]", \
                              "batt_discharge_binary[*,*]", "batt_P_charge[*,*]", "batt_P_discharge[*,*]", "batt_SOC[*,*]", "gen_Pg_curtail[*,*]"]

    g.add_node("Root",
               cost = "first_stage_objective",
               variables = first_stage_variables,
               derived_variables = [])

    # for other nodes in second stage
    for scenario_name in scenarios_name_list:
        g.add_node(scenario_name,
                   cost = "second_stage_objective",
                   variables = second_stage_variables,
                   derived_variables = [])

        g.add_edge("Root",scenario_name, weight = 1/len(scenarios_name_list))

    return g

# fixing solutions here for simulation
if simulate_flag:
    # getting solutions from savedpickle file
    with open(f"{results_dir}/{method}_first_stage_solutions_start_time_{starting_time_index}.pkl", "rb") as f:
        first_stage_dispatch_decisions = pickle.load(f)

    for gen_index in list(model.Gen_index_exc_wind_solar)[:-1]: # fixing conventional generator dispatch., last one is left just to balance floating points.
        for time_index in model.Time_index:
            model.gen_Pg_ss[gen_index, time_index].fix(first_stage_dispatch_decisions[gen_index, time_index]) # fixing first stage decisions for generators

# useful for sequential dispatch by varying the dispatch horizon.
if fix_previous_time_dispatch_flag:
    # getting solutions from savedpickle file
    try:
        with open(f"{results_dir}/{method}_first_stage_solutions_start_time_{starting_time_index}_dispatch_horizon_{dispatch_horizon}_wind_20.pkl", "rb") as f:
            first_stage_dispatch_decisions = pickle.load(f)

        for gen_index in list(model.Gen_index_exc_wind_solar)[:-1]: # fixing conventional generator dispatch., last one is left just to balance floating points.
            # for time_index in range(len(model.Time_index) - dispatch_horizon): # - dispatch horizon as previous dispatch intervals generation value only needs to be fixed.
            for time_index in range(len(model.Time_index)): # for SDED
                model.gen_Pg_ss[gen_index, time_index].fix(first_stage_dispatch_decisions[gen_index, time_index])
    except:
        None

# useful static dispatch
#fixing generation to obtained values for previous time, requires when has to assume that generation level is this much at this time
#simulating by fixing first stage decisions for generators
# comment out this if doing actual stochastic optimization
# determininistic_results = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 143.49012638212565, (1, 1): 143.5399304634484, (2, 0): 156.15804857320123, (2, 1): 132.99001531466712, (3, 0): 0.0, (3, 1): 0.0, (4, 0): 365.45056122341634, (4, 1): 388.07074958740037}
# for gen_index in model.Gen_index_exc_wind:
#     for time_index in model.Time_index:
#         model.gen_Pg_ss[gen_index, time_index].fix(determininistic_results[gen_index, time_index])


if stochastic == False or single_scenario_deterministic_flag == True:
    solver = SolverFactory('gurobi')
    solver.solve(model, tee = True)
    # getting results for non-stochatic model
    gen_Pg_ss_dict = {} # generation
    # gen_reserve_ss_dict = {} # reserve
    load_total_ss_dict = {} # total load
    load_curtail_ss_dict = {} # load curtail
    wind_curtail_ss_dict = {} # wind curtail
    solar_curtail_ss_dict = {} # solar curtail
    gen_curtail_ss_dict = {}  # solar curtail
    conv_gen_total_ss_dict = {} # total generation in each time step for conventional generators
    wind_gen_total_ss_dict = {}  # total generation in each time step for wind generators
    solar_gen_total_ss_dict = {}  # total generation in each time step for solar generators
    for time_index in model.Time_index:
        load_curtail_ss_dict[time_index] = 0
        wind_curtail_ss_dict[time_index] = 0
        solar_curtail_ss_dict[time_index] = 0
        gen_curtail_ss_dict[time_index] = 0
        conv_gen_total_ss_dict[time_index] = 0
        wind_gen_total_ss_dict[time_index] = 0
        solar_gen_total_ss_dict[time_index] = 0

        for bus_index in model.Gen_index:
            gen_Pg_ss_dict[bus_index, time_index] = model.gen_Pg_ss[bus_index, time_index]() # gives all generation
            # gen_reserve_ss_dict[bus_index, time_index] = model.gen_reserve_ss[bus_index, time_index].value



        for bus_index in model.wind_Gen_index:
            wind_curtail_ss_dict[time_index] += model.wind_curtail_ss[bus_index, time_index]()
            wind_gen_total_ss_dict[time_index] += model.gen_Pg_ss[bus_index, time_index]()  # generation on each time step from wind generators

        for bus_index in model.solar_Gen_index:
            solar_curtail_ss_dict[time_index] += model.solar_curtail_ss[bus_index, time_index]()
            solar_gen_total_ss_dict[time_index] += model.gen_Pg_ss[bus_index, time_index]()  # generation on each time step from solar generators

        for bus_index in model.Gen_index_exc_wind_solar:
            gen_curtail_ss_dict[time_index] += model.gen_curtail_ss[bus_index, time_index]() # curtailment of generation from conventional
            conv_gen_total_ss_dict[time_index] += model.gen_Pg_ss[bus_index, time_index]() # generation on each time step from conventional generators

        load_total_ss_dict[time_index] = model.total_load[time_index]

        for bus_index in model.Bus_index: # getting total load curtailments.
            load_curtail_ss_dict[time_index] += model.load_curtail_ss[bus_index, time_index]()

    # saving first stage dispatch results as pickle file
    # print("decisions gen P", gen_Pg_ss_dict)
    with open(f"{results_dir}/deterministic_first_stage_solutions_start_time_{starting_time_index}.pkl", "wb") as f:
        pickle.dump(gen_Pg_ss_dict, f)

    # getting line flow
    # line_Pij_ss = {}
    # for branch_index in model.Branch_index:
    #     for time_index in model.Time_index:
    #         line_Pij_ss[branch_index, time_index] = model.Pij_ss[branch_index, time_index].value

    # getting dispatch cost of each time step for static sequential
    # dispatch_cost = {}
    # for time_index in model.Time_index:
    #     dispatch_cost[time_index] = sum(model.gen_cost[_][0] * model.gen_Pg_ss[_, time_index]() ** 2 + model.gen_cost[_][1] * model.gen_Pg_ss[_,time_index]() \
    #                        + model.gen_cost[_][2]  + model.reserve_cost_multiplier*model.gen_cost[_][1] * model.gen_reserve_ss[_,time_index]() \
    #                        for _ in model.Gen_index_exc_wind_solar) + sum(model.load_curtail_ss[_,time_index]()*model.load_curtail_cost_rate for _ in model.Bus_index) + sum(model.wind_curtail_ss[_,time_index]()*model.wind_curtail_cost_rate for _ in model.wind_Gen_index)\
    #                       + sum(model.solar_curtail_ss[_,time_index]()*model.solar_curtail_cost_rate for _ in model.solar_Gen_index)


    # for dynamic model
    # getting dispatch cost of each time step, added on 5/20/2025
    dispatch_cost = {}
    # for time_index in model.Time_index:
    #     dispatch_cost[time_index] = sum(model.gen_cost[_][0] * model.gen_Pg_ss[_, time_index]() ** 2 + model.gen_cost[_][1] * model.gen_Pg_ss[_, time_index]() \
    #                                     + model.gen_cost[_][2] + model.gen_curtail_ss[_, time_index]() * model.gen_curtail_cost_rate for _ in model.Gen_index_exc_wind_solar) + sum(model.load_curtail_ss[_, time_index]() * model.load_curtail_cost_rate for _ in model.Bus_index) + sum(model.wind_curtail_ss[_, time_index]() * model.wind_curtail_cost_rate for _ in model.wind_Gen_index) \
    #                                 + sum(model.solar_curtail_ss[_, time_index]() * model.solar_curtail_cost_rate for _ in model.solar_Gen_index)



    # converting to pandas data frame
    # Convert the dictionary to a pandas DataFrame
    gen_Pg_ss_df = pd.DataFrame.from_dict(gen_Pg_ss_dict, orient='index', columns=['Generation Power'])
    # Reset the index to separate bus_index and time_index into columns
    gen_Pg_ss_df.index = pd.MultiIndex.from_tuples(gen_Pg_ss_df.index, names=['Gen Index', 'Time Index'])
    gen_Pg_ss_df = gen_Pg_ss_df.reset_index()

    # reserve power
    # gen_reserve_ss_df = pd.DataFrame.from_dict(gen_reserve_ss_dict, orient='index', columns=['Reserve Power'])
    # Reset the index to separate bus_index and time_index into columns
    # gen_reserve_ss_df.index = pd.MultiIndex.from_tuples(gen_reserve_ss_df.index, names=['Gen Index', 'Time Index'])
    # gen_reserve_ss_df = gen_reserve_ss_df.reset_index()

    # line flow
    # line_Pij_ss_df = pd.DataFrame.from_dict(line_Pij_ss, orient='index', columns=['Line Flow'])
    # # Reset the index to separate bus_index and time_index into columns
    # line_Pij_ss_df.index = pd.MultiIndex.from_tuples(line_Pij_ss_df.index, names=['Branch Index', 'Time Index'])
    # line_Pij_ss_df = line_Pij_ss_df.reset_index()

    print("Generation Power at each bus at each time step")
    print(gen_Pg_ss_df)
    # print("Reserve Power at each bus at each time step")
    # print(gen_reserve_ss_df)
    # print("Line Flow at each branch at each time step")
    # print(line_Pij_ss_df)
    # print("Total generation in system in time step", sum(gen_Pg_ss_dict.values()))
    print("Total load in system in time step", load_total_ss_dict)
    print("Load curtailment  at each time step", load_curtail_ss_dict)
    print("Wind curtailment  at each time step", wind_curtail_ss_dict)
    # print("Dispatch cost at each time step", dispatch_cost)
    print("Solar curtailment  at each time step", solar_curtail_ss_dict)
    print("Generation curtailment  at each time step", gen_curtail_ss_dict)
    print("Conventional generation at each time step", conv_gen_total_ss_dict)
    print("Wind generation at each time step", wind_gen_total_ss_dict)
    print("Solar generation at each time step", solar_gen_total_ss_dict)

    # print("total dispatch cost in all time steps", sum(dispatch_cost.values()))
    print("Total generation in all time steps", sum(gen_Pg_ss_dict.values()))
    print("Total load in all time steps", sum(load_total_ss_dict.values()))
    print("Total load curtailment in all time steps", sum(load_curtail_ss_dict.values()))
    print("Total wind curtailment in all time steps", sum(wind_curtail_ss_dict.values()))
    print("Total solar curtailment in all time steps", sum(solar_curtail_ss_dict.values()))
    print("Total generation curtailment in all time steps", sum(gen_curtail_ss_dict.values()))
    print("battery SOC first stage", [model.batt_SOC_ss[20,_]() for _ in model.Time_index])
    print("battery SOC second stage", [model.batt_SOC[20, _]() for _ in model.Time_index])
    print("battery SOC first stage", [model.batt_SOC_ss[27, _]() for _ in model.Time_index])
    print("battery SOC second stage", [model.batt_SOC[27, _]() for _ in model.Time_index])


    # comment it later, just to see dispatch pattern at different periods across horizon
    for gen_index in all_gen_index_list:
        gen_dispatch_values = [gen_Pg_ss_dict[gen_index, _] for _ in model.Time_index]
        if gen_index in model.wind_Gen_index:
            plot_generator_dispatch(gen_dispatch_values, gen_index)
    # for entire dispatch
    plot_generator_dispatch(conv_gen_total_ss_dict.values(), "all conventional gen total")

    # for load
    plot_generator_dispatch(load_total_ss_dict.values(), "loads total")

    # for battery 20
    plot_generator_dispatch([-model.batt_P_charge_ss[20, _]() + model.batt_P_discharge_ss[20, _]() for _ in model.Time_index], "battery bus 20")
    # for battery 27
    plot_generator_dispatch([-model.batt_P_charge_ss[27, _]() + model.batt_P_discharge_ss[27, _]() for _ in model.Time_index], "battery bus 27")


# print(model.gen_Pg_ss.display())
# print(model.wind_power_curtail.display())
# print(model.gen_Pg_plus.display())
# print(model.gen_Pg_minus.display())
# print(model.Pij_ss.display())
# print(model.P_load_curtail.display())
#
# print(model.gen_Pg_plus.display())
# print(model.gen_Pg_minus.display())



1+1