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

single_scenario_deterministic_flag = True # flag whether to solve for single scenario initially or not, just to check.
bounds_calculation_flag = True # if True, will solve the model to get bounds, only for stochastic model.
scenario_dispatch_cost = [] # to store scenario dispatch costs for bounds calculation.
simulate_flag = False # if True, fix first stage decision.
fix_previous_time_dispatch_flag = False # if True, fix previous time dispatch for first stage decisions, useful for static sequential dispatch., if false, all time steps decisions are fixed.
method = "ef" # "ph", "deterministic", "ef", required to load file for first stage decisions.

time_steps = int(hours_ahead * 60 / interval_minutes) # number of time steps

for scenario_name in scenarios_name_list:
    if stochastic == True:
        ### first stage calling to create model ####
        model = first_stage_model(bus_df = bus_df, gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = branch_df,\
                                    baseMVA = baseMVA, wind_gen_index_list = wind_gen_index_list, wind_gen_expected_power_multiplier_dict = wind_gen_expected_power_multiplier_dict,\
                                  time_steps = time_steps, load_expected_power_multiplier_dict = load_expected_power_multiplier_dict,\
                                  interval_minutes = interval_minutes, solar_gen_expected_power_multiplier_dict = solar_gen_expected_power_multiplier_dict,\
                                  ramp_percentage_dict = ramp_percentage_dict, load_curtail_cost_rate = load_curtail_cost_rate, wind_curtail_cost_rate = wind_curtail_cost_rate,\
                                  solar_curtail_cost_rate = solar_curtail_cost_rate, gen_curtail_cost_rate = gen_curtail_cost_rate, solar_gen_index_list = solar_gen_index_list, consider_only_committed_generator_flag = consider_only_committed_generator_flag)
        #

        #
        #
        # # solving first stage only
        # model.objective_overall = Objective(expr=model.first_stage_objective, sense=minimize)
        # solver = SolverFactory('gurobi')
        # solver.solve(model, tee=True)
        #


        # ##################### second stage ################
        wind_power_available_multiplier_dict = wind_scenarios_dict[scenario_name]
        load_power_available_multiplier_dict = load_scenarios_dict[scenario_name]
        solar_power_available_multiplier_dict = solar_scenarios_dict[scenario_name]
        #
        ##
        model = second_stage_model(model = model, wind_power_available_multiplier_dict = wind_power_available_multiplier_dict, solar_power_available_multiplier_dict = solar_power_available_multiplier_dict, generator_up_reserve_cost_multiplier  = generator_up_reserve_cost_multiplier ,\
                                   generator_down_reserve_cost_multiplier  = generator_down_reserve_cost_multiplier, load_power_available_multiplier_dict = load_power_available_multiplier_dict,\
                                   flat_regulation_cost_flag = flat_regulation_cost_flag, flat_regulation_cost = flat_regulation_cost)
        #
        model.objective_overall = Objective(expr = model.first_stage_objective + model.second_stage_objective, sense = minimize)
        # model.objective_overall = Objective(expr= 0, sense=minimize)

        # if static == True: # fix variable to do sequential dispatch (gen_index, time)
        #     gen_Pg_ss_dict = {(0, 0): 24, (1, 0): 119.6, (2, 0): 345, (3, 0): 0.0, (0, 1): 36, (1, 1): 170.0, (2, 1): 372.3, (3, 1): 57.3, (0, 2): 24, (1, 2): 121.4, (2, 2): 294.3, (3, 2): 0.0, (4, 2): 205.45143480774374, (0, 3): 12, (1, 3): 135.5, (2, 3): 310.5, (3, 3): 0.0, (4, 3): 166.1241205749129, (0, 4): 0, (1, 4): 146.5, (2, 4): 314.7, (3, 4): 0.0, (4, 4): 174.42348895440907, (0, 5): 12, (1, 5): 133.6, (2, 5): 346.6, (3, 5): 91.3, (4, 5): 188.64724695627464, (0, 6): 0, (1, 6): 82.6, (2, 6): 268.6, (3, 6): 0.0, (4, 6): 122.05106074033792, (0,7):12, (1,7):133.6, (2,7):346.6, (3,7):14.7} #{(0, 0): 29.806152187888557, (1, 0): 166.91621321158937, (2, 0): 291.9392334138563, (3, 0): 0.0, (4, 0): 174.9780608166154, (0, 1): 40.0, (1, 1): 170.0, (2, 1): 369.9392334138563, (3, 1): 55.71584639598718, (4, 1): 198.4581837953511, (0, 2): 28.0, (1, 2): 119.84469300574824, (2, 2): 291.9392334138563, (3, 2): 0.0, (4, 2): 205.45143480774374, (0, 3): 28.0, (1, 3): 149.5074323803899, (2, 3): 280.65209028745164, (3, 3): 0.0, (4, 3): 166.1241205749129, (0, 4): 28.0, (1, 4): 154.20227723466502, (2, 4): 278.91921636044145, (3, 4): 0.0, (4, 4): 174.42348895440907, (0, 5): 40.0, (1, 5): 170.0, (2, 5): 356.91921636044145, (3, 5): 16.827885211559718, (4, 5): 188.64724695627464}
        #     for bus_index, time_index in gen_Pg_ss_dict.keys():
        #         model.gen_Pg_ss[bus_index, time_index].fix(gen_Pg_ss_dict[bus_index, time_index])
    else:
        ### for dynamic model####, for static with sequential, look static_main.py
        model = first_stage_model_static_dynamic(bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df, branch_df=branch_df, reserve_required_percent_for_deterministic = reserve_required_percent_for_deterministic,\
                                  baseMVA=baseMVA, wind_gen_index_list=wind_gen_index_list, wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict,\
                                  time_steps=time_steps, load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, interval_minutes=interval_minutes,\
                                  ramp_percentage_dict=ramp_percentage_dict,reserve_cost_multiplier = reserve_cost_multiplier, solar_curtail_cost_rate = solar_curtail_cost_rate,\
                                  load_curtail_cost_rate = load_curtail_cost_rate,wind_curtail_cost_rate=wind_curtail_cost_rate, generator_up_reserve_cost_multiplier = generator_up_reserve_cost_multiplier,\
                                  solar_gen_expected_power_multiplier_dict = solar_gen_expected_power_multiplier_dict, flat_regulation_cost_flag = flat_regulation_cost_flag,\
                                  gen_curtail_cost_rate = gen_curtail_cost_rate, solar_gen_index_list = solar_gen_index_list, consider_only_committed_generator_flag = consider_only_committed_generator_flag)

        model.objective_overall = Objective(expr=model.first_stage_objective)




    # fixing solutions here for simulation
    if simulate_flag:
        # getting solutions from savedpickle file
        # with open(f"{results_dir}/{method}_first_stage_solutions_start_time_{starting_time_index}.pkl", "rb") as f:
        #     first_stage_dispatch_decisions = pickle.load(f)

        gen_dispatch_file_path_EF = r"C:\Users\shishir\OneDrive - Washington State University (email.wsu.edu)\made_by_me\Economic_dispatch\Stochastic_Dynamic_Economic_Dispatch\large_model_generalized\VFA_model\ef_first_stage_solutions_start_time_19399_dispatch_horizon_1_wind_default.pkl"
        with open(gen_dispatch_file_path_EF, "rb") as file:
            first_stage_dispatch_decisions = pickle.load(file)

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
    # determininistic_results = {(0, 0): 40.0, (0, 1): 40.0, (1, 0): 110.49012638212565, (1, 1): 57.5399304634484, (2, 0): 463.15804857320123, (2, 1): 517.99001531466712, (3, 0): 0.0, (3, 1): 0.0, (4, 0): 365.45056122341634, (4, 1): 388.07074958740037}
    # for gen_index in model.Gen_index_exc_wind_solar:
    #     for time_index in model.Time_index:
    #         model.gen_Pg_ss[gen_index, time_index].fix(determininistic_results[gen_index, time_index])
    # model.gen_Pg_ss[0,0].fix(36)
    # model.gen_Pg_ss[0,1].fix(40)
    # model.gen_Pg_ss[1,0].fix(120)
    # model.gen_Pg_ss[1,1].fix(54)
    # model.gen_Pg_ss[2,0] = 40
    # model.gen_Pg_ss[2,1] = 40

    if bounds_calculation_flag:
        my_options = dict()
        my_options['mipgap'] = 0
        # my_options["Threads"] = 4
        my_options["Method"] = 2  # 2 barrier method, 1 simplex method
        my_options["Crossover"] = 0
        solver = SolverFactory('gurobi')
        solver.solve(model, options=my_options, tee=True)
        objective_value = model.objective_overall()
        scenario_dispatch_cost.append(objective_value)

print("the expected cost is",sum(scenario_dispatch_cost)/len(scenario_dispatch_cost))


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