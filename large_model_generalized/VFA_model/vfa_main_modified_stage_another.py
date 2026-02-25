import os
import pandas as pd
from scipy.io import loadmat
import networkx as nx
import math
import numpy as np
from copy import deepcopy
import time
from pyomo.environ import *
from multiprocessing import Pool

from parameters_data import *
# from plotting_functions_list import *
from vfa_functions_list_modified_stage import *

def parallel_run_seed(seed_number):
    # parameters to tune
    epigraph_flag = True # True means epigraph formulation is done.
    use_first_stage_cost_to_second_stage_flag = True # shifting cost of generation from first to second stage, make always true for this model
    replica_left_hand_slope_flag = False # flag to implement heuristics when dual variable is positive.
    include_spar_obj_algorithm_flag = False # flag to include spar-obj algorithm
    only_last_iteration_actual_value_function_cost_calculate = False # making this false will calculate actual cost at everytime
    update_first_stage_model_flag = False # making this tre will update model rather than creating it from the beginning
    update_second_stage_model_flag = False # making this tre will update model rather than creating it from the beginning
    LB_calculate_flag = True # flag to calculate lower bound after vfa
    total_number_iterations = 100 # number of iterations
    # seed_number = 5 # seed for randomness
    # alpha update parameters
    numerator_coefficient = 20 # 20
    denominator_coefficient = 40 # 40
    # slope update projection
    maximum_slope = 10000000  # make it 20 for others case
    # normalizing to upto 100 integers only if it has more than 100 decisions points
    normalize_to_limit_integer_flag = True
    normalizing_value_integer = 25

    with open("temp.txt", "r") as f:# just to get automation
        num = int(f.read())  # convert string back to float
    hours_ahead =  num / 4 # how much hour you want to look ahead, 1/4 means 15 minutes, 8 is default.

    time_steps = int(hours_ahead * 60 / interval_minutes) # number of time steps
    time_list = list(range(time_steps)) # time steps list 0,1,2


    single_scenario_deterministic_flag = False # flag whether to solve for single scenario initially or not, just to check.
    simulate_flag = False # if True, fix first stage decision.

    fix_previous_time_dispatch_flag = False # if True, fix previous time dispatch for first stage decisions, useful for static sequential dispatch., if false, all time steps decisions are fixed.



    first_stage_random = False  # flag whether to do initial iteration randomly
    warm_start_first_stage = True # evenif name says warm start, it is actually updating first stage model rather than creating it from the beginning
    warm_start_second_stage = True # same meaning as above for second stage
    save_results = False
    second_stage_tee = False
    first_stage_tee = False
    start_seed = seed_number
    end_seed = seed_number+1



    # Heuristics parameter to enable/Disable
    time_limit_first_stage_flag = False
    time_limit_first_stage = 50
    time_limit_second_stage_flag = False
    time_limit_second_stage = 60



    random_iterations = 5  # number of random iterations if selected to do

    regularization_parameter = 0.000001 # for modeling value function, might not required for this, will be tested in future.

    # scenarios_index_list = list(load_scenarios_dict.keys()) # getting scnarios index list
    scenarios_index_list = scenarios_name_list

    gen_decision_space_dict = {} # {gen_index:{decision set}}
    gen_decision_resolution = {}
    for index, gen_data in gen_df.iterrows():
        if gen_data["py_index"] in Gen_index_exc_wind_solar: # do only for generators that can link
            if normalize_to_limit_integer_flag:
                Pmax = gen_data['Pmax']
                if Pmax > normalizing_value_integer:
                    rate_to_kW = Pmax/normalizing_value_integer # scale factor fpr normalizing
                    Pmax = normalizing_value_integer # now its pmax if we use relative scale model
                    gen_decision_resolution[gen_data["py_index"]] = rate_to_kW
                    gen_decision_space_dict[gen_data["py_index"]] = list(range(Pmax + 4)) # actually you are adding +3 here, not plus 4because range (x) gives upto x-1.
                else:
                    rate_to_kW = 1
                    gen_decision_resolution[gen_data["py_index"]] = 1
                    gen_decision_space_dict[gen_data["py_index"]] = list(range(int(gen_data["Pmax"])+4))

            else:
                rate_to_kW = 1
                gen_decision_resolution[gen_data["py_index"]] = 1
                gen_decision_space_dict[gen_data["py_index"]] = list(range(int(gen_data["Pmax"]) + 4))
        else: # for others just to deal with error, store 1.
            gen_decision_resolution[gen_data["py_index"]] = 1


    # just to save generation resolution useful for plotting
    with open(f"{results_dir}/generator_decision_resolutions.pkl", "wb") as f:
        pickle.dump(gen_decision_resolution, f)

    seed_number_objective_value = {}
    scenarios_observed_so_far = []
    bounds_dict = {"LB":[], "UB":[]} # to store bounds if required

    for seed_number in range(start_seed, end_seed):

        value_function_slope = {(gen,t,l) : 0 for gen in Gen_index_exc_wind_solar for l in gen_decision_space_dict[gen] for t in time_list} # slope of each integer point for each decision variable i.e. bus # size = bus* decision_space_set
        vfa_function_cost_collections = {(gen,t,l) : [] for gen in Gen_index_exc_wind_solar for l in gen_decision_space_dict[gen] for t in time_list} # cost collections
        vfa_function_slope_collections = {(gen,t,l): [] for gen in Gen_index_exc_wind_solar for l in gen_decision_space_dict[gen] for t in time_list}  # slope collections


        value_function_cost = deepcopy(value_function_slope)  # value function cost for each bus for each possible decision point initially assigned cost as 0

        first_stage_time_list = []
        first_stage_time_list_gross = []  # just for checking
        second_stage_time_list = []
        second_stage_time_list_gross = []
        vfa_actual_first_stage_cost_collection = []
        vfa_simulated_first_stage_cost_collection = []
        vfa_gen_dispatch_decisions_collections = {(gen_index, time_index):[] for gen_index in all_gen_index_list for time_index in time_list} # getting generator dispatch decisions


        iteration_count = 0

        np.random.seed(seed_number) # this random is important.

        for iteration_count in range(total_number_iterations):

            # warning !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            # with open("vfa_results/vfa_value_function_cost_averaged.pkl", "rb") as f: # warning activate this onlyduring testing.
            #     value_function_cost = pickle.load(f)
            # with open("vfa_results/vfa_value_function_slope_averaged.pkl", "rb") as f: # warning activate this onlyduring testing.
            #     value_function_slope= pickle.load(f)

            if iteration_count%10==0:
                print("iteration", iteration_count)

            for key in value_function_cost.keys():
                vfa_function_cost_collections[key].append(value_function_cost[key])
                vfa_function_slope_collections[key].append(value_function_slope[key])


            # plotting value function cost, now it is called in post procesing of result part.
            # if iteration_count == total_number_iterations:
            #     plot_value_function(value_function_cost)


            if warm_start_first_stage  == True and iteration_count >= 1:
                for key in value_function_cost.keys():
                    model1.value_function_cost[key] = value_function_cost[key]
                    model1.value_function_slope[key] = value_function_slope[key]

            else:
                model1 = vfa_first_stage_model(epigraph_flag = epigraph_flag, gen_decision_resolution = gen_decision_resolution, value_function_slope = value_function_slope, value_function_cost = value_function_cost, bus_df = bus_df, regularization_parameter = regularization_parameter, \
                                          gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = branch_df, baseMVA = baseMVA, wind_gen_index_list = wind_gen_index_list,\
                                          wind_gen_expected_power_multiplier_dict = wind_gen_expected_power_multiplier_dict, gen_decision_space_dict = gen_decision_space_dict,\
                                          time_steps = time_steps, load_expected_power_multiplier_dict = load_expected_power_multiplier_dict,use_first_stage_cost_to_second_stage_flag = use_first_stage_cost_to_second_stage_flag,\
                                          interval_minutes = interval_minutes, solar_gen_expected_power_multiplier_dict = solar_gen_expected_power_multiplier_dict,\
                                          ramp_percentage_dict = ramp_percentage_dict, load_curtail_cost_rate = load_curtail_cost_rate, wind_curtail_cost_rate = wind_curtail_cost_rate,\
                                          solar_curtail_cost_rate = solar_curtail_cost_rate, gen_curtail_cost_rate = gen_curtail_cost_rate, solar_gen_index_list = solar_gen_index_list, consider_only_committed_generator_flag = consider_only_committed_generator_flag)


            # just for checking
            # if iteration_count == 0:
            #     model1.gen_Pg_ss[0,0].fix(32)
            #     model1.gen_Pg_ss[0,1].fix(36)
            #     model1.gen_Pg_ss[1,0].fix(65)
            #     model1.gen_Pg_ss[1,1].fix(118)
            #     model1.gen_Pg_ss[2, 0].fix(513)
            #     model1.gen_Pg_ss[2, 1].fix(460)


            start_time = time.time()
            # solving first stage
            my_options = dict()
            # my_options['mipgap'] = 0
            # # my_options["Presolve"] = 0
            # # my_options["Heuristics"] = 1
            my_options["ScaleFlag"] = 1
            # my_options["Method"] = 2 # 2 barrier method, 1 simplex method
            # my_options["Crossover"] = 0
            # my_options["Presolve"] = 2
            # my_options["NumericFocus"] = 1
            # my_options["FeasibilityTol"] = 1e-4
            # my_options["OptimalityTol"] = 1e-4

            solver = SolverFactory('gurobi')  # solver initialization
            if time_limit_first_stage_flag == True:  # set to time limit if flag is True
                solver.options['TimeLimit'] = time_limit_first_stage
            results = solver.solve(model1, tee=first_stage_tee, options=my_options, warmstart=warm_start_first_stage)  # solving model
            end_time = time.time()
            first_stage_time_list_gross.append(end_time - start_time)  # checking
            first_stage_time_list.append(results.solver.Time)

            # relative one to be passed to second stage
            stage1_gen_dispatch_solutions = {(gen, t): model1.gen_Pg_ss[gen, t]() for (gen, t) in model1.Gen_exc_wind_solar_time_index}
           # absolute dispatch to be saved and print
            stage1_gen_dispatch_solutions_absolute = {(gen, t): model1.gen_Pg_ss[gen, t]() *gen_decision_resolution[gen] for (gen, t) in model1.Gen_time_index_just_temp}

            # stage 1 generation dispatch solution when replica to left flag is True
            stage1_gen_dispatch_solutions_replica = deepcopy(stage1_gen_dispatch_solutions)



            if iteration_count == total_number_iterations: # remove -1 to disable it.
                for (gen, t) in model1.gen_Pg_ss:

                    print((gen, t), value(model1.gen_Pg_ss[gen, t]), value(model1.gen_Pg_ss[gen, t])*gen_decision_resolution[gen]) # step decision, equivalent decisions


            scenario_index_chosen = np.random.choice(scenarios_index_list) # chosing scenario index randomly
            scenarios_observed_so_far.append(scenario_index_chosen) # just to keep track of.

            # taking expected scenario in first iteration
            # if iteration_count == 0:
            #     scenario_index_chosen = "scenario_0"

            wind_power_available_multiplier_dict = wind_scenarios_dict[scenario_index_chosen]
            load_power_available_multiplier_dict = load_scenarios_dict[scenario_index_chosen]
            solar_power_available_multiplier_dict = solar_scenarios_dict[scenario_index_chosen]


            if  warm_start_second_stage  == True and iteration_count >= 1:
                for wind_index, time_index in model2.wind_Gen_index*model2.Time_index:
                    model2.wind_power_available_multiplier[wind_index,time_index] = wind_power_available_multiplier_dict[wind_index,time_index]

                for solar_index, time_index in model2.solar_Gen_index*model2.Time_index:
                    model2.solar_power_available_multiplier[solar_index,time_index] = solar_power_available_multiplier_dict[solar_index,time_index]

                for bus_index, time_index in model2.Bus_index*model2.Time_index:
                    model2.load_power_available_multiplier[bus_index, time_index] = load_power_available_multiplier_dict[bus_index,time_index]

                for gen_index, time_index in model2.Gen_index_exc_wind_solar * model2.Time_index:
                    model2.stage1_gen_dispatch_solutions[gen_index,time_index] = stage1_gen_dispatch_solutions[gen_index,time_index]

            else:
                model2 = second_stage_model(gen_decision_resolution = gen_decision_resolution, stage1_gen_dispatch_solutions = stage1_gen_dispatch_solutions, bus_df = bus_df, gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = branch_df, baseMVA = baseMVA, wind_gen_index_list = wind_gen_index_list,\
                                           wind_power_available_multiplier_dict = wind_power_available_multiplier_dict, solar_power_available_multiplier_dict = solar_power_available_multiplier_dict,\
                                           generator_up_reserve_cost_multiplier  = generator_up_reserve_cost_multiplier ,time_steps = time_steps, interval_minutes = interval_minutes,use_first_stage_cost_to_second_stage_flag = use_first_stage_cost_to_second_stage_flag,\
                                           generator_down_reserve_cost_multiplier  = generator_down_reserve_cost_multiplier, load_power_available_multiplier_dict = load_power_available_multiplier_dict,\
                                           flat_regulation_cost_flag = flat_regulation_cost_flag, flat_regulation_cost = flat_regulation_cost,consider_only_committed_generator_flag = consider_only_committed_generator_flag,\
                                           ramp_percentage_dict = ramp_percentage_dict, load_curtail_cost_rate = load_curtail_cost_rate, wind_curtail_cost_rate = wind_curtail_cost_rate,\
                                           solar_curtail_cost_rate = solar_curtail_cost_rate, gen_curtail_cost_rate = gen_curtail_cost_rate, solar_gen_index_list = solar_gen_index_list,\
                                           wind_gen_expected_power_multiplier_dict = wind_gen_expected_power_multiplier_dict, load_expected_power_multiplier_dict = load_expected_power_multiplier_dict,\
                                            solar_gen_expected_power_multiplier_dict = solar_gen_expected_power_multiplier_dict)


            my_options = dict()
            # my_options['mipgap'] = 0
            # my_options["Crossover"] = 0
            # my_options["Method"] = 2 # 2 for barrier method, 1 for simplex method
            solver = SolverFactory('gurobi')  # solver initialization

            if time_limit_second_stage_flag == True:  # set to time limit if flag is True
                solver.options['TimeLimit'] = time_limit_second_stage

            start_time = time.time()
            results2 = solver.solve(model2, tee=second_stage_tee, options=my_options, warmstart=warm_start_second_stage)
            end_time = time.time()
            second_stage_time_list_gross.append(end_time - start_time)
            second_stage_time_list.append(results2.solver.Time)

            # getting dual
            dual_slope = {}
            for gen, t in model2.Gen_index_exc_wind_solar * model2.Time_index:
                dual_slope[gen, t] = model2.dual[model2.stage_linking_constraint[gen, t]]


            # just to replica of left hand slope concept as given model does ot work if positive dual variable is present like how it was working when negative dual variable is realized.
            if replica_left_hand_slope_flag:
                for key  in dual_slope.keys():
                    gen_index = key[0]
                    if dual_slope[key] > 0 and stage1_gen_dispatch_solutions[key] == max(gen_decision_space_dict[gen_index])-3: # this max part is added later just to see.
                        if  stage1_gen_dispatch_solutions[key] > 1:
                            stage1_gen_dispatch_solutions[key] = stage1_gen_dispatch_solutions[key] - 1


            # getting alpha
            alpha = alpha_update(iteration_count=iteration_count, numerator_coefficient=numerator_coefficient, denominator_coefficient=denominator_coefficient)

            # slope update
            second_stage_obj_value = model2.second_stage_objective() # useful to implement spar-obj algorithm

            value_function_slope_pre_projection = slope_update(stage1_gen_dispatch_solutions=stage1_gen_dispatch_solutions, dual_slope=dual_slope,\
                                                               value_function_slope=value_function_slope, alpha=alpha, include_spar_obj_algorithm_flag = include_spar_obj_algorithm_flag,\
                                                               second_stage_obj_value = second_stage_obj_value, value_function_cost = value_function_cost)  # pre projection

            # Post projection i.e. convexification
            value_function_slope_post_projection = projection_all(model2 = model2, gen_decision_space_dict = gen_decision_space_dict,\
                                                                  value_function_slope_pre_projection = value_function_slope_pre_projection,\
                                                                  stage1_gen_dispatch_solutions = stage1_gen_dispatch_solutions, maximum_slope =maximum_slope)
            value_function_slope = deepcopy(value_function_slope_post_projection)



            # just for checking whether slope saturates or not.
            if any(num <= - maximum_slope + 1 for num in [_ for _ in value_function_slope.values()]):
                print("saturated")

            # value function cost update
            value_function_cost = value_function_cost_update(model2 = model2,gen_decision_space_dict = gen_decision_space_dict,\
                                                             value_function_slope_post_projection = value_function_slope_post_projection)

            # saving results
            try:
                vfa_simulated_first_stage_cost_collection.append(model1.first_stage_objective())  # for actual optimization in first stage
            except:  # when random iteration is done
                vfa_simulated_first_stage_cost_collection.append(0)

            for gen, t in model1.Gen_index * model1.Time_index:
                vfa_gen_dispatch_decisions_collections[gen, t].append(model1.gen_Pg_ss[gen, t])  # DG decisions wrt iteration


            # just to check whether EF produces the same result  or not. Warning !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            # gen_dispatch_file_path_EF = r"C:\Users\shishir\Downloads\ef_first_stage_solutions_start_time_19399_dispatch_horizon_1_wind_default.pkl"
            # with open(gen_dispatch_file_path_EF, "rb") as file:
            #     stage1_gen_dispatch_solutions = pickle.load(file)
            # # since the file contains absolute value, we need resoluted value.
            # stage1_gen_dispatch_solutions_replica = {(gen, t): stage1_gen_dispatch_solutions[gen, t] / gen_decision_resolution[gen] for (gen, t) in model1.Gen_exc_wind_solar_time_index}


            if (only_last_iteration_actual_value_function_cost_calculate) and (iteration_count == total_number_iterations - 1):  # calculates actual cost oly at last iteration to compare cost approximated by vfa and actual cost for the given decisions made by vfa

                first_stage_cost, second_stage_expected_cost = actual_first_stage_cost_calc(model1 = model1, gen_decision_resolution = gen_decision_resolution, scenarios_index_list=scenarios_index_list, wind_scenarios_dict=wind_scenarios_dict, load_scenarios_dict=load_scenarios_dict, \
                                             solar_scenarios_dict=solar_scenarios_dict, stage1_gen_dispatch_solutions= stage1_gen_dispatch_solutions_replica, bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df, \
                                             branch_df=branch_df, interval_minutes=interval_minutes, load_curtail_cost_rate=load_curtail_cost_rate, wind_curtail_cost_rate=wind_curtail_cost_rate, \
                                             solar_curtail_cost_rate=solar_curtail_cost_rate, gen_curtail_cost_rate=gen_curtail_cost_rate, time_steps=time_steps, wind_gen_index_list=wind_gen_index_list, \
                                             solar_gen_index_list=solar_gen_index_list, baseMVA=baseMVA, ramp_percentage_dict=ramp_percentage_dict, \
                                             consider_only_committed_generator_flag=consider_only_committed_generator_flag, \
                                             wind_power_available_multiplier_dict=wind_power_available_multiplier_dict, load_power_available_multiplier_dict=load_power_available_multiplier_dict, \
                                             solar_power_available_multiplier_dict=solar_power_available_multiplier_dict, warm_start_second_stage=warm_start_second_stage, \
                                             generator_up_reserve_cost_multiplier=generator_up_reserve_cost_multiplier, generator_down_reserve_cost_multiplier=generator_down_reserve_cost_multiplier, \
                                             flat_regulation_cost_flag=flat_regulation_cost_flag, flat_regulation_cost=flat_regulation_cost, use_first_stage_cost_to_second_stage_flag = use_first_stage_cost_to_second_stage_flag, \
                                             wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict,\
                                             load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, \
                                             solar_gen_expected_power_multiplier_dict=solar_gen_expected_power_multiplier_dict)


                vfa_actual_first_stage_cost_collection.append(first_stage_cost + second_stage_expected_cost)
                # kept here because to make same size as that for actual to plot
                # vfa_simulated_first_stage_cost_collection.append(model1.first_stage_objective() + zero_investment_cost)  # for actual optimization in first stage



            elif not only_last_iteration_actual_value_function_cost_calculate: # or iteration_count in [100,150,200]:  # calculates in every 10th iteration

                first_stage_cost, second_stage_expected_cost = actual_first_stage_cost_calc(model1 = model1, gen_decision_resolution = gen_decision_resolution, scenarios_index_list=scenarios_index_list, wind_scenarios_dict=wind_scenarios_dict, load_scenarios_dict=load_scenarios_dict,\
                                             solar_scenarios_dict=solar_scenarios_dict, stage1_gen_dispatch_solutions= stage1_gen_dispatch_solutions_replica, bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df,\
                                             branch_df=branch_df, interval_minutes=interval_minutes, load_curtail_cost_rate=load_curtail_cost_rate, wind_curtail_cost_rate=wind_curtail_cost_rate, \
                                             solar_curtail_cost_rate=solar_curtail_cost_rate, gen_curtail_cost_rate=gen_curtail_cost_rate, time_steps=time_steps, wind_gen_index_list=wind_gen_index_list,\
                                             solar_gen_index_list=solar_gen_index_list, baseMVA=baseMVA, ramp_percentage_dict=ramp_percentage_dict,\
                                             consider_only_committed_generator_flag=consider_only_committed_generator_flag, \
                                             wind_power_available_multiplier_dict=wind_power_available_multiplier_dict, load_power_available_multiplier_dict=load_power_available_multiplier_dict,\
                                             solar_power_available_multiplier_dict=solar_power_available_multiplier_dict, warm_start_second_stage=warm_start_second_stage, \
                                             generator_up_reserve_cost_multiplier=generator_up_reserve_cost_multiplier, generator_down_reserve_cost_multiplier=generator_down_reserve_cost_multiplier,\
                                             flat_regulation_cost_flag=flat_regulation_cost_flag, flat_regulation_cost=flat_regulation_cost, use_first_stage_cost_to_second_stage_flag = use_first_stage_cost_to_second_stage_flag, \
                                             wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict, \
                                             load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, \
                                             solar_gen_expected_power_multiplier_dict=solar_gen_expected_power_multiplier_dict)

                vfa_actual_first_stage_cost_collection.append(round(first_stage_cost + second_stage_expected_cost,2))


            if LB_calculate_flag and (iteration_count == total_number_iterations - 1):  # calculating lower bound after vfa is completed, passing scenarios_observed_so_far
                first_stage_cost, second_stage_expected_cost = actual_first_stage_cost_calc(model1=model1, gen_decision_resolution=gen_decision_resolution, scenarios_index_list=scenarios_observed_so_far, wind_scenarios_dict=wind_scenarios_dict, load_scenarios_dict=load_scenarios_dict, \
                                                                                            solar_scenarios_dict=solar_scenarios_dict, stage1_gen_dispatch_solutions=stage1_gen_dispatch_solutions_replica, bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df, \
                                                                                            branch_df=branch_df, interval_minutes=interval_minutes, load_curtail_cost_rate=load_curtail_cost_rate, wind_curtail_cost_rate=wind_curtail_cost_rate, \
                                                                                            solar_curtail_cost_rate=solar_curtail_cost_rate, gen_curtail_cost_rate=gen_curtail_cost_rate, time_steps=time_steps, wind_gen_index_list=wind_gen_index_list, \
                                                                                            solar_gen_index_list=solar_gen_index_list, baseMVA=baseMVA, ramp_percentage_dict=ramp_percentage_dict, \
                                                                                            consider_only_committed_generator_flag=consider_only_committed_generator_flag, \
                                                                                            wind_power_available_multiplier_dict=wind_power_available_multiplier_dict, load_power_available_multiplier_dict=load_power_available_multiplier_dict, \
                                                                                            solar_power_available_multiplier_dict=solar_power_available_multiplier_dict, warm_start_second_stage=warm_start_second_stage, \
                                                                                            generator_up_reserve_cost_multiplier=generator_up_reserve_cost_multiplier, generator_down_reserve_cost_multiplier=generator_down_reserve_cost_multiplier, \
                                                                                            flat_regulation_cost_flag=flat_regulation_cost_flag, flat_regulation_cost=flat_regulation_cost, use_first_stage_cost_to_second_stage_flag=use_first_stage_cost_to_second_stage_flag, \
                                                                                            wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict, \
                                                                                            load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, \
                                                                                            solar_gen_expected_power_multiplier_dict=solar_gen_expected_power_multiplier_dict)


                # bounds storing
                bounds_dict["LB"].append(first_stage_cost + second_stage_expected_cost)
            bounds_dict["UB"].append( vfa_actual_first_stage_cost_collection[-1])  # last value
            # print("seed number - vfa actual cost", seed_number, vfa_actual_first_stage_cost_collection)

        seed_number_objective_value[seed_number] = vfa_actual_first_stage_cost_collection # storing objective function with seed number


        # print("first stage cost at last iteration", first_stage_cost) # actual cost
        # print("second stage expected cost at last iteration", second_stage_expected_cost) # actual cost
        # print("vfa actual cost", vfa_actual_first_stage_cost_collection)
        # print("vfa simulated cost", vfa_simulated_first_stage_cost_collection)
        # print("first stage cost only", model1.first_stage_objective() - sum([model1.obj_epi_graph_variable_ss[g,t]() for (g,t) in  model1.Gen_exc_wind_solar_time_index]))
        # print("first stage time", sum(first_stage_time_list))
        # print("second stage time", sum(second_stage_time_list))
        # print("gross first stage time", first_stage_time_list_gross)
        # print("gross second stage time", second_stage_time_list_gross)


    print("objective value collections with seed", seed_number_objective_value, flush = True)


    #saving value function cost file warning !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    # with open(f"{results_dir}/value_function_cost_collections_seed_{seed_number}.pkl", "wb") as f:
    #     pickle.dump(vfa_function_cost_collections, f)
    # with open(f"{results_dir}/value_function_slope_collections_seed_{seed_number}.pkl", "wb") as f:
    #     pickle.dump(vfa_function_slope_collections, f)
    #
    # with open(f"{results_dir}/vfa_actual_obj_cost_collections_seed_{seed_number}.pkl", "wb") as f:
    #     pickle.dump(vfa_actual_first_stage_cost_collection, f)
    #
    # with open(f"{results_dir}/vfa_simulated_obj_cost_collections_seed_{seed_number}.pkl", "wb") as f:
    #     pickle.dump(vfa_simulated_first_stage_cost_collection, f)

    with open(f"{results_dir}/vfa_LB_UB_seed_{seed_number}.pkl", "wb") as f:
        pickle.dump(bounds_dict, f)




if __name__ == "__main__":
    with Pool(10) as pool:
        result = pool.map(parallel_run_seed,range(1,20))


