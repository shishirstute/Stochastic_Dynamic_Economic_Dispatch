import os
import pyomo.pysp.util.rapper as rapper
from pyomo.environ import *
import pandas as pd
import pickle
import time


from parameters_data import *


method_solve = "EF" #"PH", "EF"
save_solutions = True # if True, will save first stage solutions in a file, even if this is true, see lines below whether commented or not for saving.


for time_interval in range (4,5,1): #range (3,9,3): # saving number in temporary file

    with open("temp.txt", "w") as f:
        f.write(str(time_interval))  # convert number to string before writing

    import main # importing main.py which contains the model

    start_time_inc_model = time.time()
    # starting time index
    stsolver = rapper.StochSolver("main.py")

    # EF method
    sopts = dict()
    # sopts["Presolve"] = 2
    sopts["Crossover"] = 0
    # sopts["Heuristics"] = 0
    # sopts["mipgap"] = 0.0005
    # sopts["FeasibilityTol"] = 1e-8
    # sopts["ScaleFlag"] = 1
    if method_solve == "EF":
        start_time_exc_model = time.time()
        ef_sol = stsolver.solve_ef("gurobi", sopts=sopts, tee=True)
        # getting expected cost

        expected_cost = stsolver.root_E_obj()
        end_time = time.time()
        print("Including model construction, time is ", end_time - start_time_inc_model, "seconds")
        print("excluding model construction, time is ", end_time - start_time_exc_model, "seconds")
        print("The total weighted objective value is", round(expected_cost,1))

        # first stage objective
        print("The first stage objective value is", round(value(stsolver.ef_instance.scenario_1.first_stage_objective),1))

        # getting VaR, CVaR and expected values.
        # stsolver.ef_instance.scenario_1.VaR_constraint.pprint()
        print("The VaR value is", round(stsolver.ef_instance.scenario_1.eta_ss.value,1))

        # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!please see below carefully whether first stage obj is trasnfered to second stage
        # getting expected value of cost
        obj_cost_list = [value(getattr(stsolver.ef_instance, f"scenario_{i}").second_stage_cost) for i in range(1, 51)]  # getting objective value for each scenario for expected cost
        # obj_cost_list = [value(getattr(stsolver.ef_instance, f"scenario_{i}").second_stage_cost) + value(getattr(stsolver.ef_instance, f"scenario_{i}").first_stage_objective) for i in range(1, 51)]  # if first stage objective function is transfered to second stage
        print("The expected second stage cost is", round(sum(obj_cost_list)/len(obj_cost_list),1))
        # getting CVaR value
        CVaR_values_list = [value(getattr(stsolver.ef_instance, f"scenario_{i}").CVaR) for i in range(1, 51)]  # getting CVaR value associated with each scenario
        actual_CVaR = sum(CVaR_values_list)/len(CVaR_values_list)
        print("The CVaR value is", round(actual_CVaR,1))


    if method_solve == "PH":
        # phopts = dict()
        # phopts["verbose"] = True

        start_time_exc_model = time.time()
        # PH method
        ph = stsolver.solve_ph("gurobi", default_rho=1) # for ph

        # for pyro
        # ph = stsolver.solve_ph(
        #     solver="gurobi",
        #     default_rho=1,
        #     solver_manager="pyro"  # 🚀 creates dispatcher object in name server
        # )
        # getting expected cost

        expected_cost = stsolver.root_E_obj()
        end_time = time.time()
        print("Including model construction, time is ", end_time - start_time_inc_model, "seconds")
        print("excluding model construction, time is ", end_time - start_time_exc_model, "seconds")

        # obj, xhat = ph.compute_and_report_inner_bound_using_xhat()

        # getting objective value in PH
        # getting objective value
        total_objective = 0
        for scenario in ph._scenario_tree.scenarios:
            instance = scenario._instance  # Pyomo ConcreteModel for this scenario
            scenario_prob = scenario.probability

            # Get the active objective function
            obj = next(instance.component_data_objects(ctype=Objective, active=True))

            # Multiply by scenario probability (for expected value)
            weighted_obj = value(obj) * scenario_prob
            total_objective += weighted_obj
        print(f"\n Total objective value (expected cost): {total_objective:.4f}")



    ## getting expected cost
    #print(stsolver.root_E_obj())

    # getting first stage solution

    #generator_obj_for_soln =  stsolver.root_Var_solution()

    # getting extended model instance
    #master_instance = stsolver.ef_instance

    # getting sparticular scenario model
    #scenario1 = stsolver.ef_instance.scenario1

    # getting some particular constraint from particular scenario
    #stsolver.ef_instance.scenario0.P_injection_constraint['11'].pprint()

    # gettinf scenario parameters of particular scenario name
    #stsolver.ef_instance.scenario0.scenario_chosen.display()


    # first_stage_solutions = dict(stsolver.root_Var_solution())

    ## print first stage solution  for generation dispatch ##
    # print(stsolver.ef_instance.scenario_1.gen_Pg_ss.display())

    # getting results for stochatic model
    if (save_solutions == True) and (method_solve == "EF"):
        gen_Pg_ss_dict = {} # generation
        for time_index in stsolver.ef_instance.scenario_1.Time_index:
            for bus_index in stsolver.ef_instance.scenario_1.Gen_index:
                gen_Pg_ss_dict[bus_index, time_index] = stsolver.ef_instance.scenario_1.gen_Pg_ss[bus_index, time_index].value

        print(gen_Pg_ss_dict) # uncomment when you want to print generator dispatch for each period.
        # uncomment this line when trying to do SSED
        # with open(f"ef_first_stage_solutions_start_time_{starting_time_index}_dispatch_horizon_8_wind_normal_7000_bus.pkl", "wb") as f:
        #     pickle.dump(gen_Pg_ss_dict, f)

        obj_vals = [value(getattr(stsolver.ef_instance, f"scenario_{i}").second_stage_objective) for i in range(1, 51)] # getting objective value for each scenario

        # getting value of certain expression in first stage
        # expression_value = value(sum(
        #     stsolver.ef_instance.scenario_1.gen_curtail_ss[g, t] * stsolver.ef_instance.scenario_1.gen_curtail_cost_rate for g in stsolver.ef_instance.scenario_1.Gen_index_exc_wind_solar for t in
        #     stsolver.ef_instance.scenario_1.Time_index) + sum(
        #     stsolver.ef_instance.scenario_1.load_curtail_ss[i, t] * stsolver.ef_instance.scenario_1.load_curtail_cost_rate for i in stsolver.ef_instance.scenario_1.Bus_index for t in
        #     stsolver.ef_instance.scenario_1.Time_index) + sum(
        #     stsolver.ef_instance.scenario_1.wind_curtail_ss[g, t] * stsolver.ef_instance.scenario_1.wind_curtail_cost_rate for g in stsolver.ef_instance.scenario_1.wind_Gen_index for t in
        #     stsolver.ef_instance.scenario_1.Time_index) + sum(
        #     stsolver.ef_instance.scenario_1.solar_curtail_ss[g, t] * stsolver.ef_instance.scenario_1.solar_curtail_cost_rate for g in stsolver.ef_instance.scenario_1.solar_Gen_index for t in
        #     stsolver.ef_instance.scenario_1.Time_index))
        # for saving ef solutons
        with open(f"{results_dir}/ef_first_stage_solutions_start_time_{starting_time_index}.pkl", "wb") as f:
            pickle.dump(gen_Pg_ss_dict, f)

        # print(gen_Pg_ss_dict)

    if (save_solutions == True) and (method_solve == "PH"):
        gen_Pg_ss_dict = {}  # generation
        for time_index in main.model.Time_index:
            for bus_index in main.model.Gen_index:
                gen_Pg_ss_dict[bus_index, time_index] = 0
                for scenario in ph._scenario_tree.scenarios:
                    instance = scenario._instance  # Pyomo ConcreteModel for this scenario
                    scenario_prob = scenario.probability
                    # Get the active objective function
                    gen_Pg_ss_dict[bus_index, time_index] += scenario_prob * value(instance.gen_Pg_ss[bus_index, time_index])

        with open(f"{results_dir}/ph_first_stage_solutions_start_time_{starting_time_index}.pkl", "wb") as f:
            pickle.dump(gen_Pg_ss_dict, f)

    # # converting to pandas data frame
    # # Convert the dictionary to a pandas DataFrame
    # gen_Pg_ss_df = pd.DataFrame.from_dict(gen_Pg_ss_dict, orient='index', columns=['Generation Power'])
    # # Reset the index to separate bus_index and time_index into columns
    # gen_Pg_ss_df.index = pd.MultiIndex.from_tuples(gen_Pg_ss_df.index, names=['Gen Index', 'Time Index'])
    # gen_Pg_ss_df = gen_Pg_ss_df.reset_index()
    #
    # print("Generation Power of first stage at each bus at each time step")
    # print(gen_Pg_ss_df)

    1+1