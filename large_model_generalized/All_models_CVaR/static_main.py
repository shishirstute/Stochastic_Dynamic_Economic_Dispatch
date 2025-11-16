import os
import pandas as pd
from scipy.io import loadmat
import networkx as nx
import math
import numpy as np
from pyomo.environ import *


from functions_list1 import *
from parameters_data import * # note that all parameters are imported from parameters_data.py file

static = False

for time_steps in range(int(hours_ahead * 60 / interval_minutes)):
    time_steps = time_steps + 1 # +1 as it is number of time_steps
### first stage calling to create model ####
    model = first_stage_model_static_dynamic(bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df, branch_df=branch_df, \
                              baseMVA=baseMVA, wind_gen_index_list=wind_gen_index_list, wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict, \
                              time_steps=time_steps, load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, interval_minutes=interval_minutes, \
                              ramp_percentage_dict=ramp_percentage_dict,reserve_cost_multiplier = reserve_cost_multiplier,\
                                     load_curtail_cost_rate = load_curtail_cost_rate, wind_curtail_cost_rate = wind_curtail_cost_rate)

    model.objective_overall = Objective(expr=model.first_stage_objective)
    if time_steps == 1: # if number of time_steps is 1, pass
        pass
    else:
        # fixing generation from last time step
        for bus_index, time_index in gen_Pg_ss_dict.keys():
            model.gen_Pg_ss[bus_index, time_index].fix(gen_Pg_ss_dict[bus_index, time_index])

    solver = SolverFactory('gurobi')
    solver.solve(model, tee=True)

    # getting results for non-stochatic model
    gen_Pg_ss_dict = {}
    gen_reserve_ss_dict = {}
    load_total_ss_dict = {}
    load_curtail_ss_dict = {}
    wind_curtail_ss_dict = {}
    for time_index in model.Time_index:
        load_curtail_ss_dict[time_index] = 0
        wind_curtail_ss_dict[time_index] = 0
        for bus_index in model.Gen_index:
            gen_Pg_ss_dict[bus_index, time_index] = model.gen_Pg_ss[bus_index, time_index].value
            gen_reserve_ss_dict[bus_index, time_index] = model.gen_reserve_ss[bus_index, time_index].value
            load_curtail_ss_dict[time_index] += model.load_curtail_ss[bus_index, time_index].value
            try: # all indices are not wind so,
                wind_curtail_ss_dict[time_index] += model.wind_curtail_ss[bus_index, time_index].value
            except:
                None

        load_total_ss_dict[time_index] = model.total_load[time_index]


# getting dispatch cost of each time step
dispatch_cost = {}
for time_index in model.Time_index:
    dispatch_cost[time_index] = sum(model.gen_cost[_][0] * model.gen_Pg_ss[_, time_index]() ** 2 + model.gen_cost[_][1] * model.gen_Pg_ss[_,time_index]() \
                       + model.gen_cost[_][2]  + model.reserve_cost_multiplier*model.gen_cost[_][1] * model.gen_reserve_ss[_,time_index]() \
                       for _ in model.Gen_index_exc_wind) + sum(model.load_curtail_ss[_,time_index]()*model.load_curtail_cost_rate for _ in model.Bus_index) + sum(model.wind_curtail_ss[_,time_index]()*model.wind_curtail_cost_rate\
                                                                                                                                                                  for _ in model.wind_Gen_index)


# geting line flows
line_Pij_ss_dict = {}
for branch_index in model.Branch_index:
    for time_index in model.Time_index:
        line_Pij_ss_dict[branch_index, time_index] = model.Pij_ss[branch_index, time_index].value

# converting to pandas data frame
# Convert the dictionary to a pandas DataFrame
gen_Pg_ss_df = pd.DataFrame.from_dict(gen_Pg_ss_dict, orient='index', columns=['Generation Power'])
# Reset the index to separate bus_index and time_index into columns
gen_Pg_ss_df.index = pd.MultiIndex.from_tuples(gen_Pg_ss_df.index, names=['Gen Index', 'Time Index'])
gen_Pg_ss_df = gen_Pg_ss_df.reset_index()

# reserve power
gen_reserve_ss_df = pd.DataFrame.from_dict(gen_reserve_ss_dict, orient='index', columns=['Reserve Power'])
# Reset the index to separate bus_index and time_index into columns
gen_reserve_ss_df.index = pd.MultiIndex.from_tuples(gen_reserve_ss_df.index, names=['Gen Index', 'Time Index'])
gen_reserve_ss_df = gen_reserve_ss_df.reset_index()

# line flow
line_Pij_ss_df = pd.DataFrame.from_dict(line_Pij_ss_dict, orient='index', columns=['Line Flow'])
# Reset the index to separate bus_index and time_index into columns
line_Pij_ss_df.index = pd.MultiIndex.from_tuples(line_Pij_ss_df.index, names=['Branch Index', 'Time Index'])
line_Pij_ss_df = line_Pij_ss_df.reset_index()

print("Generation Power at each bus at each time step")
print(gen_Pg_ss_df)
print("Reserve Power at each bus at each time step")
print(gen_reserve_ss_df)
# print("Line Flow at each branch at each time step")
# print(line_Pij_ss_df)
print("Total load in system in time step", load_total_ss_dict)
print("Load curtailment  at each time step", load_curtail_ss_dict)
print("Wind curtailment  at each time step", wind_curtail_ss_dict)
print("Dispatch cost at each time step", dispatch_cost)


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