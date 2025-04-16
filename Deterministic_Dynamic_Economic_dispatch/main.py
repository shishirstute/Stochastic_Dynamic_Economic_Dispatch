import os
import pandas as pd
from scipy.io import loadmat
import networkx as nx
import math
import numpy as np
from pyomo.environ import *


from functions_list1 import *

# inputs
test_case_name = "IEEE_5_bus"

# path arrangements
current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)

test_case_file_path_mat = current_working_dir + f"\\..\\Data\\Test_case\\{test_case_name}.mat"

# calling function to get require data in pandas data frame
bus_df, gen_df, gen_cost_df, branch_df, baseMVA = get_test_data(test_case_file_path_mat = test_case_file_path_mat)


#parameters
scenario_number = 5 # number of scenarios
ramp_percentage = 1 # ramping percentage for all generatioor is assumed same , can be changed later.
hours_ahead =  2/ 4 # how much hour you want to look ahead, 1/4 means 15 minutes
interval_minutes = 15
gen_up_reserve_cost_rate = 100 # cost rate for up reserve per MW, can be dictionary as well with pyomo generator index: value
gen_down_reserve_cost_rate = 100 # cost rate for down reserve per MW, can be dictionary as well with pyomo generator index: value
load_curtail_cost_rate = 1000 # cost rate for load curtailment per MW
wind_curtail_cost_rate = 500   # cost rate for wind curtailment per MW

# wind power plant
wind_gen_index_list = [3] # pyomo index actually for wind power plant, mae it more general later.


scenarios_file_path = current_working_dir + f"\\..\\Data\\ERCOT_data\\scenarios_data\\scenarios_{scenario_number}\\"

# will obtain multiplier for load, wind for each bus for each time for each scenario i.e. {scenario:{(bus_ind, time_idx):value}
load_scenarios_dict, wind_scenarios_dict, solar_scenarios_dict = scenarios_generator(scenarios_file_path, hours_ahead, interval_minutes, bus_df)


wind_gen_expected_power_multiplier_dict = wind_scenarios_dict['scenario_0'] # scenario_0 is expected value
load_expected_power_multiplier_dict = load_scenarios_dict['scenario_0'] # scenario_0 is expected value

time_steps = int(hours_ahead * 60 / interval_minutes)

    ### first stage calling to create model ####
model = first_stage_model(bus_df = bus_df, gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = branch_df,\
                            baseMVA = baseMVA, wind_gen_index_list = wind_gen_index_list, wind_gen_expected_power_multiplier_dict = wind_gen_expected_power_multiplier_dict,\
                          time_steps = time_steps, load_expected_power_multiplier_dict = load_expected_power_multiplier_dict, interval_minutes = interval_minutes,\
                          ramp_percentage = ramp_percentage)
#
# ##################### second stage ################
#
# wind_power_available_multiplier_dict = {(3,0):1,(3,1):0.8} # {0:0.5} # multiplier
# time_index_available_load_multiplier_dict = {0:1, 1:1} # {0:1, 1:0.9} # multiplying each load in time period point

wind_power_available_multiplier_dict = wind_scenarios_dict['scenario_1']
load_power_available_multiplier_dict = load_scenarios_dict['scenario_1']

# #
model = second_stage_model(model = model, wind_power_available_multiplier_dict = wind_power_available_multiplier_dict, gen_up_reserve_cost_rate = gen_up_reserve_cost_rate,\
                           gen_down_reserve_cost_rate = gen_down_reserve_cost_rate, load_curtail_cost_rate = load_curtail_cost_rate,\
                           wind_curtail_cost_rate = wind_curtail_cost_rate, load_power_available_multiplier_dict = load_power_available_multiplier_dict)
#
model.objective_overall = Objective(expr  = model.objective_cost_ss + model.objective_function_second_stage)


# useful static dispatch
#fixing generation to obtained values for previous time, requires when has to assume that generation level is this much at this time
# model.gen_Pg_ss[0,0].fix(40)
# model.gen_Pg_ss[1,0].fix(170)
# model.gen_Pg_ss[2,0].fix(34.01)
# model.gen_Pg_ss[4,0].fix(555.987)
# #

# model.objective_overall = Objective(expr  = model.objective_cost_ss)
solver = SolverFactory('gurobi')
solver.solve(model, tee = True)

print(model.gen_Pg_ss.display())
# print(model.wind_power_curtail.display())
# print(model.gen_Pg_plus.display())
# print(model.gen_Pg_minus.display())
# print(model.Pij_ss.display())
# print(model.P_load_curtail.display())
#
# print(model.gen_Pg_plus.display())
# print(model.gen_Pg_minus.display())

1+1