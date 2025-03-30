import os
import pandas as pd
from scipy.io import loadmat
import networkx as nx
import math

from pyomo.environ import *

from functions_list import *

# inputs
test_case_name = "IEEE_5_bus"

# path arrangements
current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)

test_case_file_path_mat = current_working_dir + f"\\..\\Data\\Test_case\\{test_case_name}.mat"

bus_df, gen_df, gen_cost_df, branch_df, baseMVA = get_test_data(test_case_file_path_mat = test_case_file_path_mat)

wind_gen_index_list = [3] # pyomo index actually
wind_gen_expected_power_dict = {3:0} # {0:0.5}

    ### first stage calling to create model ####
model = first_stage_model(bus_df = bus_df, gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = branch_df,\
                            baseMVA = baseMVA, wind_gen_index_list = wind_gen_index_list, wind_gen_expected_power_dict = wind_gen_expected_power_dict)
#
# ##################### second stage ################

wind_power_available_dict = {3:20} # {0:0.5}


model = second_stage_model(model = model, wind_power_available_dict = wind_power_available_dict)
#
model.objective_overall = Objective(expr  = model.objective_cost_ss + model.objective_function_second_stage)
# model.objective_overall = Objective(expr  = model.objective_cost_ss)
solver = SolverFactory('gurobi')
solver.solve(model, tee = True)

print(model.gen_Pg_ss.display())
print(model.wind_power_curtail.display())
print(model.gen_Pg_plus.display())
print(model.gen_Pg_minus.display())
print(model.Pij.display())
print(model.P_load_curtail.display())
#


1+1