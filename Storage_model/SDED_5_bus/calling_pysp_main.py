import os
import pyomo.pysp.util.rapper as rapper
from pyomo.environ import *
import main
import pandas as pd

stsolver = rapper.StochSolver("main.py")

sopts = dict()
# sopts["Presolve"] = 0
# sopts["Heuristics"] = 0
# sopts["mipgap"] = 0.0005
# sopts["FeasibilityTol"] = 1e-8
# sopts["ScaleFlag"] = 1
ef_sol = stsolver.solve_ef("gurobi", sopts=sopts, tee=True)
# ef_sol = stsolver.solve_ph("gurobi", default_rho=1) # for ph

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

# getting expected cost
expected_cost = stsolver.root_E_obj()
print("The expected objective value is", expected_cost)

# first_stage_solutions = dict(stsolver.root_Var_solution())

## print first stage solution  for generation dispatch ##
# print(stsolver.ef_instance.scenario_1.gen_Pg_ss.display())

# getting results for stochatic model
gen_Pg_ss_dict = {} # generation
for time_index in stsolver.ef_instance.scenario_1.Time_index:
    for bus_index in stsolver.ef_instance.scenario_1.Gen_index:
        gen_Pg_ss_dict[bus_index, time_index] = stsolver.ef_instance.scenario_1.gen_Pg_ss[bus_index, time_index].value


# converting to pandas data frame
# Convert the dictionary to a pandas DataFrame
gen_Pg_ss_df = pd.DataFrame.from_dict(gen_Pg_ss_dict, orient='index', columns=['Generation Power'])
# Reset the index to separate bus_index and time_index into columns
gen_Pg_ss_df.index = pd.MultiIndex.from_tuples(gen_Pg_ss_df.index, names=['Gen Index', 'Time Index'])
gen_Pg_ss_df = gen_Pg_ss_df.reset_index()

print("Generation Power of first stage at each bus at each time step")
print(gen_Pg_ss_df)

1+1