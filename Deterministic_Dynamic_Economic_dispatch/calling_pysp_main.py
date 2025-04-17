import os
import pyomo.pysp.util.rapper as rapper
from pyomo.environ import *
import main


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

first_stage_solutions = dict(stsolver.root_Var_solution())

## print first stage solution  for generation dispatch ##
print(stsolver.ef_instance.scenario_1.gen_Pg_ss.display())