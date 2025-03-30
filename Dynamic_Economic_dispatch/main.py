import os
import pandas as pd
from scipy.io import loadmat
import networkx as nx
import math

from pyomo.environ import *

from functions_list import *

# inputs
test_case_name = "IEEE_118_bus"

# path arrangements
current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)

test_case_file_path_mat = current_working_dir + f"\\..\\Data\\Test_case\\{test_case_name}.mat"

bus_df, gen_df, gen_cost_df, branch_df, baseMVA = get_test_data(test_case_file_path_mat = test_case_file_path_mat)

    ### first stage calling to create model ####
model = first_stage_model(bus_df = bus_df, gen_df = gen_df, gen_cost_df = gen_cost_df, branch_df = gen_cost_df,\
                            baseMVA = baseMVA)

##################### second stage ################

# second stage parameters
model.gen_up_reserve_capacity = Param(model.Gen_index, initialize = model.power_bigM) # will replace later with values
model.gen_down_reserve_capacity = Param(model.Gen_index, initialize = model.power_bigM)
model.gen_up_cost_rate = Param(model.Gen_index, initialize = 1000) # initialize it with cost to increase generation
model.gen_down_cost_rate = Param(model.Gen_index, initialize = 1000) # initialize it with cost to reduce generation
model.P_curtail_cost_rate = Param( initialize = 10000)


######################## Declaring second stage pyomo variables #################

model.gen_Pg_plus = Var(model.Gen_index, within = NonNegativeReals)  # added generation from generator
model.gen_Pg_minus = Var(model.Gen_index, within = NonNegativeReals)  # added generation from generator
model.theta = Var(model.Bus_index, bounds = (-2 * math.pi, 2 * math.pi), within = Reals)
model.Pij = Var(model.Branch_index, bounds = (-model.line_rating_max, model.line_rating_max), within = Reals)
model.P_load_curtail = Var(model.Bus_index, within = NonNegativeReals)


                    ## Constraints ###

## power balance constraint###

def power_balance_constraint(model):
    G = model.G  # graph
    model.power_balance = ConstraintList()

    for bus_index in model.Bus_index:  # bus_index is pyomo bus index

        # find generators index connected to this bus
        generators_list = model.bus_generators_index_list[bus_index]  # generator list pyomo index
        actual_bus_number = model.pyomo_bus_index_to_actual_index[bus_index]
        actual_parent_bus_list = list(G.predecessors(actual_bus_number))
        actual_child_bus_list = list(G.successors(actual_bus_number))
        # parent_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_parent_bus_list] #getting corresponding pyomo bus index
        # child_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_child_bus_list]
        parent_line_index_list = [model.from_to_bus_To_pyomo_index[_, actual_bus_number] for _ in
                                  actual_parent_bus_list]  # from line pyomo line index
        child_line_index_list = [model.from_to_bus_To_pyomo_index[actual_bus_number, _] for _ in
                                 actual_child_bus_list]  # to line pyomo line index

        if generators_list is None:
            generators_list = []  # assign to empty ;ist if None to deal with error
        model.power_balance.add(
            sum(model.gen_Pg_ss[_] + model.gen_Pg_plus[_] - model.gen_Pg_minus[_] for _ in generators_list) \
            + sum(model.Pij[_] for _ in parent_line_index_list) == sum(model.Pij[_] \
                                                                       for _ in child_line_index_list) + model.P_load[
                bus_index] / model.baseMVA - model.P_load_curtail[bus_index] \
            + model.bus_conductance[bus_index] / model.baseMVA)
    return model


## generation limits constraints ##

# lower limits
def gen_lower_limit_rule(model, gen_index):  # lower limit
    return model.gen_Pg_ss[gen_index] - model.gen_Pg_minus[gen_index] >= model.gen_Pmin[gen_index] / model.baseMVA
# upper limits
def gen_upper_limit_rule(model, gen_index):  # upper limit
    return model.gen_Pg_ss[gen_index] + model.gen_Pg_plus[gen_index] <= model.gen_Pmax[gen_index] / model.baseMVA

## reserve/regulating limits constraints ###

def gen_res_plus_limit_rule(model, gen_index):  # lower limit
    return model.gen_Pg_plus[gen_index] <= model.gen_up_reserve_capacity[gen_index] / model.baseMVA

def gen_res_minus_limit_rule(model, gen_index):  # upper limit
    return model.gen_Pg_minus[gen_index] <= model.gen_down_reserve_capacity[gen_index] / model.baseMVA


# line limit constraint
def line_flow_calculation_const_rule(model, line_index):
    actual_from_bus_index = model.from_bus[line_index]
    actual_to_bus_index = model.to_bus[line_index]
    from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
    to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
    xij = model.branch_tap_ratio[line_index] * model.branch_x[line_index]
    return model.Pij[line_index] == (model.theta[from_bus_index] - model.theta[to_bus_index]) / xij


        #### Line rating constraint ######

def line_rating_lower_limit_rule(model, line_index):
    if model.branch_rating[line_index] == 0:
        return model.Pij[line_index] >= -model.line_rating_max
    else:
        return model.Pij[line_index] >= -model.branch_rating[line_index] / model.baseMVA

def line_rating_upper_limit_rule(model, line_index):
    if model.branch_rating[line_index] == 0:
        return model.Pij[line_index] <= model.line_rating_max
    else:
        return model.Pij[line_index] <= model.branch_rating[line_index] / model.baseMVA

# line angle difference limit

# lower limit
def line_angle_difference_lower_limit_rule(model, line_index):
    actual_from_bus_index = model.from_bus[line_index]
    actual_to_bus_index = model.to_bus[line_index]
    from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
    to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
    return (model.theta[from_bus_index] - model.theta[to_bus_index]) >= model.branch_min_angle[line_index]

# upper limit
def line_angle_difference_upper_limit_rule(model, line_index):
    actual_from_bus_index = model.from_bus[line_index]
    actual_to_bus_index = model.to_bus[line_index]
    from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
    to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
    return (model.theta[from_bus_index] - model.theta[to_bus_index]) <= model.branch_max_angle[line_index]

## Objective function ##

# for quadratic cost polynomial 2
def objective_function_rule(model):
    return sum(model.gen_Pg_plus[_]*model.gen_up_cost_rate[_] + model.gen_Pg_minus[_]*model.gen_down_cost_rate[_]\
               for _ in model.Gen_index) + sum(model.P_load_curtail[_]*model.P_curtail_cost_rate for _ in model.Bus_index)


model = power_balance_constraint(model = model)
model.gen_lower_limit_const = Constraint(model.Gen_index, rule=gen_lower_limit_rule)
model.gen_upper_limit_const = Constraint(model.Gen_index, rule=gen_upper_limit_rule)
model.gen_res_plus_limit_const = Constraint(model.Gen_index, rule=gen_res_plus_limit_rule)
model.gen_res_minus_limit_const = Constraint(model.Gen_index, rule=gen_res_minus_limit_rule)
model.line_flow_calculation_const = Constraint(model.Branch_index, rule=line_flow_calculation_const_rule)
model.line_rating_lower_const = Constraint(model.Branch_index, rule=line_rating_lower_limit_rule)
model.line_rating_upper_const = Constraint(model.Branch_index, rule=line_rating_upper_limit_rule)
model.line_angle_difference_lower_limit = Constraint(model.Branch_index,rule=line_angle_difference_lower_limit_rule)
model.line_angle_difference_lower_limit = Constraint(model.Branch_index,rule=line_angle_difference_lower_limit_rule)

# objective function calling
model.objective_function_second_stage = Expression(rule = objective_function_rule)



solver = SolverFactory('gurobi')
solver.solve(model, tee = True)


1+1