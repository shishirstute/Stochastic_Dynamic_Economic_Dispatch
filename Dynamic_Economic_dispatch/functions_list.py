import os
import pandas as pd
from scipy.io import loadmat
from pyomo.environ import *
import math
import networkx as nx

def get_test_data(test_case_file_path_mat = None):
    mat_data = loadmat(test_case_file_path_mat)

    mpc = mat_data["mpc"]
    baseMVA = mpc["baseMVA"][0][0][0][0]
    bus_data = mpc["bus"][0][0]
    gen_data = mpc["gen"][0][0]
    branch_data = mpc["branch"][0][0]
    gen_cost_data = mpc["gencost"][0][0]
    try:
        bus_name = mpc["bus_name"][0][0]
    except:
        None



    ## bus data formats description
    '''Bus Data Format, note that in python, index is reduced by 1.
           1   bus number (positive integer)
           2   bus type
                   PQ bus          = 1
                   PV bus          = 2
                   reference bus   = 3
                   isolated bus    = 4
           3   Pd, real power demand (MW)
           4   Qd, reactive power demand (MVAr)
           5   Gs, shunt conductance (MW demanded at V = 1.0 p.u.)
           6   Bs, shunt susceptance (MVAr injected at V = 1.0 p.u.)
           7   area number, (positive integer)
           8   Vm, voltage magnitude (p.u.)
           9   Va, voltage angle (degrees)
       (-)     (bus name)
           10  baseKV, base voltage (kV)
           11  zone, loss zone (positive integer)
       (+) 12  maxVm, maximum voltage magnitude (p.u.)
       (+) 13  minVm, minimum voltage magnitude (p.u.)'''

    ## required data fetching in pandas data frame
    bus_df = pd.DataFrame()
    bus_df["bus_number"] = bus_data[:,0]
    bus_df["bus_type"] = bus_data[:,1]
    bus_df["Pd"] = bus_data[:,2]
    bus_df["Qd"] = bus_data[:,3]
    bus_df["Gs"] = bus_data[:,4]
    bus_df["Bs"] = bus_data[:,5]
    bus_df["Vm"] = bus_data[:,7]
    bus_df["Va"] = bus_data[:,8]
    bus_df["V_base"] = bus_data[:,9]
    bus_df["V_max"] = bus_data[:,11]
    bus_df["V_min"] = bus_data[:,12]
    bus_df.insert(0, "py_index", bus_df.index)
    # bus_df["py_index"] = bus_df.index

    try:
        bus_df["bus_name"] = bus_name[:]
    except:
        None

    # generator data formats description

    ''' Generator Data Format
           1   bus number
       (-)     (machine identifier, 0-9, A-Z)
           2   Pg, real power output (MW)
           3   Qg, reactive power output (MVAr)
           4   Qmax, maximum reactive power output (MVAr)
           5   Qmin, minimum reactive power output (MVAr)
           6   Vg, voltage magnitude setpoint (p.u.)
       (-)     (remote controlled bus index)
           7   mBase, total MVA base of this machine, defaults to baseMVA
       (-)     (machine impedance, p.u. on mBase)
       (-)     (step up transformer impedance, p.u. on mBase)
       (-)     (step up transformer off nominal turns ratio)
           8   status,  >  0 - machine in service
                        <= 0 - machine out of service
       (-)     (% of total VAr's to come from this gen in order to hold V at
                   remote bus controlled by several generators)
           9   Pmax, maximum real power output (MW)
           10  Pmin, minimum real power output (MW)
       (2) 11  Pc1, lower real power output of PQ capability curve (MW)
       (2) 12  Pc2, upper real power output of PQ capability curve (MW)
       (2) 13  Qc1min, minimum reactive power output at Pc1 (MVAr)
       (2) 14  Qc1max, maximum reactive power output at Pc1 (MVAr)
       (2) 15  Qc2min, minimum reactive power output at Pc2 (MVAr)
       (2) 16  Qc2max, maximum reactive power output at Pc2 (MVAr)
       (2) 17  ramp rate for load following/AGC (MW/min)
       (2) 18  ramp rate for 10 minute reserves (MW)
       (2) 19  ramp rate for 30 minute reserves (MW)
       (2) 20  ramp rate for reactive power (2 sec timescale) (MVAr/min)
       (2) 21  APF, area participation factor'''

    # required data fetching in pandas data frame
    gen_df = pd.DataFrame()
    gen_df["bus_number"] = gen_data[:,0]
    gen_df["Pg"] = gen_data[:,1]
    gen_df["Qg"] = gen_data[:,2]
    gen_df["Qmax"] = gen_data[:,3]
    gen_df["Qmin"] = gen_data[:,4]
    gen_df["Vg"] = gen_data[:,5]
    gen_df["mBase"] = gen_data[:,6]
    gen_df["status"] = gen_data[:,7]
    gen_df["Pmax"] = gen_data[:,8]
    gen_df["Pmin"] = gen_data[:,9]
    gen_df.insert(0,"py_index",gen_df.index)
    # gen_df["py_index"] = gen_df.index

    # generator cost data format
    ''' (+) Generator Cost Data Format
           NOTE: If gen has ng rows, then the first ng rows of gencost contain
           the cost for active power produced by the corresponding generators.
           If gencost has 2*ng rows then rows ng+1 to 2*ng contain the reactive
           power costs in the same format.
           1   model, 1 - piecewise linear, 2 - polynomial
           2   startup, startup cost in US dollars
           3   shutdown, shutdown cost in US dollars
           4   N (= n+1), number of data points to follow defining an n-segment
               piecewise linear cost function, or of cost coefficients defining
               an n-th order polynomial cost function
           5 and following, parameters defining total cost function f(p),
               units of f and p are $/hr and MW (or MVAr), respectively.
               (MODEL = 1) : p1, f1, p2, f2, ..., pN, fN
                   where p1 < p2 < ... < pN and the cost f(p) is defined by
                   the coordinates (p1,f1), (p2,f2), ..., (pN,fN) of the
                   end/break-points of the piecewise linear cost function
               (MODEL = 2) : cn, ..., c1, c0
                   N coefficients of an n-th order polynomial cost function,
                   starting with highest order, where cost is
                   f(p) = cn*p^n + ... + c1*p + c0'''

    # fetching generator cost data
    gen_cost_df = pd.DataFrame()
    gen_cost_df["bus_number"] = gen_data[:,0]
    gen_cost_df["model"] = gen_cost_data[:,0]
    gen_cost_df["startUp"] = gen_cost_data[:,1]
    gen_cost_df["shutdown"] = gen_cost_data[:,2]
    gen_cost_df["Num_polynomials"] = gen_cost_data[:,3]

    if 3 in gen_cost_df["Num_polynomials"].values:  # assumption here is column has all entries same.
        gen_cost_df["c1"] = gen_cost_data[:,4] # quadratic cefficient for polynomials
        gen_cost_df["c2"] = gen_cost_data[:,5] # linear
        gen_cost_df["c3"] = gen_cost_data[:, 6]  # constant cost
    elif 2 in gen_cost_df["Num_polynomials"].values:
        gen_cost_df["c1"] = 0  # 0 quadratic cefficient for polynomials
        gen_cost_df["c2"] = gen_cost_data[:, 4]  # linear
        gen_cost_df["c3"] = gen_cost_data[:, 5]  # constant cost
    elif 1 in gen_cost_df["Num_polynomials"].values:
        gen_cost_df["c1"] = 0  # 0 quadratic cefficient for polynomials
        gen_cost_df["c2"] = 0  #  0 linear
        gen_cost_df["c3"] = gen_cost_data[:, 4]  # constant cost

    gen_cost_df.insert(0, "py_index", gen_cost_df.index)

    ## branch data format
    '''  1   f, from bus number
           2   t, to bus number
       (-)     (circuit identifier)
           3   r, resistance (p.u.)
           4   x, reactance (p.u.)
           5   b, total line charging susceptance (p.u.)
           6   rateA, MVA rating A (long term rating), set to 0 for unlimited
           7   rateB, MVA rating B (short term rating), set to 0 for unlimited
           8   rateC, MVA rating C (emergency rating), set to 0 for unlimited
           9   tap, transformer off nominal turns ratio, if non-zero
               (taps at "from" bus, impedance at "to" bus, i.e. if r = x = b = 0,
                then tap = Vf / Vt; tap = 0 used to indicate transmission
               line rather than transformer, i.e. mathematically equivalent to
               transformer with tap = 1)
           10  shift, transformer phase shift angle (degrees), positive => delay
       (-)     (Gf, shunt conductance at from bus p.u.)
       (-)     (Bf, shunt susceptance at from bus p.u.)
       (-)     (Gt, shunt conductance at to bus p.u.)
       (-)     (Bt, shunt susceptance at to bus p.u.)
           11  initial branch status, 1 - in service, 0 - out of service
       (2) 12  minimum angle difference, angle(Vf) - angle(Vt) (degrees)
       (2) 13  maximum angle difference, angle(Vf) - angle(Vt) (degrees)
               (The voltage angle difference is taken to be unbounded below
                if ANGMIN < -360 and unbounded above if ANGMAX > 360.
                If both parameters are zero, it is unconstrained.)'''

    branch_df = pd.DataFrame()
    branch_df["from_bus"] = branch_data[:,0]
    branch_df["to_bus"] = branch_data[:,1]
    branch_df["branch_index"] = branch_df["from_bus"].astype(str) + "#" + branch_df["to_bus"].astype(str) # creating line index
    branch_df["r"] = branch_data[:,2] # in pu
    branch_df["x"] = branch_data[:,3] # in pu
    branch_df["b"] = branch_data[:,4] # in pu
    branch_df["line_rate"] = branch_data[:,5] # 0 means unlimited
    branch_df["off_tap"] = branch_data[:,8]
    branch_df["off_tap"] = branch_df["off_tap"].replace(0,1) # replace 0 by 1 i.e. no tap change transformer
    branch_df["phase_shift"] = branch_data[:,9]
    branch_df["status"] = branch_data[:,10]
    branch_df["min_angle_diff"] = branch_data[:,11]  # in degree
    branch_df["max_angle_diff"] = branch_data[:,12]  # in degree
    branch_df.insert(0, "py_index",branch_df.index)
    # branch_df["py_index"] = branch_df.index # artificial index for pyomo

    return bus_df, gen_df, gen_cost_df, branch_df, baseMVA


def first_stage_model(bus_df, gen_df, gen_cost_df, branch_df, baseMVA, \
                      wind_gen_index_list,wind_gen_expected_power_dict ):
    ''' creates and return the first stage model'''

    # modeling

    model = ConcreteModel()

    # loading data
    model.bus_df = bus_df
    model.gen_df = gen_df
    model.gen_cost_df = gen_cost_df
    model.branch_df = branch_df

    # Sets
    model.Bus_index = Set(initialize=model.bus_df["py_index"])
    model.Branch_index = Set(initialize=model.branch_df["py_index"])
    model.Gen_index = Set(initialize=model.gen_df["py_index"])
    model.wind_Gen_index = Set(initialize = wind_gen_index_list) # index of wind generator
    model.Gen_index_exc_wind = model.Gen_index - model.wind_Gen_index # excluding wind generator

    # parameters

    model.nBranches = Param(initialize=len(model.branch_df))
    model.nBuses = Param(initialize=len(model.bus_df))
    model.nGens = Param(initialize=len(model.gen_df))
    model.deg2rad = Param(initialize=math.pi / 180)
    model.baseMVA = Param(initialize=baseMVA)
    model.line_rating_max = Param(initialize=10e6)
    model.slack_bus = Param(initialize=bus_df[bus_df["bus_type"] == 3]["py_index"].iat[0])  # pyomo index of slack bus
    model.slack_bus_angle = Param(initialize=0)
    model.power_bigM = Param(initialize = 10e6)
    # pass pyomo_index: expected wind power here.
    model.expected_wind_power = Param(model.wind_Gen_index, initialize = wind_gen_expected_power_dict) # replace this letter with value

    ## dictionary required for fast reference
    model.pyomo_bus_index_to_actual_index = dict(zip(model.bus_df["py_index"], model.bus_df["bus_number"]))
    model.actual_bus_index_to_pyomo_bus_index = dict(zip(model.bus_df["bus_number"], model.bus_df["py_index"]))

    # assigning parameters to each bus
    # model.actual_bus_number = Param(model.Bus_index, initialize = dict(zip(model.bus_df["py_index"], model.bus_df["bus_number"])))
    model.P_load = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["Pd"])))
    model.Q_load = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["Qd"])))
    model.bus_type = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["bus_type"])))
    model.bus_conductance = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["Gs"])))
    model.bus_susceptance = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["Bs"])))

    # fast reference to pyomo line index from from bus line index
    model.from_to_bus_To_pyomo_index = {(row["from_bus"], row["to_bus"]): row["py_index"] for index, row in
                                        model.branch_df.iterrows()}

    # assigning parameters to each line
    model.from_bus = Param(model.Branch_index,
                           initialize=dict(zip(model.branch_df["py_index"], model.branch_df["from_bus"])))
    model.to_bus = Param(model.Branch_index,
                         initialize=dict(zip(model.branch_df["py_index"], model.branch_df["to_bus"])))
    model.branch_r = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["r"])))
    model.branch_x = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["x"])))
    model.branch_b = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["b"])))
    model.branch_rating = Param(model.Branch_index,
                                initialize=dict(zip(model.branch_df["py_index"], model.branch_df["line_rate"])))
    model.branch_tap_ratio = Param(model.Branch_index,
                                   initialize=dict(zip(model.branch_df["py_index"], model.branch_df["off_tap"])))
    model.branch_phase_shift = Param(model.Branch_index,
                                     initialize=dict(zip(model.branch_df["py_index"], model.branch_df["phase_shift"])))
    model.branch_status = Param(model.Branch_index,
                                initialize=dict(zip(model.branch_df["py_index"], model.branch_df["status"])))
    model.branch_min_angle = Param(model.Branch_index,
                                   initialize=dict(zip(model.branch_df["py_index"], model.branch_df["min_angle_diff"])))
    model.branch_max_angle = Param(model.Branch_index,
                                   initialize=dict(zip(model.branch_df["py_index"], model.branch_df["max_angle_diff"])))

    # generators parameters loading
    # model.gen_bus = Param(model.Gen_index, initialize = dict(zip(model.gen_df["py_index"], model.gen_df["bus_number"]))) # this is actual bus number
    model.sch_gen_Pg = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Pg"])))
    model.sch_gen_Qg = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Qg"])))
    model.gen_status = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["status"])))
    model.gen_Pmax = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Pmax"])))
    model.gen_Pmin = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Pmin"])))
    model.gen_cost = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"],
                                                                zip(model.gen_cost_df["c1"], model.gen_cost_df["c2"],
                                                                    model.gen_cost_df[
                                                                        "c3"]))))  # polynomials function is used, quadratic
    model.gen_ramp = Param(model.Gen_index, initialize=10)
    model.gen_cost_polynomial = Param(model.Gen_index, initialize=dict(
        zip(model.gen_df["py_index"], model.gen_cost_df["Num_polynomials"])))

    ## finding the index of generators present in given pyomo bus index and storing them in model
    bus_index_generator_index_list = {py_bus_index: None for py_bus_index in
                                      model.Bus_index}  # real bus number : py generators list
    model.bus_index_generator_index_list = bus_index_generator_index_list
    for (gen_py_index, bus_index) in list(zip(model.gen_df["py_index"], model.gen_df["bus_number"])):
        py_bus_index = model.actual_bus_index_to_pyomo_bus_index[bus_index]  # pyomo bus index of bus number
        if bus_index_generator_index_list[py_bus_index] is None:
            bus_index_generator_index_list[py_bus_index] = []
        bus_index_generator_index_list[py_bus_index].append(gen_py_index)

    # py bus index : py generator index list
    model.bus_generators_index_list = Param(model.Bus_index,
                                            initialize=bus_index_generator_index_list)  # all are py index stored in model

    ######################## Declaring Pyomo variables #################

    model.gen_Pg_ss = Var(model.Gen_index, within=NonNegativeReals)  # generation from generator
    model.theta_ss = Var(model.Bus_index, bounds=(-2 * math.pi, 2 * math.pi), within=Reals)
    model.Pij_ss = Var(model.Branch_index, bounds=(-model.line_rating_max, model.line_rating_max), within=Reals)

    ################################## Constraints ####################

    G = nx.DiGraph(list(zip(model.branch_df["from_bus"], model.branch_df["to_bus"])))
    model.G = G

    ## power balance constraint ##
    def power_balance_constraint(model):
        model.power_balance_ss = ConstraintList()

        for bus_index in model.Bus_index:  # bus_index is pyomo bus index

            # find generators index connected to this bus
            generators_list = model.bus_generators_index_list[bus_index]  # generator list pyomo index

            # finding wind generator index list connected to this bus
            if generators_list is not None:
                generators_list_wind = generators_list - model.Gen_index_exc_wind
                generators_list_exclude_wind = generators_list - generators_list_wind
            else:
                generators_list_wind = None
                generators_list_exclude_wind = None

            actual_bus_number = model.pyomo_bus_index_to_actual_index[bus_index]
            actual_parent_bus_list = list(G.predecessors(actual_bus_number))
            actual_child_bus_list = list(G.successors(actual_bus_number))
            # parent_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_parent_bus_list] #getting corresponding pyomo bus index
            # child_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_child_bus_list]
            parent_line_index_list = [model.from_to_bus_To_pyomo_index[_, actual_bus_number] for _ in
                                      actual_parent_bus_list]  # from line pyomo line index
            child_line_index_list = [model.from_to_bus_To_pyomo_index[actual_bus_number, _] for _ in
                                     actual_child_bus_list]  # to line pyomo line index

            if generators_list_exclude_wind is None:
                generators_list_exclude_wind = []  # assign to empty ;ist if None to deal with error
            if generators_list_wind is None:
                generators_list_wind = []  # assign to empty ;ist if None to deal with error

            model.power_balance_ss.add(sum(model.gen_Pg_ss[_] for _ in generators_list_exclude_wind) + sum(model.gen_Pg_ss[_] for _ in generators_list_wind)\
                                       + sum(model.Pij_ss[_] for _ in parent_line_index_list) == \
                                       sum(model.Pij_ss[_] for _ in child_line_index_list) + model.P_load[
                                           bus_index] / model.baseMVA + model.bus_conductance[
                                           bus_index] / model.baseMVA)
        return model

   ## assign wind power as expected value, you can consider this as a parameter but its fine.
    def wind_power_generator_assign_ss(model,gen_index):
        return model.gen_Pg_ss[gen_index] == model.expected_wind_power[gen_index]/model.baseMVA


        ##### generator limit consraints   ####

    def gen_lower_limit_rule_ss(model, gen_index):  # lower limit
        return model.gen_Pg_ss[gen_index] >= model.gen_Pmin[gen_index] / model.baseMVA

    def gen_upper_limit_rule_ss(model, gen_index):  # upper limit
        return model.gen_Pg_ss[gen_index] <= model.gen_Pmax[gen_index] / model.baseMVA

        #######  line flow calculation constraint ###

    def line_flow_calculation_const_rule_ss(model, line_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        xij = model.branch_tap_ratio[line_index] * model.branch_x[line_index]
        return model.Pij_ss[line_index] == (model.theta_ss[from_bus_index] - model.theta_ss[to_bus_index]) / xij

        #### Line rating constraint ######

    def line_rating_lower_limit_rule_ss(model, line_index):
        if model.branch_rating[line_index] == 0:
            return model.Pij_ss[line_index] >= -model.line_rating_max
        else:
            return model.Pij_ss[line_index] >= -model.branch_rating[line_index] / model.baseMVA

    def line_rating_upper_limit_rule_ss(model, line_index):
        if model.branch_rating[line_index] == 0:
            return model.Pij_ss[line_index] <= model.line_rating_max
        else:
            return model.Pij_ss[line_index] <= model.branch_rating[line_index] / model.baseMVA

            ############ Line angle difference limit #############

    def line_angle_difference_lower_limit_rule_ss(model, line_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model.theta_ss[from_bus_index] - model.theta_ss[to_bus_index]) >= model.branch_min_angle[line_index]

    def line_angle_difference_upper_limit_rule_ss(model, line_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model.theta_ss[from_bus_index] - model.theta_ss[to_bus_index]) <= model.branch_max_angle[line_index]


    ###### Objective function #####

    # for quadratic cost polynomial 2
    def objective_function_rule_ss(model):
        return sum(model.gen_cost[_][0] * model.gen_Pg_ss[_] ** 2 + model.gen_cost[_][1] * model.gen_Pg_ss[_] \
                   + model.gen_cost[_][2] for _ in model.Gen_index_exc_wind)

    # # for linear cost polynomial 1
    # def objective_function_rule_ss(model):
    #     return sum(model.gen_cost[_][0]*model.gen_Pg_ss[_] + model.gen_cost[_][1] for _ in model.Gen_index)

    ## constraints calling
    # power balance
    model = power_balance_constraint(model=model)
    # generator lower limit, note that exc wind is passed, as 0 value from wind power is also possible
    model.gen_lower_limit_const_ss = Constraint(model.Gen_index_exc_wind, rule=gen_lower_limit_rule_ss)
    # generator upper limit, all gen index are passed
    model.gen_upper_limit_const_ss = Constraint(model.Gen_index, rule=gen_upper_limit_rule_ss)
    # line flow calculation constraint
    model.line_flow_calculation_const_ss = Constraint(model.Branch_index, rule=line_flow_calculation_const_rule_ss)
    # line rating lower constraint
    model.line_rating_lower_const_ss = Constraint(model.Branch_index, rule=line_rating_lower_limit_rule_ss)
    # line rating upper constraint
    model.line_rating_upper_const_ss = Constraint(model.Branch_index, rule=line_rating_upper_limit_rule_ss)
    # line angle difference lower limit
    model.line_angle_difference_lower_limit_ss = Constraint(model.Branch_index,
                                                            rule=line_angle_difference_lower_limit_rule_ss)
    # line angle difference upper limit
    model.line_angle_difference_upper_limit_ss = Constraint(model.Branch_index,
                                                            rule=line_angle_difference_upper_limit_rule_ss)
    # assigning wind power generation as expected
    model.wind_power_expected_assign_ss = Constraint(model.wind_Gen_index, rule=wind_power_generator_assign_ss)

    # slack bus angle constraint
    model.slack_bus_angle_const = Constraint(expr=model.theta_ss[model.slack_bus] == model.slack_bus_angle)

    # objective function calling
    model.objective_cost_ss = Expression(rule=objective_function_rule_ss)

    return model


## second stage ##
def second_stage_model(model, wind_power_available_dict):

    # second stage parameters
    model.gen_up_reserve_capacity = Param(model.Gen_index, initialize = model.power_bigM) # will replace later with values
    model.gen_down_reserve_capacity = Param(model.Gen_index, initialize = model.power_bigM)
    model.gen_up_cost_rate = Param(model.Gen_index, initialize = 100) # initialize it with cost to increase generation
    model.gen_down_cost_rate = Param(model.Gen_index, initialize = 100) # initialize it with cost to reduce generation
    model.load_curtail_cost_rate = Param( initialize = 1000)
    model.wind_curtail_cost_rate = Param( initialize = 500)
    model.wind_power_available = Param(model.wind_Gen_index, initialize = wind_power_available_dict) # scenario dependent


    ######################## Declaring second stage pyomo variables #################

    model.gen_Pg_plus = Var(model.Gen_index_exc_wind, within = NonNegativeReals)  # added generation from generator
    model.gen_Pg_minus = Var(model.Gen_index_exc_wind, within = NonNegativeReals)  # added generation from generator
    model.theta = Var(model.Bus_index, bounds = (-2 * math.pi, 2 * math.pi), within = Reals)
    model.Pij = Var(model.Branch_index, bounds = (-model.line_rating_max, model.line_rating_max), within = Reals)
    model.P_load_curtail = Var(model.Bus_index, within = NonNegativeReals)
    model.wind_power_curtail = Var(model.wind_Gen_index, within = NonNegativeReals)

                        ## Constraints ###

    ## power balance constraint###

    def power_balance_constraint(model):
        G = model.G  # graph
        model.power_balance = ConstraintList()

        for bus_index in model.Bus_index:  # bus_index is pyomo bus index

            # find generators index connected to this bus
            generators_list = model.bus_generators_index_list[bus_index]  # generator list pyomo index

            # finding wind/non-wind generator index list connected to this bus
            if generators_list is not None:
                generators_list_wind = generators_list - model.Gen_index_exc_wind
                generators_list_exclude_wind = generators_list - generators_list_wind
            else:
                generators_list_wind = None
                generators_list_exclude_wind = None

            actual_bus_number = model.pyomo_bus_index_to_actual_index[bus_index]
            actual_parent_bus_list = list(G.predecessors(actual_bus_number))
            actual_child_bus_list = list(G.successors(actual_bus_number))
            # parent_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_parent_bus_list] #getting corresponding pyomo bus index
            # child_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_child_bus_list]
            parent_line_index_list = [model.from_to_bus_To_pyomo_index[_, actual_bus_number] for _ in
                                      actual_parent_bus_list]  # from line pyomo line index
            child_line_index_list = [model.from_to_bus_To_pyomo_index[actual_bus_number, _] for _ in
                                     actual_child_bus_list]  # to line pyomo line index


            if generators_list_exclude_wind is None:
                generators_list_exclude_wind = []  # assign to empty ;ist if None to deal with error
            if generators_list_wind is None:
                generators_list_wind = []  # assign to empty list if None to deal with error

            model.power_balance.add(
                sum(model.gen_Pg_ss[_] + model.gen_Pg_plus[_] - model.gen_Pg_minus[_] for _ in generators_list_exclude_wind) \
                + sum(model.wind_power_available[_]/model.baseMVA - model.wind_power_curtail[_] for _ in generators_list_wind)+\
                sum(model.Pij[_] for _ in parent_line_index_list) == sum(model.Pij[_] for _ in child_line_index_list)\
                + model.P_load[bus_index] / model.baseMVA - model.P_load_curtail[bus_index] \
                + model.bus_conductance[bus_index] / model.baseMVA)
        return model

    def wind_power_curtail_limit_rule(model, wind_gen_index):
        return model.wind_power_curtail[wind_gen_index] <= model.wind_power_available[wind_gen_index]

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
                   for _ in model.Gen_index_exc_wind) + sum(model.P_load_curtail[_]*model.load_curtail_cost_rate for _ in model.Bus_index)\
            + sum(model.wind_power_curtail[_]*model.wind_curtail_cost_rate for _ in model.wind_Gen_index)

    model = power_balance_constraint(model = model)
    model.gen_lower_limit_const = Constraint(model.Gen_index_exc_wind, rule=gen_lower_limit_rule)
    model.gen_upper_limit_const = Constraint(model.Gen_index_exc_wind, rule=gen_upper_limit_rule)
    model.gen_res_plus_limit_const = Constraint(model.Gen_index_exc_wind, rule=gen_res_plus_limit_rule)
    model.gen_res_minus_limit_const = Constraint(model.Gen_index_exc_wind, rule=gen_res_minus_limit_rule)
    model.line_flow_calculation_const = Constraint(model.Branch_index, rule=line_flow_calculation_const_rule)
    model.line_rating_lower_const = Constraint(model.Branch_index, rule=line_rating_lower_limit_rule)
    model.line_rating_upper_const = Constraint(model.Branch_index, rule=line_rating_upper_limit_rule)
    model.line_angle_difference_lower_limit = Constraint(model.Branch_index,rule=line_angle_difference_lower_limit_rule)
    model.line_angle_difference_upper_limit = Constraint(model.Branch_index,rule=line_angle_difference_lower_limit_rule)
    model.wind_power_curtail_limit_const = Constraint(model.wind_Gen_index, rule = wind_power_curtail_limit_rule)
    # objective function calling
    model.objective_function_second_stage = Expression(rule = objective_function_rule)
    return model