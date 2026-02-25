import os
import pandas as pd
from scipy.io import loadmat
from pyomo.environ import *
import math
import networkx as nx
import numpy as np
from copy import deepcopy


def get_test_data(test_case_file_path_mat=None, line_rating_multiplier=1, load_growth=1):
    mat_data = loadmat(test_case_file_path_mat)

    mpc = mat_data["mpc"]
    baseMVA = mpc["baseMVA"][0][0][0][0].astype(int)
    bus_data = mpc["bus"][0][0]
    gen_data = mpc["gen"][0][0]
    branch_data = mpc["branch"][0][0]
    gen_cost_data = mpc["gencost"][0][0]
    try:
        bus_name = mpc["bus_name"][0][0]
    except:
        None
    try:  # check whetehr this feature is available or not.
        gen_type = mpc["gentype"][0][0]  # generator type
    except:
        gen_type = None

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
    bus_df["bus_number"] = bus_data[:, 0].astype(int)
    bus_df["bus_type"] = bus_data[:, 1].astype(int)
    bus_df["Pd"] = bus_data[:, 2] * load_growth  # in MW
    bus_df["Qd"] = bus_data[:, 3]
    bus_df["Gs"] = bus_data[:, 4]
    bus_df["Bs"] = bus_data[:, 5]
    bus_df["area_num"] = bus_data[:, 6].astype(int)
    bus_df["Vm"] = bus_data[:, 7]
    bus_df["Va"] = bus_data[:, 8]
    bus_df["V_base"] = bus_data[:, 9]
    bus_df["V_max"] = bus_data[:, 11]
    bus_df["V_min"] = bus_data[:, 12]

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
    gen_df["bus_number"] = gen_data[:, 0]
    gen_df["Pg"] = gen_data[:, 1]
    gen_df["Qg"] = gen_data[:, 2]
    gen_df["Qmax"] = gen_data[:, 3]
    gen_df["Qmin"] = gen_data[:, 4]
    gen_df["Vg"] = gen_data[:, 5]
    gen_df["mBase"] = gen_data[:, 6]
    gen_df["status"] = gen_data[:, 7]
    gen_df["Pmax"] = gen_data[:, 8]
    gen_df["Pmin"] = gen_data[:, 9]
    gen_df.insert(0, "py_index", gen_df.index)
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
    gen_cost_df["bus_number"] = gen_data[:, 0].astype(int)
    gen_cost_df["model"] = gen_cost_data[:, 0].astype(int)
    gen_cost_df["startUp"] = gen_cost_data[:, 1].astype(float)
    gen_cost_df["shutdown"] = gen_cost_data[:, 2].astype(float)
    gen_cost_df["Num_polynomials"] = gen_cost_data[:, 3].astype(int)

    if 3 in gen_cost_df["Num_polynomials"].values:  # assumption here is column has all entries same.
        gen_cost_df["c1"] = gen_cost_data[:, 4].astype(float) * 0  # quadratic cefficient for polynomials
        gen_cost_df["c2"] = gen_cost_data[:, 5].astype(float)  # linear
        gen_cost_df["c3"] = gen_cost_data[:, 6].astype(float)  # constant cost
    elif 2 in gen_cost_df["Num_polynomials"].values:
        gen_cost_df["c1"] = 0  # 0 quadratic cefficient for polynomials
        gen_cost_df["c2"] = gen_cost_data[:, 4].astype(float)  # linear
        gen_cost_df["c3"] = gen_cost_data[:, 5].astype(float)  # constant cost
    elif 1 in gen_cost_df["Num_polynomials"].values:
        gen_cost_df["c1"] = 0  # 0 quadratic cefficient for polynomials
        gen_cost_df["c2"] = 0  # 0 linear
        gen_cost_df["c3"] = gen_cost_data[:, 4].astype(float)  # constant cost

    elif 6 in gen_cost_df["Num_polynomials"].values:  # for 7000 bus system which has 6 piecewise linear cost
        gen_cost_df["a1"] = gen_cost_data[:, 4].astype(float)
        gen_cost_df["b1"] = gen_cost_data[:, 5].astype(float)
        gen_cost_df["a2"] = gen_cost_data[:, 6].astype(float)
        gen_cost_df["b2"] = gen_cost_data[:, 7].astype(float)
        gen_cost_df["a3"] = gen_cost_data[:, 8].astype(float)
        gen_cost_df["b3"] = gen_cost_data[:, 9].astype(float)
        gen_cost_df["a4"] = gen_cost_data[:, 10].astype(float)
        gen_cost_df["b4"] = gen_cost_data[:, 11].astype(float)
        gen_cost_df["a5"] = gen_cost_data[:, 12].astype(float)
        gen_cost_df["b5"] = gen_cost_data[:, 13].astype(float)
        gen_cost_df["a6"] = gen_cost_data[:, 14].astype(float)
        gen_cost_df["b6"] = gen_cost_data[:, 15].astype(float)
        # slope and intercept calculation, useful for piecewise linear function expression
        gen_cost_df["alpha_1"] = (gen_cost_df["b2"] - gen_cost_df["b1"]) / (gen_cost_df["a2"] - gen_cost_df["a1"])
        gen_cost_df["beta_1"] = gen_cost_df["b1"] - gen_cost_df["alpha_1"] * gen_cost_df["a1"]
        gen_cost_df["alpha_2"] = (gen_cost_df["b3"] - gen_cost_df["b2"]) / (gen_cost_df["a3"] - gen_cost_df["a2"])
        gen_cost_df["beta_2"] = gen_cost_df["b2"] - gen_cost_df["alpha_2"] * gen_cost_df["a2"]
        gen_cost_df["alpha_3"] = (gen_cost_df["b4"] - gen_cost_df["b3"]) / (gen_cost_df["a4"] - gen_cost_df["a3"])
        gen_cost_df["beta_3"] = gen_cost_df["b3"] - gen_cost_df["alpha_3"] * gen_cost_df["a3"]
        gen_cost_df["alpha_4"] = (gen_cost_df["b5"] - gen_cost_df["b4"]) / (gen_cost_df["a5"] - gen_cost_df["a4"])
        gen_cost_df["beta_4"] = gen_cost_df["b4"] - gen_cost_df["alpha_4"] * gen_cost_df["a4"]
        gen_cost_df["alpha_5"] = (gen_cost_df["b6"] - gen_cost_df["b5"]) / (gen_cost_df["a6"] - gen_cost_df["a5"])
        gen_cost_df["beta_5"] = gen_cost_df["b5"] - gen_cost_df["alpha_5"] * gen_cost_df["a5"]

    gen_cost_df.insert(0, "py_index", gen_cost_df.index)

    ## generator type # ST is steam turbine, GT is gas turbine, BT is binary cycle, WT wind turbine, PV is solar,
    gen_type_df = None
    if gen_type is not None:
        try:
            gen_type_df = pd.DataFrame()
            gen_type_df["bus_number"] = gen_data[:, 0].astype(int)
            gen_type_df["gen_type"] = gen_type[:, 0]
            gen_type_df.insert(0, "py_index", gen_type_df.index)
        except:
            None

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
    branch_df["from_bus"] = branch_data[:, 0].astype(int)
    branch_df["to_bus"] = branch_data[:, 1].astype(int)
    branch_df["branch_index"] = branch_df["from_bus"].astype(str) + "#" + branch_df["to_bus"].astype(str)  # creating line index
    branch_df["r"] = branch_data[:, 2]  # in pu
    branch_df["x"] = branch_data[:, 3]  # in pu
    branch_df["b"] = branch_data[:, 4]  # in pu
    branch_df["line_rate"] = branch_data[:, 5] * line_rating_multiplier  # 0 means unlimited
    branch_df["off_tap"] = branch_data[:, 8]
    branch_df["off_tap"] = branch_df["off_tap"].replace(0, 1)  # replace 0 by 1 i.e. no tap change transformer
    branch_df["phase_shift"] = branch_data[:, 9]
    branch_df["status"] = branch_data[:, 10]
    branch_df["min_angle_diff"] = branch_data[:, 11]  # in degree
    branch_df["max_angle_diff"] = branch_data[:, 12]  # in degree

    # if lines are repeated, increase rating accordingly reduce impedance, and reduce to single line
    from_bus_dict = {}
    to_bus_dict = {}
    branch_index_dict = {}
    r_dict = {}
    x_dict = {}
    b_dict = {}
    line_rate_dict = {}
    line_phase_shift_dict = {}
    off_tap_dict = {}
    phase_shift_dict = {}
    status_dict = {}
    min_angle_diff_dict = {}
    max_angle_diff_dict = {}
    line_count_dict = {}

    for _, row in branch_df.iterrows():
        key = (row['from_bus'], row['to_bus'])
        if key not in r_dict:
            from_bus_dict[key] = row['from_bus']
            to_bus_dict[key] = row['to_bus']
            branch_index_dict[key] = row['branch_index']
            r_dict[key] = row['r']
            x_dict[key] = row['x']
            b_dict[key] = row['b']
            line_rate_dict[key] = row['line_rate']
            line_phase_shift_dict[key] = row['phase_shift']
            off_tap_dict[key] = row['off_tap']
            phase_shift_dict[key] = row['phase_shift']
            status_dict[key] = row['status']
            min_angle_diff_dict[key] = row['min_angle_diff']
            max_angle_diff_dict[key] = row['max_angle_diff']
            line_count_dict[key] = 1

        else:
            line_count_dict[key] += 1

    for key in r_dict.keys():
        r_dict[key] = r_dict[key] / line_count_dict[key]  # reducing impedance
        x_dict[key] = x_dict[key] / line_count_dict[key]  # reducing impedance
        b_dict[key] = b_dict[key] * line_count_dict[key]  # increasing susceptance
        line_rate_dict[key] = line_rate_dict[key] * line_count_dict[key]  # increasing line rating

    branch_df_modified = pd.DataFrame({"from_bus": from_bus_dict, "to_bus": to_bus_dict,
                                       "branch_index": branch_index_dict, "r": r_dict, "x": x_dict, "b": b_dict,
                                       "line_rate": line_rate_dict, "off_tap": off_tap_dict,
                                       "phase_shift": phase_shift_dict, "status": status_dict,
                                       "min_angle_diff": min_angle_diff_dict, "max_angle_diff": max_angle_diff_dict})

    branch_df_modified = branch_df_modified.reset_index(drop=True)  # resetting index
    branch_df_modified.insert(0, "py_index", branch_df_modified.index)

    branch_df.insert(0, "py_index", branch_df.index)
    # branch_df["py_index"] = branch_df.index # artificial index for pyomo

    return bus_df, gen_df, gen_cost_df, branch_df_modified, gen_type_df, baseMVA


def scenarios_generator(scenarios_file_path, scenario_number, interval_minutes, bus_df, area_num_name_dict, area_index_bus_list_dict, starting_time_index=0, hours_ahead=2):
    ''' will returns dictionary of scenarios in required format'''
    np.random.seed(1)  # for reproducibility
    sd_percent = 20
    time_steps = int(hours_ahead * 60 / interval_minutes)

    # for generating load scenarios_dict
    load_scenarios_dict = {f'scenario_{_}': {} for _ in range(scenario_number + 1)}  # {scenario_index:{(bus_index, time_index): load_multiplier}
    # for generating wind scenarios_dict
    wind_scenarios_dict = {f'scenario_{_}': {} for _ in range(scenario_number + 1)}  # {scenario_index:{(bus_index, time_index): load_multiplier}
    # for generating solar scenarios_dict
    solar_scenarios_dict = {f'scenario_{_}': {} for _ in range(scenario_number + 1)}  # {scenario_index:{(bus_index, time_index): load_multiplier}

    for area_index, area_name in area_num_name_dict.items():
        num_bus = len(area_index_bus_list_dict[area_index])
        scenarios_load_df = pd.read_csv(scenarios_file_path + f"scenarios_load_{area_name}.csv")
        for time_step in range(time_steps):
            data_list = scenarios_load_df.iloc[time_step + starting_time_index].tolist()
            # expected_value = data_list[0]  # first one is expected value, # commented on 5/28/2025
            # standard_deviation = sd_percent / 100 * expected_value
            for scenario in range(0, scenario_number + 1):
                expected_value = data_list[scenario]  # first one is expected value
                standard_deviation = sd_percent / 100 * expected_value
                load_multiplier = data_list[scenario]
                bus_values = np.random.normal(loc=load_multiplier, scale=standard_deviation, size=num_bus)
                bus_values = [_ if _ >= 0 else np.mean(bus_values) for _ in bus_values]  # removing negative values if present by chance
                # making base value ust for checking.
                # bus_values = [1 for _ in bus_values] # just to simulate base case. comment later.
                # bus_values = [_ if _ <= 1 else 1 for _ in bus_values] # if more than 1, make it 1.
                for bus_index in area_index_bus_list_dict[area_index]:
                    load_scenarios_dict[f'scenario_{scenario}'][(bus_index, time_step)] = bus_values[area_index_bus_list_dict[area_index].index(bus_index)]

        # for generating wind scenarios_dict
        # wind_scenarios_dict = {f'scenario_{_}': {} for _ in range(scenario_number + 1)}  # {scenario_index:{(bus_index, time_index): load_multiplier}
        num_bus = len(area_index_bus_list_dict[area_index])
        scenarios_wind_df = pd.read_csv(scenarios_file_path + f"scenarios_wind_{area_name}.csv")
        for time_step in range(time_steps):
            data_list = scenarios_wind_df.iloc[time_step + starting_time_index].tolist()
            # expected_value = data_list[0]  # first one is expected value
            # standard_deviation = sd_percent / 100 * expected_value
            for scenario in range(0, scenario_number + 1):
                expected_value = data_list[scenario]  # first one is expected value
                standard_deviation = sd_percent / 100 * expected_value
                wind_multiplier = data_list[scenario]
                bus_values = np.random.normal(loc=wind_multiplier, scale=standard_deviation, size=num_bus)
                bus_values = [_ if _ >= 0 else np.mean(bus_values) for _ in bus_values]  # removing negative values if present by chance
                bus_values = [0 if _ <= 0 else _ for _ in bus_values]  # if average value is negative, make it 0.
                bus_values = [_ if _ <= 1 else 1 for _ in bus_values]  # if more than 1, make it 1.
                for bus_index in area_index_bus_list_dict[area_index]:
                    wind_scenarios_dict[f'scenario_{scenario}'][(bus_index, time_step)] = bus_values[area_index_bus_list_dict[area_index].index(bus_index)]

        # for generating solar scenarios_dict
        # solar_scenarios_dict = {f'scenario_{_}': {} for _ in range(scenario_number + 1)}  # {scenario_index:{(bus_index, time_index): load_multiplier}
        num_bus = len(area_index_bus_list_dict[area_index])
        scenarios_solar_df = pd.read_csv(scenarios_file_path + f"scenarios_solar_{area_name}.csv")
        for time_step in range(time_steps):
            data_list = scenarios_solar_df.iloc[time_step + starting_time_index].tolist()
            # expected_value = data_list[0]  # first one is expected value
            # standard_deviation = sd_percent / 100 * expected_value
            for scenario in range(0, scenario_number + 1):
                expected_value = data_list[scenario]  # first one is expected value
                standard_deviation = sd_percent / 100 * expected_value
                solar_multiplier = data_list[scenario]
                bus_values = np.random.normal(loc=solar_multiplier, scale=standard_deviation, size=num_bus)
                bus_values = [_ if _ >= 0 else np.mean(bus_values) for _ in bus_values]  # removing negative values if present by chance
                bus_values = [0 if _ <= 0 else _ for _ in bus_values]  # if average value is negative, make it 0.
                bus_values = [_ if _ <= 1 else 1 for _ in bus_values]  # if more than 1, make it 1.

                for bus_index in area_index_bus_list_dict[area_index]:
                    solar_scenarios_dict[f'scenario_{scenario}'][(bus_index, time_step)] = bus_values[area_index_bus_list_dict[area_index].index(bus_index)]

    return load_scenarios_dict, wind_scenarios_dict, solar_scenarios_dict


def vfa_first_stage_model(epigraph_flag, gen_decision_resolution, value_function_slope, value_function_cost, gen_decision_space_dict, bus_df, gen_df, gen_cost_df, branch_df, baseMVA, \
                          wind_gen_index_list, wind_gen_expected_power_multiplier_dict, solar_gen_expected_power_multiplier_dict, time_steps, \
                          load_expected_power_multiplier_dict, interval_minutes, ramp_percentage_dict, regularization_parameter, use_first_stage_cost_to_second_stage_flag, \
                          load_curtail_cost_rate, wind_curtail_cost_rate, solar_curtail_cost_rate, gen_curtail_cost_rate, solar_gen_index_list, consider_only_committed_generator_flag):
    ''' creates and return the first stage model1'''

    # model1ing

    model1 = ConcreteModel()

    # loading flags
    # model1.consider_only_committed_generator_flag = consider_only_committed_generator_flag

    # loading data
    model1.bus_df = bus_df
    model1.gen_df = gen_df
    model1.gen_cost_df = gen_cost_df
    model1.branch_df = branch_df
    # model1.ramp_percentage =  ramp_percentage
    model1.interval_minutes = interval_minutes  # in minutes
    model1.load_curtail_cost_rate = Param(initialize=load_curtail_cost_rate, within=Any)
    model1.wind_curtail_cost_rate = Param(initialize=wind_curtail_cost_rate, within=Any)
    model1.solar_curtail_cost_rate = Param(initialize=solar_curtail_cost_rate, within=Any)
    model1.gen_curtail_cost_rate = Param(initialize=gen_curtail_cost_rate, within=Any)

    # Sets
    model1.Time_index = Set(initialize=range(time_steps))  # time steps considered 0,1,2...
    model1.Bus_index = Set(initialize=model1.bus_df["py_index"])  # 0,1,2,..
    model1.Branch_index = Set(initialize=model1.branch_df["py_index"])  # 0,1,2,...
    model1.Gen_index = Set(initialize=model1.gen_df["py_index"])  # 0,1,2,...

    # if model1.consider_only_committed_generator_flag:
    #     model1.Gen_index = Set(initialize=model1.gen_df[model1.gen_df["status"] == 1]["py_index"])

    model1.wind_Gen_index = Set(initialize=wind_gen_index_list)  # index of wind generator # wind py index for eg, 3,6,8,.
    model1.solar_Gen_index = Set(initialize=solar_gen_index_list)
    model1.Gen_index_exc_wind_solar = model1.Gen_index - model1.wind_Gen_index - model1.solar_Gen_index  # excluding wind and solar generator

    # for value function requirement, set
    model1.Gen_time_index_just_temp = Set(dimen=2, initialize=model1.Gen_index * model1.Time_index)  # g,t
    model1.Gen_decision_time_index = Set(dimen=3, initialize=value_function_slope.keys())  # g,t,l
    model1.Gen_exc_wind_solar_time_index = Set(dimen=2, initialize=model1.Gen_index_exc_wind_solar * model1.Time_index)  # g,t
    # for value function, parameters
    model1.value_function_cost = Param(model1.Gen_decision_time_index, initialize=value_function_cost, mutable=True)  # value function cost
    model1.value_function_slope = Param(model1.Gen_decision_time_index, initialize=value_function_slope, mutable=True)
    model1.regularization_parameter = Param(initialize=regularization_parameter)

    # parameters

    model1.nBranches = Param(initialize=len(model1.branch_df), within=Any)
    model1.nBuses = Param(initialize=len(model1.bus_df), within=Any)
    model1.nGens = Param(initialize=len(model1.gen_df), within=Any)
    model1.deg2rad = Param(initialize=math.pi / 180, within=Any)
    model1.baseMVA = Param(initialize=baseMVA, within=Any)
    model1.slack_bus = Param(initialize=bus_df[bus_df["bus_type"] == 3]["py_index"].iat[0], within=Any)  # pyomo index of slack bus
    model1.slack_bus_angle = Param(initialize=0, within=Any)
    # model1.ramp_percentage = Param(model1.Gen_index, initialize = ramp_percentage_dict) # ramp percentage for each generator
    # using expected wind power dict for required/considered time only, just fopr geenralixation so that no need to define separate dictionary from main file to each different stime scenario
    wind_gen_expected_power_multiplier_dict_required = {(gen_index, time_index): wind_gen_expected_power_multiplier_dict[gen_index, time_index] for gen_index in model1.wind_Gen_index \
                                                        for time_index in model1.Time_index}
    model1.expected_wind_power_multiplier = Param(model1.wind_Gen_index, model1.Time_index, initialize=wind_gen_expected_power_multiplier_dict_required, within=Any)  # wind, time: value

    # using expected solar power dict for required/considered time only, just fopr geenralixation so that no need to define separate dictionary from main file to each different stime scenario
    solar_gen_expected_power_multiplier_dict_required = {(gen_index, time_index): solar_gen_expected_power_multiplier_dict[gen_index, time_index] for gen_index in \
                                                         model1.solar_Gen_index for time_index in model1.Time_index}
    model1.expected_solar_power_multiplier = Param(model1.solar_Gen_index, model1.Time_index, \
                                                   initialize=solar_gen_expected_power_multiplier_dict_required, within=Any)  # solar, time: value

    # for load
    expected_power_multiplier_dict_required = {(bus_index, time_index): load_expected_power_multiplier_dict[bus_index, time_index] for bus_index in model1.Bus_index \
                                               for time_index in model1.Time_index}
    model1.expected_load_power_multiplier = Param(model1.Bus_index, model1.Time_index, initialize=expected_power_multiplier_dict_required, within=Any)  # load, time: value

    # dictionary for deterministic time based value for load
    base_case_load_dict = dict(zip(model1.bus_df["py_index"], model1.bus_df["Pd"]))  # base load dictionary
    model1.base_case_load_dict = Param(model1.Bus_index, initialize=base_case_load_dict, within=Any)

    # finding total load, will be required to find reserve value
    total_load_time_index = {}
    for time_index in model1.Time_index:
        total_load_time_index[time_index] = sum(model1.base_case_load_dict[bus_index] * model1.expected_load_power_multiplier[bus_index, time_index] for bus_index in model1.Bus_index)
    model1.total_load = Param(model1.Time_index, initialize=total_load_time_index, within=Any)  # total load for each time index

    # # load_bus_time_index_dict = {}
    # load_bus_time_index_dict = {}
    # for time_index in model1.Time_index:
    #     for bus_index in model1.Bus_index:
    #         load_bus_time_index_dict[bus_index, time_index] = model1.base_case_load_dict[bus_index] * model1.expected_load_power_multiplier[bus_index, time_index] # load, time: value
    # # P-load should also be time indexed
    # model1.P_load = Param(model1.Bus_index, model1.Time_index, initialize=load_bus_time_index_dict)  # this dictionary contain only required time.is dictionary will

    ## dictionary required for fast reference
    model1.pyomo_bus_index_to_actual_index = dict(zip(model1.bus_df["py_index"], model1.bus_df["bus_number"]))
    model1.actual_bus_index_to_pyomo_bus_index = dict(zip(model1.bus_df["bus_number"], model1.bus_df["py_index"]))

    model1.bus_type = Param(model1.Bus_index, initialize=dict(zip(model1.bus_df["py_index"], model1.bus_df["bus_type"])), within=Any)
    model1.bus_conductance = Param(model1.Bus_index, initialize=dict(zip(model1.bus_df["py_index"], model1.bus_df["Gs"])), within=Any)
    model1.bus_susceptance = Param(model1.Bus_index, initialize=dict(zip(model1.bus_df["py_index"], model1.bus_df["Bs"])), within=Any)

    # fast reference to pyomo line index from from bus line index
    model1.from_to_bus_To_pyomo_index = {(row["from_bus"], row["to_bus"]): row["py_index"] for index, row in
                                         model1.branch_df.iterrows()}

    # assigning parameters to each line
    model1.from_bus = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["from_bus"])), within=Any)
    model1.to_bus = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["to_bus"])), within=Any)
    model1.branch_r = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["r"])), within=Any)
    model1.branch_x = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["x"])), within=Any)
    model1.branch_b = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["b"])), within=Any)
    model1.branch_rating = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["line_rate"])), within=Any)
    model1.branch_tap_ratio = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["off_tap"])), within=Any)
    model1.branch_phase_shift = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["phase_shift"])), within=Any)
    model1.branch_status = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["status"])), within=Any)
    model1.branch_min_angle = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["min_angle_diff"])), within=Any)  # angle in degree here
    model1.branch_max_angle = Param(model1.Branch_index, initialize=dict(zip(model1.branch_df["py_index"], model1.branch_df["max_angle_diff"])), within=Any)  # angle in degree here

    # generators parameters loading
    # model1.gen_bus = Param(model1.Gen_index, initialize = dict(zip(model1.gen_df["py_index"], model1.gen_df["bus_number"]))) # this is actual bus number
    # model1.sch_gen_Pg = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_df["Pg"])))
    # model1.sch_gen_Qg = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_df["Qg"])))
    # model1.gen_status = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_df["status"])))
    model1.gen_Pmax = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_df["Pmax"])), within=Any)
    model1.gen_Pmin = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_df["Pmin"])), within=Any)

    if not 1 in model1.gen_cost_df["model"].tolist():  # if no piecewise linear cost model1 is present and quadratic present.
        model1.gen_cost = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"],
                                                                      zip(model1.gen_cost_df["c1"], model1.gen_cost_df["c2"],
                                                                          model1.gen_cost_df[
                                                                              "c3"]))), within=Any)  # polynomials function is used, quadratic

    else:  # for piecewise linear model1, slopes and interecept info required to model1 cost, below 5 functions are for 7000 bus system where 6 pairs are provided
        model1.gen_cost_alpha_1 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["alpha_1"])), within=Any)
        model1.gen_cost_beta_1 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["beta_1"])), within=Any)
        model1.gen_cost_alpha_2 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["alpha_2"])), within=Any)
        model1.gen_cost_beta_2 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["beta_2"])), within=Any)
        model1.gen_cost_alpha_3 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["alpha_3"])), within=Any)
        model1.gen_cost_beta_3 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["beta_3"])), within=Any)
        model1.gen_cost_alpha_4 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["alpha_4"])), within=Any)
        model1.gen_cost_beta_4 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["beta_4"])), within=Any)
        model1.gen_cost_alpha_5 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["alpha_5"])), within=Any)
        model1.gen_cost_beta_5 = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["beta_5"])), within=Any)

        # for regultion cost related, use last pair rate
        model1.gen_regulation_cost_piecewise_related = Param(model1.Gen_index, initialize=dict(zip(model1.gen_df["py_index"], model1.gen_cost_df["b6"] / model1.gen_cost_df["a6"])), within=Any)

    model1.gen_ramp = Param(model1.Gen_index, initialize=ramp_percentage_dict, within=Any)  # it should be dictionary as well
    # model1.gen_cost_polynomial = Param(model1.Gen_index, initialize=dict(
    #     zip(model1.gen_df["py_index"], model1.gen_cost_df["Num_polynomials"])))

    ## finding the pyomo index of generators present in given pyomo bus index and storing them in model1
    bus_index_generator_index_list = {py_bus_index: None for py_bus_index in
                                      model1.Bus_index}  # real bus number : py generators list
    model1.bus_index_generator_index_list = bus_index_generator_index_list
    for (gen_py_index, bus_index) in list(zip(model1.gen_df["py_index"], model1.gen_df["bus_number"])):
        py_bus_index = model1.actual_bus_index_to_pyomo_bus_index[bus_index]  # pyomo bus index of bus number
        if bus_index_generator_index_list[py_bus_index] is None:
            bus_index_generator_index_list[py_bus_index] = []
        bus_index_generator_index_list[py_bus_index].append(gen_py_index)

    # py bus index : py generator index list
    model1.bus_generators_index_list = Param(model1.Bus_index, initialize=bus_index_generator_index_list, within=Any)  # all are py index stored in model1

    # processed heuristics values based on system size
    model1.line_rating_max = Param(initialize=float(sum(model1.gen_Pmax[_] for _ in model1.gen_Pmax)), within=Any)  # max line rating used when nothing is given
    model1.power_bigM = Param(initialize=float(sum(model1.gen_Pmax[_] for _ in model1.gen_Pmax)), within=Any)  # power big M variable

    ######################## Declaring Pyomo variables #################

    model1.gen_Pg_ss = Var(model1.Gen_index, model1.Time_index, within=NonNegativeReals)  # generation from generator
    model1.theta_ss = Var(model1.Bus_index, model1.Time_index, bounds=(-2 * math.pi, 2 * math.pi), within=Reals)
    model1.Pij_ss = Var(model1.Branch_index, model1.Time_index, bounds=(-model1.line_rating_max, model1.line_rating_max), within=Reals)
    # model1.load_curtail_ss = Var(model1.Bus_index, model1.Time_index, within=NonNegativeReals)  # load curtailment from bus
    # model1.wind_curtail_ss = Var(model1.wind_Gen_index, model1.Time_index, within=NonNegativeReals)  # wind curtailment from bus
    # model1.solar_curtail_ss = Var(model1.solar_Gen_index, model1.Time_index, within=NonNegativeReals) # solar curtailment from bus
    # model1.gen_curtail_ss = Var(model1.Gen_index_exc_wind_solar, model1.Time_index, within=NonNegativeReals)  # generator curtailment from bus

    ################################## Constraints ####################

    G = nx.DiGraph(list(zip(model1.branch_df["from_bus"], model1.branch_df["to_bus"])))
    model1.G = G

    ## power balance constraint ##
    def power_balance_constraint(model1):
        model1.power_balance_ss = ConstraintList()

        for bus_index in model1.Bus_index:  # bus_index is pyomo bus index

            # find generators index connected to this bus
            generators_list = model1.bus_generators_index_list[bus_index]  # generator list pyomo index

            # finding wind generator index list connected to this bus
            if generators_list is not None:
                generators_list_wind = generators_list - model1.Gen_index_exc_wind_solar - model1.solar_Gen_index  # check later
                generators_list_solar = generators_list - model1.Gen_index_exc_wind_solar - model1.wind_Gen_index
                generators_list_exclude_wind_solar = generators_list - generators_list_wind - generators_list_solar
            else:
                generators_list_wind = None
                generators_list_solar = None
                generators_list_exclude_wind_solar = None

            actual_bus_number = model1.pyomo_bus_index_to_actual_index[bus_index]
            actual_parent_bus_list = list(G.predecessors(actual_bus_number))
            actual_child_bus_list = list(G.successors(actual_bus_number))
            # parent_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_parent_bus_list] #getting corresponding pyomo bus index
            # child_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_child_bus_list]
            parent_line_index_list = [model1.from_to_bus_To_pyomo_index[_, actual_bus_number] for _ in
                                      actual_parent_bus_list]  # from line pyomo line index
            child_line_index_list = [model1.from_to_bus_To_pyomo_index[actual_bus_number, _] for _ in
                                     actual_child_bus_list]  # to line pyomo line index

            if generators_list_exclude_wind_solar is None:
                generators_list_exclude_wind_solar = []  # assign to empty ;ist if None to deal with error
            if generators_list_wind is None:
                generators_list_wind = []  # assign to empty ;ist if None to deal with error

            if generators_list_solar is None:
                generators_list_solar = []  # assign to empty ;ist if None to deal with error

            for time_index in model1.Time_index:  # for all time

                # model1.power_balance_ss.add(sum(model1.gen_Pg_ss[_ ,time_index]*gen_decision_resolution[_] - model1.gen_curtail_ss[_ ,time_index] for _ in generators_list_exclude_wind_solar) \
                #                            + sum(model1.gen_Pg_ss[_ ,time_index]*gen_decision_resolution[_] - model1.wind_curtail_ss[_ ,time_index] for _ in generators_list_wind) \
                #                            + sum(model1.gen_Pg_ss[_ ,time_index]*gen_decision_resolution[_] - model1.solar_curtail_ss[_ ,time_index] for _ in generators_list_solar) \
                #                            + sum(model1.Pij_ss[_ ,time_index] for _ in parent_line_index_list) == \
                #                            sum(model1.Pij_ss[_ ,time_index] for _ in child_line_index_list) \
                #                            + model1.base_case_load_dict[bus_index] * model1.expected_load_power_multiplier[bus_index, time_index] \
                #                            + model1.bus_conductance[bus_index] - model1.load_curtail_ss[bus_index ,time_index])

                # just for checking, making decisions which meets expected values.
                model1.power_balance_ss.add(sum(model1.gen_Pg_ss[_, time_index] * gen_decision_resolution[_] for _ in generators_list_exclude_wind_solar) \
                                            + sum(model1.gen_Pg_ss[_, time_index] * gen_decision_resolution[_] for _ in generators_list_wind) \
                                            + sum(model1.gen_Pg_ss[_, time_index] * gen_decision_resolution[_] for _ in generators_list_solar) \
                                            + sum(model1.Pij_ss[_, time_index] for _ in parent_line_index_list) == \
                                            sum(model1.Pij_ss[_, time_index] for _ in child_line_index_list) \
                                            + model1.base_case_load_dict[bus_index] * model1.expected_load_power_multiplier[bus_index, time_index] \
                                            + model1.bus_conductance[bus_index])
        return model1

    ## assign wind power as expected value, you can consider this as a parameter but its fine.
    def wind_power_generator_assign_ss(model1, gen_index, time_index):
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] == model1.expected_wind_power_multiplier[gen_index, time_index] * model1.gen_Pmax[gen_index]

    def solar_power_generator_assign_ss(model1, gen_index, time_index):  # added on 5/20/2025 for solar
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] == model1.expected_solar_power_multiplier[gen_index, time_index] * model1.gen_Pmax[gen_index]

    # wind curtailment should be less than or equal to available wind power.
    def wind_power_curtail_limit_ss(model1, gen_index, time_index):  # added on 5/25/2025
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] >= model1.wind_curtail_ss[gen_index, time_index]

    # solar curtialment should be less than or equal to available solar power.
    def solar_power_curtail_limit_ss(model1, gen_index, time_index):  # added on 5/25/2025
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] >= model1.solar_curtail_ss[gen_index, time_index]

        ##### generator limit consraints   ####

    def gen_lower_limit_rule_ss(model1, gen_index, time_index):  # lower limit
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] >= model1.gen_Pmin[gen_index]

    def gen_upper_limit_rule_ss(model1, gen_index, time_index):  # upper limit
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] <= model1.gen_Pmax[gen_index]

        #######  line flow calculation constraint ###

    def line_flow_calculation_const_rule_ss(model1, line_index, time_index):
        actual_from_bus_index = model1.from_bus[line_index]
        actual_to_bus_index = model1.to_bus[line_index]
        from_bus_index = model1.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model1.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        xij = model1.branch_tap_ratio[line_index] * model1.branch_x[line_index]  # reactance of line
        return model1.Pij_ss[line_index, time_index] == (model1.theta_ss[from_bus_index, time_index] - model1.theta_ss[to_bus_index, time_index]) / xij * model1.baseMVA

        #### Line rating constraint ######

    def line_rating_lower_limit_rule_ss(model1, line_index, time_index):
        if model1.branch_rating[line_index] == 0:
            return model1.Pij_ss[line_index, time_index] >= -model1.line_rating_max
        else:
            return model1.Pij_ss[line_index, time_index] >= -model1.branch_rating[line_index]

    def line_rating_upper_limit_rule_ss(model1, line_index, time_index):
        if model1.branch_rating[line_index] == 0:
            return model1.Pij_ss[line_index, time_index] <= model1.line_rating_max
        else:
            return model1.Pij_ss[line_index, time_index] <= model1.branch_rating[line_index]

            ############ Line angle difference limit #############

    def line_angle_difference_lower_limit_rule_ss(model1, line_index, time_index):
        actual_from_bus_index = model1.from_bus[line_index]
        actual_to_bus_index = model1.to_bus[line_index]
        from_bus_index = model1.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model1.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model1.theta_ss[from_bus_index, time_index] - model1.theta_ss[to_bus_index, time_index]) >= model1.branch_min_angle[line_index] * model1.deg2rad

    def line_angle_difference_upper_limit_rule_ss(model1, line_index, time_index):
        actual_from_bus_index = model1.from_bus[line_index]
        actual_to_bus_index = model1.to_bus[line_index]
        from_bus_index = model1.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model1.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model1.theta_ss[from_bus_index, time_index] - model1.theta_ss[to_bus_index, time_index]) <= model1.branch_max_angle[line_index] * model1.deg2rad

    ## Ramp rate limit ##
    def ramp_rate_lower_limit_rule_ss(model1, gen_index, time_index):
        if time_index == 0:
            return Constraint.Skip
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] - model1.gen_Pg_ss[gen_index, time_index - 1] * gen_decision_resolution[gen_index] >= \
            -model1.gen_ramp[gen_index] * model1.gen_Pmax[gen_index] * model1.interval_minutes / 100  # ramp_value = % of rating

    def ramp_rate_upper_limit_rule_ss(model1, gen_index, time_index):
        if time_index == 0:
            return Constraint.Skip
        return model1.gen_Pg_ss[gen_index, time_index] * gen_decision_resolution[gen_index] - model1.gen_Pg_ss[gen_index, time_index - 1] * gen_decision_resolution[gen_index] <= \
            model1.gen_ramp[gen_index] * model1.gen_Pmax[gen_index] * model1.interval_minutes / 100

        # slack bus angle constraint

    def slack_bus_angle_assign_rule_ss(model1, time_index):
        return model1.theta_ss[model1.slack_bus, time_index] == model1.slack_bus_angle

    ## constraints calling
    # power balance
    model1 = power_balance_constraint(model1=model1)

    # generator lower limit, note that exc wind is passed, as 0 value from wind power is also possible
    model1.gen_lower_limit_const_ss_const = Constraint(model1.Gen_index_exc_wind_solar, model1.Time_index, rule=gen_lower_limit_rule_ss)

    # generator upper limit, all gen index are passed
    model1.gen_upper_limit_const_ss_const = Constraint(model1.Gen_index_exc_wind_solar, model1.Time_index, rule=gen_upper_limit_rule_ss)

    # line flow calculation constraint
    model1.line_flow_calculation_const_ss_const = Constraint(model1.Branch_index, model1.Time_index, rule=line_flow_calculation_const_rule_ss)

    # line rating lower constraint
    model1.line_rating_lower_const_ss_const = Constraint(model1.Branch_index, model1.Time_index, rule=line_rating_lower_limit_rule_ss)

    # line rating upper constraint
    model1.line_rating_upper_const_ss_const = Constraint(model1.Branch_index, model1.Time_index, rule=line_rating_upper_limit_rule_ss)

    # # line angle difference lower limit, here relaxed as data says to relax being 0 value in both lower and upper.
    # model1.line_angle_difference_lower_limit_ss = Constraint(model1.Branch_index, model1.Time_index,
    #                                                         rule=line_angle_difference_lower_limit_rule_ss)
    # # line angle difference upper limit
    # model1.line_angle_difference_upper_limit_ss = Constraint(model1.Branch_index, model1.Time_index,
    #                                                         rule=line_angle_difference_upper_limit_rule_ss)
    # assigning expected wind power generation
    model1.wind_power_expected_assign_ss_const = Constraint(model1.wind_Gen_index, model1.Time_index, rule=wind_power_generator_assign_ss)

    # assigning expected solar power generation
    model1.solar_power_expected_assign_ss_const = Constraint(model1.solar_Gen_index, model1.Time_index, \
                                                             rule=solar_power_generator_assign_ss)

    # limiting wind power curtail
    # model1.wind_power_curtail_limiting_ss_const = Constraint(model1.wind_Gen_index, model1.Time_index, rule=wind_power_curtail_limit_ss)

    # limiting solar power curtail
    # model1.solar_power_curtail_limiting_ss_const = Constraint(model1.solar_Gen_index, model1.Time_index, rule=solar_power_curtail_limit_ss)

    # ramp rate lower limit connecting two consecutive time
    model1.ramp_rate_lower_limit_ss_const = Constraint(model1.Gen_index_exc_wind_solar, model1.Time_index, \
                                                       rule=ramp_rate_lower_limit_rule_ss)
    # ramp rate lower limit connecting two consecutive time
    model1.ramp_rate_upper_limit_ss_const = Constraint(model1.Gen_index_exc_wind_solar, model1.Time_index, \
                                                       rule=ramp_rate_upper_limit_rule_ss)

    # slack bus angle
    # slack bus angle constraint
    model1.slack_bus_angle_const_ss_const = Constraint(model1.Time_index, rule=slack_bus_angle_assign_rule_ss)

    # objective function

    # for quadratic cost polynomial 2
    # def objective_function_rule_ss(model1):
    #     if not 1 in model1.gen_cost_df["model1"].tolist(): # if no piecewise linear cost model1 is present
    #         model1.first_stage_objective =  sum(model1.gen_cost[_][0] * model1.gen_Pg_ss[_, time_index] ** 2 + model1.gen_cost[_][1] * model1.gen_Pg_ss[_,time_index] \
    #                    + model1.gen_cost[_][2] + model1.gen_curtail_ss[_, time_index]*model1.gen_curtail_cost_rate for _ in model1.Gen_index_exc_wind_solar for time_index in model1.Time_index)\
    #                    + sum(model1.load_curtail_ss[_,time_index]*model1.load_curtail_cost_rate\
    #                    for _ in model1.Bus_index for time_index in model1.Time_index) + sum(model1.wind_curtail_ss[_,time_index]*model1.wind_curtail_cost_rate for _ in\
    #                    model1.wind_Gen_index for time_index in model1.Time_index) + sum(model1.solar_curtail_ss[_,time_index]*model1.solar_curtail_cost_rate for _ in\
    #                    model1.solar_Gen_index for time_index in model1.Time_index)
    #         return model1
    #
    #     else: # model1ed for 6 pairs of piecewise related to 7000 bus system, added on 9/2/2025
    #         # define variable first
    #         model1.gen_cost_piecewise = Var(model1.Gen_index_exc_wind_solar, model1.Time_index, within=NonNegativeReals)
    #
    #         # writing objective function
    #         model1.first_stage_objective = sum(model1.gen_cost_piecewise[_, time_index] + model1.gen_curtail_ss[_, time_index] * model1.gen_curtail_cost_rate\
    #                                           for _ in model1.Gen_index_exc_wind_solar for time_index in model1.Time_index) \
    #                                           + sum(model1.load_curtail_ss[_, time_index] * model1.load_curtail_cost_rate \
    #                                           for _ in model1.Bus_index for time_index in model1.Time_index) + sum(model1.wind_curtail_ss[_, time_index] * model1.wind_curtail_cost_rate \
    #                                           for _ in model1.wind_Gen_index for time_index in model1.Time_index) + sum(model1.solar_curtail_ss[_, time_index] * model1.solar_curtail_cost_rate\
    #                                           for _ in model1.solar_Gen_index for time_index in model1.Time_index)
    #
    #         # now adding constraints
    #         model1.piecewise_linear_cost_constraint_ss = ConstraintList()
    #         for gen_index in model1.Gen_index_exc_wind_solar:
    #             for time_index in model1.Time_index:
    #                 # five functions model1ed with epigraph
    #                 model1.piecewise_linear_cost_constraint_ss.add(model1.gen_cost_piecewise[gen_index, time_index] >= model1.gen_cost_alpha_1[gen_index]*model1.gen_Pg_ss[gen_index, time_index] + model1.gen_cost_beta_1[gen_index])
    #                 model1.piecewise_linear_cost_constraint_ss.add(model1.gen_cost_piecewise[gen_index, time_index] >= model1.gen_cost_alpha_2[gen_index]*model1.gen_Pg_ss[gen_index, time_index] + model1.gen_cost_beta_2[gen_index])
    #                 model1.piecewise_linear_cost_constraint_ss.add(model1.gen_cost_piecewise[gen_index, time_index] >= model1.gen_cost_alpha_3[gen_index]*model1.gen_Pg_ss[gen_index, time_index] + model1.gen_cost_beta_3[gen_index])
    #                 model1.piecewise_linear_cost_constraint_ss.add(model1.gen_cost_piecewise[gen_index, time_index] >= model1.gen_cost_alpha_4[gen_index]*model1.gen_Pg_ss[gen_index, time_index] + model1.gen_cost_beta_4[gen_index])
    #                 model1.piecewise_linear_cost_constraint_ss.add(model1.gen_cost_piecewise[gen_index, time_index] >= model1.gen_cost_alpha_5[gen_index]*model1.gen_Pg_ss[gen_index, time_index] + model1.gen_cost_beta_5[gen_index])
    #
    #         return model1

    # ------------- BEFORE objective section -------------
    is_piecewise = (1 in model1.gen_cost_df["model"].tolist())

    if is_piecewise and not use_first_stage_cost_to_second_stage_flag:  # if piecewise and generation dispatch cost is considered in first stage
        # declare the epigraph var once (outside the expr rule)
        model1.gen_cost_piecewise = Var(model1.Gen_index_exc_wind_solar, model1.Time_index, within=NonNegativeReals)

        # add epigraph constraints once (outside the expr rule)
        model1.piecewise_linear_cost_constraint_ss = ConstraintList()
        for g in model1.Gen_index_exc_wind_solar:
            for t in model1.Time_index:
                model1.piecewise_linear_cost_constraint_ss.add(
                    model1.gen_cost_piecewise[g, t] >= model1.gen_cost_alpha_1[g] * model1.gen_Pg_ss[g, t] * gen_decision_resolution[g] + model1.gen_cost_beta_1[g]
                )
                model1.piecewise_linear_cost_constraint_ss.add(
                    model1.gen_cost_piecewise[g, t] >= model1.gen_cost_alpha_2[g] * model1.gen_Pg_ss[g, t] * gen_decision_resolution[g] + model1.gen_cost_beta_2[g]
                )
                model1.piecewise_linear_cost_constraint_ss.add(
                    model1.gen_cost_piecewise[g, t] >= model1.gen_cost_alpha_3[g] * model1.gen_Pg_ss[g, t] * gen_decision_resolution[g] + model1.gen_cost_beta_3[g]
                )
                model1.piecewise_linear_cost_constraint_ss.add(
                    model1.gen_cost_piecewise[g, t] >= model1.gen_cost_alpha_4[g] * model1.gen_Pg_ss[g, t] * gen_decision_resolution[g] + model1.gen_cost_beta_4[g]
                )
                model1.piecewise_linear_cost_constraint_ss.add(
                    model1.gen_cost_piecewise[g, t] >= model1.gen_cost_alpha_5[g] * model1.gen_Pg_ss[g, t] * gen_decision_resolution[g] + model1.gen_cost_beta_5[g]
                )

    # for value function, variables

    if not epigraph_flag:  # maybe ignore this, since we always use epigraph compare to lambda method here.
        # for lambda method
        model1.y_for_obj_ss = Var(model1.Gen_decision_time_index, domain=Binary)
        model1.obj_function_constr_lambda = Constraint(model1.Gen_exc_wind_solar_time_index, rule=lambda model1, gen, t: sum([model1.y_for_obj_ss[gen, t, l] for l in gen_decision_space_dict[gen]]) == 1)
        model1.gen_decision_constr_lambda = Constraint(model1.Gen_exc_wind_solar_time_index, \
                                                       rule=lambda model1, gen, t: sum([model1.y_for_obj_ss[gen, t, l] * l for l in gen_decision_space_dict[gen]]) == model1.gen_Pg_ss[gen, t])

        def first_stage_cost_expr(m):
            if not is_piecewise:
                # including generator dispatch cost in first stage
                if not use_first_stage_cost_to_second_stage_flag:
                    return (
                            sum(m.gen_cost[g][0] * (m.gen_Pg_ss[g, t] * gen_decision_resolution[g]) ** 2 + m.gen_cost[g][1] * m.gen_Pg_ss[g, t] * gen_decision_resolution[g] + m.gen_cost[g][2]
                                + m.gen_curtail_ss[g, t] * m.gen_curtail_cost_rate
                                for g in m.Gen_index_exc_wind_solar for t in m.Time_index)
                            + sum(m.load_curtail_ss[i, t] * m.load_curtail_cost_rate for i in m.Bus_index for t in m.Time_index)
                            + sum(m.wind_curtail_ss[g, t] * m.wind_curtail_cost_rate for g in m.wind_Gen_index for t in m.Time_index)
                            + sum(m.solar_curtail_ss[g, t] * m.solar_curtail_cost_rate for g in m.solar_Gen_index for t in m.Time_index)
                            + 1 * sum([m.value_function_cost[g, t, l] * m.y_for_obj_ss[g, t, l] for g, t, l in m.Gen_decision_time_index])
                    )

                # not including generation dispatch cost
                else:
                    return (sum([m.value_function_cost[g, t, l] * m.y_for_obj_ss[g, t, l] for g, t, l in m.Gen_decision_time_index]))

            else:  # if piecewise, warning: for piecewise needs to update
                return (
                        sum(m.gen_cost_piecewise[g, t] + m.gen_curtail_ss[g, t] * m.gen_curtail_cost_rate
                            for g in m.Gen_index_exc_wind_solar for t in m.Time_index)
                        + sum(m.load_curtail_ss[i, t] * m.load_curtail_cost_rate for i in m.Bus_index for t in m.Time_index)
                        + sum(m.wind_curtail_ss[g, t] * m.wind_curtail_cost_rate for g in m.wind_Gen_index for t in m.Time_index)
                        + sum(m.solar_curtail_ss[g, t] * m.solar_curtail_cost_rate for g in m.solar_Gen_index for t in m.Time_index)
                        + sum([m.value_function_cost[g, t, l] * m.y_for_obj_ss[g, t, l] for g, t, l in m.Gen_decision_time_index]))

        #  Expression component
        model1.first_stage_objective = Expression(rule=first_stage_cost_expr)
        model1.objective = Objective(expr=model1.first_stage_objective, sense=minimize)


    else:  # otherwise use epigraph formulation, I am using this actually in economic dispatch

        # for epigraph variable
        model1.obj_epi_graph_variable_ss = Var(model1.Gen_exc_wind_solar_time_index, domain=Reals)

        # now adding epigraph constraints here
        model1.objective_epigraph_constraint = ConstraintList()
        for (gen, time, point) in model1.Gen_decision_time_index:
            model1.objective_epigraph_constraint.add(
                model1.value_function_slope[gen, time, point] * (model1.gen_Pg_ss[gen, time] - int(point)) + model1.value_function_cost[gen, time, point] <= model1.obj_epi_graph_variable_ss[gen, time])

        def first_stage_cost_expr(m):
            if not is_piecewise:  # if not piecewise
                if not use_first_stage_cost_to_second_stage_flag:  # if generation cost not transferred to second stage, did not work well this one, so transfered.
                    return (
                            sum(m.gen_cost[g][0] * (m.gen_Pg_ss[g, t] * gen_decision_resolution[g]) ** 2 + m.gen_cost[g][1] * m.gen_Pg_ss[g, t] * gen_decision_resolution[g] + m.gen_cost[g][2]
                                + m.gen_curtail_ss[g, t] * m.gen_curtail_cost_rate
                                for g in m.Gen_index_exc_wind_solar for t in m.Time_index)
                            + sum(m.load_curtail_ss[i, t] * m.load_curtail_cost_rate for i in m.Bus_index for t in m.Time_index)
                            + sum(m.wind_curtail_ss[g, t] * m.wind_curtail_cost_rate for g in m.wind_Gen_index for t in m.Time_index)
                            + sum(m.solar_curtail_ss[g, t] * m.solar_curtail_cost_rate for g in m.solar_Gen_index for t in m.Time_index)
                            + sum([model1.obj_epi_graph_variable_ss[g, t] for (g, t) in model1.Gen_exc_wind_solar_time_index]))
                else:  # transfer first stage generation cost to second stage
                    return (sum([model1.obj_epi_graph_variable_ss[g, t] for (g, t) in model1.Gen_exc_wind_solar_time_index]))

            else:  # else piecewise cost
                if not use_first_stage_cost_to_second_stage_flag:
                    return (
                            sum(m.gen_cost_piecewise[g, t] + m.gen_curtail_ss[g, t] * m.gen_curtail_cost_rate
                                for g in m.Gen_index_exc_wind_solar for t in m.Time_index)
                            + sum(m.load_curtail_ss[i, t] * m.load_curtail_cost_rate for i in m.Bus_index for t in m.Time_index)
                            + sum(m.wind_curtail_ss[g, t] * m.wind_curtail_cost_rate for g in m.wind_Gen_index for t in m.Time_index)
                            + sum(m.solar_curtail_ss[g, t] * m.solar_curtail_cost_rate for g in m.solar_Gen_index for t in m.Time_index)
                            + sum([model1.obj_epi_graph_variable_ss[g, t] for (g, t) in model1.Gen_exc_wind_solar_time_index]))

                else:  # transfer first stage generation cost to second stage
                    return (sum([model1.obj_epi_graph_variable_ss[g, t] for (g, t) in model1.Gen_exc_wind_solar_time_index]))

        #  Expression component
        model1.first_stage_objective = Expression(rule=first_stage_cost_expr)
        model1.objective = Objective(expr=model1.first_stage_objective, sense=minimize)

    # # for linear cost polynomial 1
    # def objective_function_rule_ss(model1):
    #     return sum(model1.gen_cost[_][0]*model1.gen_Pg_ss[_] + model1.gen_cost[_][1] for _ in model1.Gen_index)

    # objective function calling
    # model1 = objective_function_rule_ss(model1 = model1)
    return model1


## second stage ##
def second_stage_model(gen_decision_resolution, stage1_gen_dispatch_solutions, bus_df, gen_df, gen_cost_df, branch_df, interval_minutes, load_curtail_cost_rate, wind_curtail_cost_rate, \
                       solar_curtail_cost_rate, gen_curtail_cost_rate, time_steps, wind_gen_index_list, solar_gen_index_list, baseMVA, ramp_percentage_dict, use_first_stage_cost_to_second_stage_flag, \
                       wind_power_available_multiplier_dict, load_power_available_multiplier_dict, solar_power_available_multiplier_dict, consider_only_committed_generator_flag, \
                       generator_up_reserve_cost_multiplier, generator_down_reserve_cost_multiplier, flat_regulation_cost_flag, flat_regulation_cost, wind_gen_expected_power_multiplier_dict, \
                       load_expected_power_multiplier_dict, solar_gen_expected_power_multiplier_dict):
    # modeling
    model = ConcreteModel()

    # loading flags
    # model.consider_only_committed_generator_flag = consider_only_committed_generator_flag

    # loading data
    model.bus_df = bus_df
    model.gen_df = gen_df
    model.gen_cost_df = gen_cost_df
    model.branch_df = branch_df
    # model.ramp_percentage =  ramp_percentage
    model.interval_minutes = interval_minutes  # in minutes
    model.load_curtail_cost_rate = Param(initialize=load_curtail_cost_rate, within=Any)
    model.wind_curtail_cost_rate = Param(initialize=wind_curtail_cost_rate, within=Any)
    model.solar_curtail_cost_rate = Param(initialize=solar_curtail_cost_rate, within=Any)
    model.gen_curtail_cost_rate = Param(initialize=gen_curtail_cost_rate, within=Any)

    # Sets
    model.Time_index = Set(initialize=range(time_steps))  # time steps considered 0,1,2...
    model.Bus_index = Set(initialize=model.bus_df["py_index"])  # 0,1,2,..
    model.Branch_index = Set(initialize=model.branch_df["py_index"])  # 0,1,2,...
    model.Gen_index = Set(initialize=model.gen_df["py_index"])  # 0,1,2,...

    # if model.consider_only_committed_generator_flag:
    #     model.Gen_index = Set(initialize=model.gen_df[model.gen_df["status"] == 1]["py_index"])

    model.wind_Gen_index = Set(initialize=wind_gen_index_list)  # index of wind generator # wind py index for eg, 3,6,8,.
    model.solar_Gen_index = Set(initialize=solar_gen_index_list)
    model.Gen_index_exc_wind_solar = model.Gen_index - model.wind_Gen_index - model.solar_Gen_index  # excluding wind and solar generator

    # parameters
    model.nBranches = Param(initialize=len(model.branch_df), within=Any)
    model.nBuses = Param(initialize=len(model.bus_df), within=Any)
    model.nGens = Param(initialize=len(model.gen_df), within=Any)
    model.deg2rad = Param(initialize=math.pi / 180, within=Any)
    model.baseMVA = Param(initialize=baseMVA, within=Any)
    model.slack_bus = Param(initialize=bus_df[bus_df["bus_type"] == 3]["py_index"].iat[0], within=Any)  # pyomo index of slack bus
    model.slack_bus_angle = Param(initialize=0, within=Any)
    # model.ramp_percentage = Param(model.Gen_index, initialize = ramp_percentage_dict) # ramp percentage for each generator
    # using expected wind power dict for required/considered time only, just fopr geenralixation so that no need to define separate dictionary from main file to each different stime scenario

    wind_gen_expected_power_multiplier_dict_required = {(gen_index, time_index): wind_gen_expected_power_multiplier_dict[gen_index, time_index] for gen_index in model.wind_Gen_index \
                                                        for time_index in model.Time_index}
    model.expected_wind_power_multiplier = Param(model.wind_Gen_index, model.Time_index, initialize=wind_gen_expected_power_multiplier_dict_required, within=Any)  # wind, time: value

    # using expected solar power dict for required/considered time only, just fopr geenralixation so that no need to define separate dictionary from main file to each different stime scenario
    solar_gen_expected_power_multiplier_dict_required = {(gen_index, time_index): solar_gen_expected_power_multiplier_dict[gen_index, time_index] for gen_index in \
                                                         model.solar_Gen_index for time_index in model.Time_index}
    model.expected_solar_power_multiplier = Param(model.solar_Gen_index, model.Time_index, \
                                                  initialize=solar_gen_expected_power_multiplier_dict_required, within=Any)  # solar, time: value

    # for load
    expected_power_multiplier_dict_required = {(bus_index, time_index): load_expected_power_multiplier_dict[bus_index, time_index] for bus_index in model.Bus_index \
                                               for time_index in model.Time_index}
    model.expected_load_power_multiplier = Param(model.Bus_index, model.Time_index, initialize=expected_power_multiplier_dict_required, within=Any)  # load, time: value

    # dictionary for deterministic time based value for load
    base_case_load_dict = dict(zip(model.bus_df["py_index"], model.bus_df["Pd"]))  # base load dictionary
    model.base_case_load_dict = Param(model.Bus_index, initialize=base_case_load_dict, within=Any)

    # finding total load, will be required to find reserve value
    total_load_time_index = {}
    for time_index in model.Time_index:
        total_load_time_index[time_index] = sum(model.base_case_load_dict[bus_index] * model.expected_load_power_multiplier[bus_index, time_index] for bus_index in model.Bus_index)
    model.total_load = Param(model.Time_index, initialize=total_load_time_index, within=Any)  # total load for each time index

    # # load_bus_time_index_dict = {}
    # load_bus_time_index_dict = {}
    # for time_index in model.Time_index:
    #     for bus_index in model.Bus_index:
    #         load_bus_time_index_dict[bus_index, time_index] = model.base_case_load_dict[bus_index] * model.expected_load_power_multiplier[bus_index, time_index] # load, time: value
    # # P-load should also be time indexed
    # model.P_load = Param(model.Bus_index, model.Time_index, initialize=load_bus_time_index_dict)  # this dictionary contain only required time.is dictionary will

    ## dictionary required for fast reference
    model.pyomo_bus_index_to_actual_index = dict(zip(model.bus_df["py_index"], model.bus_df["bus_number"]))
    model.actual_bus_index_to_pyomo_bus_index = dict(zip(model.bus_df["bus_number"], model.bus_df["py_index"]))

    model.bus_type = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["bus_type"])), within=Any)
    model.bus_conductance = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["Gs"])), within=Any)
    model.bus_susceptance = Param(model.Bus_index, initialize=dict(zip(model.bus_df["py_index"], model.bus_df["Bs"])), within=Any)

    # fast reference to pyomo line index from from bus line index
    model.from_to_bus_To_pyomo_index = {(row["from_bus"], row["to_bus"]): row["py_index"] for index, row in
                                        model.branch_df.iterrows()}

    # assigning parameters to each line
    model.from_bus = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["from_bus"])), within=Any)
    model.to_bus = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["to_bus"])), within=Any)
    model.branch_r = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["r"])), within=Any)
    model.branch_x = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["x"])), within=Any)
    model.branch_b = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["b"])), within=Any)
    model.branch_rating = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["line_rate"])), within=Any)
    model.branch_tap_ratio = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["off_tap"])), within=Any)
    model.branch_phase_shift = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["phase_shift"])), within=Any)
    model.branch_status = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["status"])), within=Any)
    model.branch_min_angle = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["min_angle_diff"])), within=Any)  # angle in degree here
    model.branch_max_angle = Param(model.Branch_index, initialize=dict(zip(model.branch_df["py_index"], model.branch_df["max_angle_diff"])), within=Any)  # angle in degree here

    # generators parameters loading
    # model.gen_bus = Param(model.Gen_index, initialize = dict(zip(model.gen_df["py_index"], model.gen_df["bus_number"]))) # this is actual bus number
    # model.sch_gen_Pg = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Pg"])))
    # model.sch_gen_Qg = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Qg"])))
    # model.gen_status = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["status"])))
    model.gen_Pmax = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Pmax"])), within=Any)
    model.gen_Pmin = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_df["Pmin"])), within=Any)

    if not 1 in model.gen_cost_df["model"].tolist():  # if no piecewise linear cost model is present and quadratic present.
        model.gen_cost = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"],
                                                                    zip(model.gen_cost_df["c1"], model.gen_cost_df["c2"],
                                                                        model.gen_cost_df[
                                                                            "c3"]))), within=Any)  # polynomials function is used, quadratic

    else:  # for piecewise linear model, slopes and interecept info required to model cost, below 5 functions are for 7000 bus system where 6 pairs are provided
        model.gen_cost_alpha_1 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["alpha_1"])), within=Any)
        model.gen_cost_beta_1 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["beta_1"])), within=Any)
        model.gen_cost_alpha_2 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["alpha_2"])), within=Any)
        model.gen_cost_beta_2 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["beta_2"])), within=Any)
        model.gen_cost_alpha_3 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["alpha_3"])), within=Any)
        model.gen_cost_beta_3 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["beta_3"])), within=Any)
        model.gen_cost_alpha_4 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["alpha_4"])), within=Any)
        model.gen_cost_beta_4 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["beta_4"])), within=Any)
        model.gen_cost_alpha_5 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["alpha_5"])), within=Any)
        model.gen_cost_beta_5 = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["beta_5"])), within=Any)

        # for regultion cost related, use last pair rate
        model.gen_regulation_cost_piecewise_related = Param(model.Gen_index, initialize=dict(zip(model.gen_df["py_index"], model.gen_cost_df["b6"] / model.gen_cost_df["a6"])), within=Any)

    model.gen_ramp = Param(model.Gen_index, initialize=ramp_percentage_dict, within=Any)  # it should be dictionary as well
    # model.gen_cost_polynomial = Param(model.Gen_index, initialize=dict(
    #     zip(model.gen_df["py_index"], model.gen_cost_df["Num_polynomials"])))

    ## finding the pyomo index of generators present in given pyomo bus index and storing them in model
    bus_index_generator_index_list = {py_bus_index: None for py_bus_index in
                                      model.Bus_index}  # real bus number : py generators list
    model.bus_index_generator_index_list = bus_index_generator_index_list
    for (gen_py_index, bus_index) in list(zip(model.gen_df["py_index"], model.gen_df["bus_number"])):
        py_bus_index = model.actual_bus_index_to_pyomo_bus_index[bus_index]  # pyomo bus index of bus number
        if bus_index_generator_index_list[py_bus_index] is None:
            bus_index_generator_index_list[py_bus_index] = []
        bus_index_generator_index_list[py_bus_index].append(gen_py_index)

    # py bus index : py generator index list
    model.bus_generators_index_list = Param(model.Bus_index, initialize=bus_index_generator_index_list, within=Any)  # all are py index stored in model

    # processed heuristics values based on system size
    model.line_rating_max = Param(initialize=float(sum(model.gen_Pmax[_] for _ in model.gen_Pmax)), within=Any)  # max line rating used when nothing is given
    model.power_bigM = Param(initialize=float(sum(model.gen_Pmax[_] for _ in model.gen_Pmax)), within=Any)  # power big M variable

    G = nx.DiGraph(list(zip(model.branch_df["from_bus"], model.branch_df["to_bus"])))
    model.G = G

    # second stage parameters
    # upper reserve capacity of generator, actually here, regulating reserve index should be used.
    model.gen_up_reserve_capacity = Param(model.Gen_index_exc_wind_solar, model.Time_index, initialize=model.power_bigM)  # will replace later with values
    # lower reserve capacity of generator
    model.gen_down_reserve_capacity = Param(model.Gen_index_exc_wind_solar, model.Time_index, initialize=model.power_bigM)
    # model.generator_up_reserve_cost_multiplier = Param(initialize=generator_up_reserve_cost_multiplier, within=Any)  # not utilized # multiplier for up reserve cost

    if 1 in model.gen_cost_df["model"].tolist():  # if piecewise linear cost model is present, useful for 7000 bus system
        # regulation cost for generator
        if not flat_regulation_cost_flag:
            # regulating reserve cost of generator, should be higher than maximum cost of genertor
            model.gen_up_reserve_cost_rate = Param(model.Gen_index, initialize={_: generator_up_reserve_cost_multiplier * model.gen_regulation_cost_piecewise_related[_] for _ in model.Gen_index})  # initialize it with cost to increase generation
            # regulating down reserve cost of generator, should be higher than maximum price of generator cost
            model.gen_down_reserve_cost_rate = Param(model.Gen_index, initialize={_: generator_down_reserve_cost_multiplier * model.gen_regulation_cost_piecewise_related[_] for _ in model.Gen_index})  # initialize it with cost to reduce generation
        else:
            model.gen_up_reserve_cost_rate = Param(model.Gen_index, initialize={_: flat_regulation_cost for _ in model.Gen_index})  # initialize it with cost to increase generation
            # regulating down reserve cost of generator, should be higher than maximum price of generator cost
            model.gen_down_reserve_cost_rate = Param(model.Gen_index, initialize={_: flat_regulation_cost for _ in model.Gen_index})

    else:  # if piecewise is not present, useful for other bus system
        if not flat_regulation_cost_flag:
            # regulating reserve cost of generator, should be higher than maximum cost of genertor
            model.gen_up_reserve_cost_rate = Param(model.Gen_index, initialize={_: generator_up_reserve_cost_multiplier * model.gen_cost[_][1] for _ in model.Gen_index})  # initialize it with cost to increase generation
            # regulating down reserve cost of generator, should be higher than maximum price of generator cost
            model.gen_down_reserve_cost_rate = Param(model.Gen_index, initialize={_: generator_down_reserve_cost_multiplier * model.gen_cost[_][1] for _ in model.Gen_index})  # initialize it with cost to reduce generation
        else:
            model.gen_up_reserve_cost_rate = Param(model.Gen_index, initialize={_: flat_regulation_cost for _ in model.Gen_index})  # initialize it with cost to increase generation
            # regulating down reserve cost of generator, should be higher than maximum price of generator cost
            model.gen_down_reserve_cost_rate = Param(model.Gen_index, initialize={_: flat_regulation_cost for _ in model.Gen_index})

    # using available wind power dict for required/considered time only, just fopr generalization so that no need to define separate dictionary from main file to each different time scenario
    wind_power_available_multiplier_dict_required = {(gen_index, time_index): wind_power_available_multiplier_dict[gen_index, time_index] for gen_index in model.wind_Gen_index \
                                                     for time_index in model.Time_index}
    model.wind_power_available_multiplier = Param(model.wind_Gen_index, model.Time_index, mutable=True, initialize=wind_power_available_multiplier_dict_required)  # scenario dependent

    solar_power_available_multiplier_dict_required = {(gen_index, time_index): solar_power_available_multiplier_dict[gen_index, time_index] for gen_index in \
                                                      model.solar_Gen_index for time_index in model.Time_index}
    model.solar_power_available_multiplier = Param(model.solar_Gen_index, model.Time_index, mutable=True,
                                                   initialize=solar_power_available_multiplier_dict_required)
    load_power_available_multiplier_dict_required = {(bus_index, time_index): load_power_available_multiplier_dict[bus_index, time_index] for bus_index in model.Bus_index \
                                                     for time_index in model.Time_index}
    model.load_power_available_multiplier = Param(model.Bus_index, model.Time_index, mutable=True, initialize=load_power_available_multiplier_dict_required)
    ######################## Declaring second stage pyomo variables #################

    # regulating up power from generator, should be regulating generator index here if available
    model.gen_Pg_plus = Var(model.Gen_index_exc_wind_solar, model.Time_index, within=NonNegativeReals)  # added generation from generator, in MW
    # regulating down power from generator
    model.gen_Pg_minus = Var(model.Gen_index_exc_wind_solar, model.Time_index, within=NonNegativeReals)  # added generation from generator, in MW
    # angle of bus voltage once scenario is realized
    model.theta = Var(model.Bus_index, model.Time_index, bounds=(-2 * math.pi, 2 * math.pi), within=Reals)  # in rad
    # power flowing in line for given scenario
    model.Pij = Var(model.Branch_index, model.Time_index, bounds=(-model.line_rating_max, model.line_rating_max), within=Reals)  # in MW
    # load curtail in given scenario
    model.P_load_curtail = Var(model.Bus_index, model.Time_index, within=NonNegativeReals)  # in MW
    # wind power curtail in given scenario
    model.wind_power_curtail = Var(model.wind_Gen_index, model.Time_index, within=NonNegativeReals)  # in MW
    # solar curtail
    model.solar_power_curtail = Var(model.solar_Gen_index, model.Time_index, within=NonNegativeReals)  # in MW
    # generator curtail in given scenario
    model.gen_Pg_curtail = Var(model.Gen_index_exc_wind_solar, model.Time_index, within=NonNegativeReals)  # in MW

    # for vfa related

    model.dual = Suffix(direction=Suffix.IMPORT)  # for lagrange dual
    model.stage1_gen_dispatch_solutions = Param(model.Gen_index_exc_wind_solar * model.Time_index, initialize=stage1_gen_dispatch_solutions, mutable=True)
    model.gen_Pg = Var(model.Gen_index, model.Time_index, within=NonNegativeReals)

    # first stage transferred variables

    model.theta_ss = Var(model.Bus_index, model.Time_index, bounds=(-2 * math.pi, 2 * math.pi), within=Reals)
    model.Pij_ss = Var(model.Branch_index, model.Time_index, bounds=(-model.line_rating_max, model.line_rating_max), within=Reals)
    model.load_curtail_ss = Var(model.Bus_index, model.Time_index, within=NonNegativeReals)  # load curtailment from bus
    model.wind_curtail_ss = Var(model.wind_Gen_index, model.Time_index, within=NonNegativeReals)  # wind curtailment from bus
    model.solar_curtail_ss = Var(model.solar_Gen_index, model.Time_index, within=NonNegativeReals)  # solar curtailment from bus
    model.gen_curtail_ss = Var(model.Gen_index_exc_wind_solar, model.Time_index, within=NonNegativeReals)  # generator curtailment from bus

    # first stage transferred constraints

    ## power balance constraint ##
    def power_balance_constraint_ss(model):
        model.power_balance_ss = ConstraintList()

        for bus_index in model.Bus_index:  # bus_index is pyomo bus index

            # find generators index connected to this bus
            generators_list = model.bus_generators_index_list[bus_index]  # generator list pyomo index

            # finding wind generator index list connected to this bus
            if generators_list is not None:
                generators_list_wind = generators_list - model.Gen_index_exc_wind_solar - model.solar_Gen_index  # check later
                generators_list_solar = generators_list - model.Gen_index_exc_wind_solar - model.wind_Gen_index
                generators_list_exclude_wind_solar = generators_list - generators_list_wind - generators_list_solar
            else:
                generators_list_wind = None
                generators_list_solar = None
                generators_list_exclude_wind_solar = None

            actual_bus_number = model.pyomo_bus_index_to_actual_index[bus_index]
            actual_parent_bus_list = list(G.predecessors(actual_bus_number))
            actual_child_bus_list = list(G.successors(actual_bus_number))
            # parent_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_parent_bus_list] #getting corresponding pyomo bus index
            # child_bus_list = [actual_bus_index_to_pyomo_bus_index [_] for _ in actual_child_bus_list]
            parent_line_index_list = [model.from_to_bus_To_pyomo_index[_, actual_bus_number] for _ in
                                      actual_parent_bus_list]  # from line pyomo line index
            child_line_index_list = [model.from_to_bus_To_pyomo_index[actual_bus_number, _] for _ in
                                     actual_child_bus_list]  # to line pyomo line index

            if generators_list_exclude_wind_solar is None:
                generators_list_exclude_wind_solar = []  # assign to empty ;ist if None to deal with error
            if generators_list_wind is None:
                generators_list_wind = []  # assign to empty ;ist if None to deal with error

            if generators_list_solar is None:
                generators_list_solar = []  # assign to empty ;ist if None to deal with error

            for time_index in model.Time_index:  # for all time

                model.power_balance_ss.add(sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] - model.gen_curtail_ss[_, time_index] for _ in generators_list_exclude_wind_solar) \
                                           + sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] - model.wind_curtail_ss[_, time_index] for _ in generators_list_wind) \
                                           + sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] - model.solar_curtail_ss[_, time_index] for _ in generators_list_solar) \
                                           + sum(model.Pij_ss[_, time_index] for _ in parent_line_index_list) == \
                                           sum(model.Pij_ss[_, time_index] for _ in child_line_index_list) \
                                           + model.base_case_load_dict[bus_index] * model.expected_load_power_multiplier[bus_index, time_index] \
                                           + model.bus_conductance[bus_index] - model.load_curtail_ss[bus_index, time_index])

                # just for checking, without including curtailments in first stage
                # model.power_balance_ss.add(sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] for _ in generators_list_exclude_wind_solar) \
                #                            + sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] for _ in generators_list_wind) \
                #                            + sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] for _ in generators_list_solar) \
                #                            + sum(model.Pij_ss[_, time_index] for _ in parent_line_index_list) == \
                #                            sum(model.Pij_ss[_, time_index] for _ in child_line_index_list) \
                #                            + model.base_case_load_dict[bus_index] * model.expected_load_power_multiplier[bus_index, time_index] \
                #                            + model.bus_conductance[bus_index])
        return model

    ## assign wind power as expected value, you can consider this as a parameter but its fine.
    def wind_power_generator_assign_ss(model, gen_index, time_index):
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] == model.expected_wind_power_multiplier[gen_index, time_index] * model.gen_Pmax[gen_index]

    def solar_power_generator_assign_ss(model, gen_index, time_index):  # added on 5/20/2025 for solar
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] == model.expected_solar_power_multiplier[gen_index, time_index] * model.gen_Pmax[gen_index]

    # wind curtailment should be less than or equal to available wind power.
    def wind_power_curtail_limit_ss(model, gen_index, time_index):  # added on 5/25/2025
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] >= model.wind_curtail_ss[gen_index, time_index]

    # solar curtialment should be less than or equal to available solar power.
    def solar_power_curtail_limit_ss(model, gen_index, time_index):  # added on 5/25/2025
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] >= model.solar_curtail_ss[gen_index, time_index]

    #######  line flow calculation constraint ###
    def line_flow_calculation_const_rule_ss(model, line_index, time_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        xij = model.branch_tap_ratio[line_index] * model.branch_x[line_index]  # reactance of line
        return model.Pij_ss[line_index, time_index] == (model.theta_ss[from_bus_index, time_index] - model.theta_ss[to_bus_index, time_index]) / xij * model.baseMVA

        #### Line rating constraint ######

    def line_rating_lower_limit_rule_ss(model, line_index, time_index):
        if model.branch_rating[line_index] == 0:
            return model.Pij_ss[line_index, time_index] >= -model.line_rating_max
        else:
            return model.Pij_ss[line_index, time_index] >= -model.branch_rating[line_index]

    def line_rating_upper_limit_rule_ss(model, line_index, time_index):
        if model.branch_rating[line_index] == 0:
            return model.Pij_ss[line_index, time_index] <= model.line_rating_max
        else:
            return model.Pij_ss[line_index, time_index] <= model.branch_rating[line_index]

            ############ Line angle difference limit #############

    def line_angle_difference_lower_limit_rule_ss(model, line_index, time_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model.theta_ss[from_bus_index, time_index] - model.theta_ss[to_bus_index, time_index]) >= model.branch_min_angle[line_index] * model.deg2rad

    def line_angle_difference_upper_limit_rule_ss(model, line_index, time_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model.theta_ss[from_bus_index, time_index] - model.theta_ss[to_bus_index, time_index]) <= model.branch_max_angle[line_index] * model.deg2rad

    def slack_bus_angle_assign_rule_ss(model, time_index):
        return model.theta_ss[model.slack_bus, time_index] == model.slack_bus_angle

    ## constraints calling first stage transferred
    # power balance
    model = power_balance_constraint_ss(model=model)

    # line flow calculation constraint
    model.line_flow_calculation_const_ss_const = Constraint(model.Branch_index, model.Time_index, rule=line_flow_calculation_const_rule_ss)

    # line rating lower constraint
    model.line_rating_lower_const_ss_const = Constraint(model.Branch_index, model.Time_index, rule=line_rating_lower_limit_rule_ss)

    # line rating upper constraint
    model.line_rating_upper_const_ss_const = Constraint(model.Branch_index, model.Time_index, rule=line_rating_upper_limit_rule_ss)

    # assigning expected wind power generation
    model.wind_power_expected_assign_ss_const = Constraint(model.wind_Gen_index, model.Time_index, rule=wind_power_generator_assign_ss)

    # assigning expected solar power generation
    model.solar_power_expected_assign_ss_const = Constraint(model.solar_Gen_index, model.Time_index, rule=solar_power_generator_assign_ss)

    # limiting wind power curtail
    model.wind_power_curtail_limiting_ss_const = Constraint(model.wind_Gen_index, model.Time_index, rule=wind_power_curtail_limit_ss)

    # limiting solar power curtail
    model.solar_power_curtail_limiting_ss_const = Constraint(model.solar_Gen_index, model.Time_index, rule=solar_power_curtail_limit_ss)

    # slack bus angle constraint
    model.slack_bus_angle_const_ss_const = Constraint(model.Time_index, rule=slack_bus_angle_assign_rule_ss)

    ## Constraints ### second stage actual

    # stage linking constraint

    def stage_linking_constraint(model):

        model.stage_linking_constraint = Constraint(model.Gen_index_exc_wind_solar * model.Time_index, rule=lambda model, gen, time: model.gen_Pg[gen, time] == model.stage1_gen_dispatch_solutions[gen, time])

        return model

    ## power balance constraint###

    def power_balance_constraint(model):
        G = model.G  # graph
        model.power_balance = ConstraintList()

        for bus_index in model.Bus_index:  # bus_index is pyomo bus index

            # find generators index connected to this bus
            generators_list = model.bus_generators_index_list[bus_index]  # generator list pyomo index

            # finding wind/non-wind generator index list connected to this bus
            if generators_list is not None:
                generators_list_wind = generators_list - model.Gen_index_exc_wind_solar - model.solar_Gen_index  # check later
                generators_list_solar = generators_list - model.Gen_index_exc_wind_solar - model.wind_Gen_index
                generators_list_exclude_wind_solar = generators_list - generators_list_wind - generators_list_solar
            else:
                generators_list_wind = None
                generators_list_solar = None
                generators_list_exclude_wind_solar = None

            actual_bus_number = model.pyomo_bus_index_to_actual_index[bus_index]
            actual_parent_bus_list = list(G.predecessors(actual_bus_number))
            actual_child_bus_list = list(G.successors(actual_bus_number))
            parent_line_index_list = [model.from_to_bus_To_pyomo_index[_, actual_bus_number] for _ in
                                      actual_parent_bus_list]  # from line pyomo line index
            child_line_index_list = [model.from_to_bus_To_pyomo_index[actual_bus_number, _] for _ in
                                     actual_child_bus_list]  # to line pyomo line index

            if generators_list_exclude_wind_solar is None:
                generators_list_exclude_wind_solar = []  # assign to empty ;ist if None to deal with error
            if generators_list_wind is None:
                generators_list_wind = []  # assign to empty list if None to deal with error
            if generators_list_solar is None:
                generators_list_solar = []  # assign to empty list if None to deal with error
            for time_index in model.Time_index:
                model.power_balance.add(
                    sum(model.gen_Pg[_, time_index] * gen_decision_resolution[_] + model.gen_Pg_plus[_, time_index] - model.gen_Pg_minus[_, time_index] - model.gen_Pg_curtail[_, time_index] \
                        for _ in generators_list_exclude_wind_solar) + sum(model.wind_power_available_multiplier[_, time_index] * model.gen_Pmax[_] \
                                                                           - model.wind_power_curtail[_, time_index] for _ in generators_list_wind) + sum(model.solar_power_available_multiplier[_, time_index] * model.gen_Pmax[_] \
                                                                                                                                                          - model.solar_power_curtail[_, time_index] for _ in generators_list_solar) \
                    + sum(model.Pij[_, time_index] for _ in parent_line_index_list) == \
                    sum(model.Pij[_, time_index] for _ in child_line_index_list) \
                    + model.base_case_load_dict[bus_index] * model.load_power_available_multiplier[bus_index, time_index] - model.P_load_curtail[bus_index, time_index] \
                    + model.bus_conductance[bus_index])
        return model

    def wind_power_curtail_limit_rule(model, wind_gen_index, time_index):
        # note that wind_power_curtail is in MVA
        return model.wind_power_curtail[wind_gen_index, time_index] <= model.wind_power_available_multiplier[wind_gen_index, time_index] * model.gen_Pmax[wind_gen_index]

    def solar_power_curtail_limit_rule(model, solar_gen_index, time_index):
        # note that solar_power_curtail is in MVA
        return model.solar_power_curtail[solar_gen_index, time_index] <= model.solar_power_available_multiplier[solar_gen_index, time_index] * model.gen_Pmax[solar_gen_index]

    ## generation limits constraints ##

    # lower limits
    def gen_lower_limit_rule(model, gen_index, time_index):  # lower limit
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] - model.gen_Pg_minus[gen_index, time_index] >= model.gen_Pmin[gen_index]

    # upper limits
    def gen_upper_limit_rule(model, gen_index, time_index):  # upper limit
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] + model.gen_Pg_plus[gen_index, time_index] <= model.gen_Pmax[gen_index]

    ## reserve/regulating limits constraints ###

    def gen_res_plus_limit_rule(model, gen_index, time_index):  # lower limit
        return model.gen_Pg_plus[gen_index, time_index] <= model.gen_up_reserve_capacity[gen_index, time_index]

    def gen_res_minus_limit_rule(model, gen_index, time_index):  # upper limit
        return model.gen_Pg_minus[gen_index, time_index] <= model.gen_down_reserve_capacity[gen_index, time_index]

    # line limit constraint
    def line_flow_calculation_const_rule(model, line_index, time_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        xij = model.branch_tap_ratio[line_index] * model.branch_x[line_index]
        return model.Pij[line_index, time_index] == (model.theta[from_bus_index, time_index] - model.theta[to_bus_index, time_index]) / xij * model.baseMVA  # multiplying by base MVA as obtained value is in pu

        #### Line rating constraint ######

    def line_rating_lower_limit_rule(model, line_index, time_index):
        if model.branch_rating[line_index] == 0:
            return model.Pij[line_index, time_index] >= -model.line_rating_max
        else:
            return model.Pij[line_index, time_index] >= -model.branch_rating[line_index]

    def line_rating_upper_limit_rule(model, line_index, time_index):
        if model.branch_rating[line_index] == 0:
            return model.Pij[line_index, time_index] <= model.line_rating_max
        else:
            return model.Pij[line_index, time_index] <= model.branch_rating[line_index]

    # line angle difference limit

    # lower limit
    def line_angle_difference_lower_limit_rule(model, line_index, time_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model.theta[from_bus_index, time_index] - model.theta[to_bus_index, time_index]) >= model.branch_min_angle[line_index]

    # upper limit
    def line_angle_difference_upper_limit_rule(model, line_index, time_index):
        actual_from_bus_index = model.from_bus[line_index]
        actual_to_bus_index = model.to_bus[line_index]
        from_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_from_bus_index]
        to_bus_index = model.actual_bus_index_to_pyomo_bus_index[actual_to_bus_index]
        return (model.theta[from_bus_index, time_index] - model.theta[to_bus_index, time_index]) <= model.branch_max_angle[line_index]

    # ramp rate constraint
    def ramp_rate_lower_limit_rule(model, gen_index, time_index):
        if time_index == 0:
            return Constraint.Skip
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] + model.gen_Pg_plus[gen_index, time_index] \
            - model.gen_Pg_minus[gen_index, time_index] - model.gen_Pg[gen_index, time_index - 1] * gen_decision_resolution[gen_index] \
            - model.gen_Pg_plus[gen_index, time_index - 1] + model.gen_Pg_minus[gen_index, time_index - 1] \
            >= -model.gen_ramp[gen_index] * model.gen_Pmax[gen_index] * model.interval_minutes / (100)

    def ramp_rate_upper_limit_rule(model, gen_index, time_index):
        if time_index == 0:
            return Constraint.Skip
        return model.gen_Pg[gen_index, time_index] * gen_decision_resolution[gen_index] + model.gen_Pg_plus[gen_index, time_index] \
            - model.gen_Pg_minus[gen_index, time_index] - model.gen_Pg[gen_index, time_index - 1] * gen_decision_resolution[gen_index] \
            - model.gen_Pg_plus[gen_index, time_index - 1] + model.gen_Pg_minus[gen_index, time_index - 1] \
            <= model.gen_ramp[gen_index] * model.gen_Pmax[gen_index] * model.interval_minutes / (100)

    # slack bus angle constraint
    def slack_bus_angle_assign_rule(model, time_index):
        return model.theta[model.slack_bus, time_index] == model.slack_bus_angle

    ## Objective function ##

    is_piecewise = (1 in model.gen_cost_df["model"].tolist())

    if is_piecewise and use_first_stage_cost_to_second_stage_flag:  # if piecewise and generation dispatch cost is considered in first stage
        # declare the epigraph var once (outside the expr rule)
        model.gen_cost_piecewise_ss = Var(model.Gen_index_exc_wind_solar, model.Time_index, within=NonNegativeReals)  # second stage variable here actually

        # add epigraph constraints once (outside the expr rule)
        model.piecewise_linear_cost_constraint_ss = ConstraintList()
        for g in model.Gen_index_exc_wind_solar:
            for t in model.Time_index:
                model.piecewise_linear_cost_constraint_ss.add(
                    model.gen_cost_piecewise_ss[g, t] >= model.gen_cost_alpha_1[g] * model.gen_Pg[g, t] * gen_decision_resolution[g] + model.gen_cost_beta_1[g]
                )
                model.piecewise_linear_cost_constraint_ss.add(
                    model.gen_cost_piecewise_ss[g, t] >= model.gen_cost_alpha_2[g] * model.gen_Pg[g, t] * gen_decision_resolution[g] + model.gen_cost_beta_2[g]
                )
                model.piecewise_linear_cost_constraint_ss.add(
                    model.gen_cost_piecewise_ss[g, t] >= model.gen_cost_alpha_3[g] * model.gen_Pg[g, t] * gen_decision_resolution[g] + model.gen_cost_beta_3[g]
                )
                model.piecewise_linear_cost_constraint_ss.add(
                    model.gen_cost_piecewise_ss[g, t] >= model.gen_cost_alpha_4[g] * model.gen_Pg[g, t] * gen_decision_resolution[g] + model.gen_cost_beta_4[g]
                )
                model.piecewise_linear_cost_constraint_ss.add(
                    model.gen_cost_piecewise_ss[g, t] >= model.gen_cost_alpha_5[g] * model.gen_Pg[g, t] * gen_decision_resolution[g] + model.gen_cost_beta_5[g]
                )

    # for quadratic cost polynomial 2,linear regulation cost considered.
    def objective_function_rule(model):

        # without including first stage generation cost
        if not 1 in model.gen_cost_df["model"].tolist():  # if piecewise linear cost model is not present
            if not use_first_stage_cost_to_second_stage_flag:  # this is not into action as this py model is tailored for transferring first stage
                return sum(model.gen_Pg_plus[_, time_index] * model.gen_up_reserve_cost_rate[_] \
                           + model.gen_Pg_minus[_, time_index] * model.gen_down_reserve_cost_rate[_] + model.gen_Pg_curtail[_, time_index] * model.gen_curtail_cost_rate \
                           for _ in model.Gen_index_exc_wind_solar for time_index in model.Time_index) \
                    + sum(model.P_load_curtail[_, time_index] * model.load_curtail_cost_rate \
                          for _ in model.Bus_index for time_index in model.Time_index) \
                    + sum(model.wind_power_curtail[_, time_index] * model.wind_curtail_cost_rate \
                          for _ in model.wind_Gen_index for time_index in model.Time_index) \
                    + sum(model.solar_power_curtail[_, time_index] * model.solar_curtail_cost_rate \
                          for _ in model.solar_Gen_index for time_index in model.Time_index)
            else:  # transfered to second stage, this is actually in effect.
                # with including first stage generation cost and other cost as well.

                # whern curtail is considered in first stage as well
                return sum(model.gen_curtail_ss[g, t] * model.gen_curtail_cost_rate for g in model.Gen_index_exc_wind_solar for t in model.Time_index) \
                    + sum(model.load_curtail_ss[i, t] * model.load_curtail_cost_rate for i in model.Bus_index for t in model.Time_index) \
                    + sum(model.wind_curtail_ss[g, t] * model.wind_curtail_cost_rate for g in model.wind_Gen_index for t in model.Time_index) \
                    + sum(model.solar_curtail_ss[g, t] * model.solar_curtail_cost_rate for g in model.solar_Gen_index for t in model.Time_index) \
                    + sum(model.gen_cost[g][0] * (model.gen_Pg[g, t] * gen_decision_resolution[g]) ** 2 + model.gen_cost[g][1] * model.gen_Pg[g, t] * gen_decision_resolution[g] + model.gen_cost[g][2] \
                          for g in model.Gen_index_exc_wind_solar for t in model.Time_index) + sum(model.gen_Pg_plus[_, time_index] * model.gen_up_reserve_cost_rate[_] \
                                                                                                   + model.gen_Pg_minus[_, time_index] * model.gen_down_reserve_cost_rate[_] + model.gen_Pg_curtail[_, time_index] * model.gen_curtail_cost_rate \
                                                                                                   for _ in model.Gen_index_exc_wind_solar for time_index in model.Time_index) \
                    + sum(model.P_load_curtail[_, time_index] * model.load_curtail_cost_rate \
                          for _ in model.Bus_index for time_index in model.Time_index) \
                    + sum(model.wind_power_curtail[_, time_index] * model.wind_curtail_cost_rate \
                          for _ in model.wind_Gen_index for time_index in model.Time_index) \
                    + sum(model.solar_power_curtail[_, time_index] * model.solar_curtail_cost_rate \
                          for _ in model.solar_Gen_index for time_index in model.Time_index)

                # when curtailments is not considered in first stage
                # return sum(model.gen_cost[g][0] * (model.gen_Pg[g, t]*gen_decision_resolution[g]) ** 2 + model.gen_cost[g][1] * model.gen_Pg[g, t]*gen_decision_resolution[g] + model.gen_cost[g][2]\
                #         for g in model.Gen_index_exc_wind_solar for t in model.Time_index) + sum(model.gen_Pg_plus[_, time_index] * model.gen_up_reserve_cost_rate[_] \
                #         + model.gen_Pg_minus[_, time_index] * model.gen_down_reserve_cost_rate[_] + model.gen_Pg_curtail[_, time_index] * model.gen_curtail_cost_rate \
                #         for _ in model.Gen_index_exc_wind_solar for time_index in model.Time_index) \
                #         + sum(model.P_load_curtail[_, time_index] * model.load_curtail_cost_rate \
                #         for _ in model.Bus_index for time_index in model.Time_index) \
                #         + sum(model.wind_power_curtail[_, time_index] * model.wind_curtail_cost_rate \
                #         for _ in model.wind_Gen_index for time_index in model.Time_index) \
                #         + sum(model.solar_power_curtail[_, time_index] * model.solar_curtail_cost_rate \
                #         for _ in model.solar_Gen_index for time_index in model.Time_index)



        else:  # for piecewise linear cost model
            if not use_first_stage_cost_to_second_stage_flag:  # this is not into action as this py model is tailored for transferring first stage
                return sum(model.gen_Pg_plus[_, time_index] * model.gen_up_reserve_cost_rate[_] \
                           + model.gen_Pg_minus[_, time_index] * model.gen_down_reserve_cost_rate[_] + model.gen_Pg_curtail[_, time_index] * model.gen_curtail_cost_rate \
                           for _ in model.Gen_index_exc_wind_solar for time_index in model.Time_index) \
                    + sum(model.P_load_curtail[_, time_index] * model.load_curtail_cost_rate \
                          for _ in model.Bus_index for time_index in model.Time_index) \
                    + sum(model.wind_power_curtail[_, time_index] * model.wind_curtail_cost_rate \
                          for _ in model.wind_Gen_index for time_index in model.Time_index) \
                    + sum(model.solar_power_curtail[_, time_index] * model.solar_curtail_cost_rate \
                          for _ in model.solar_Gen_index for time_index in model.Time_index)

            else:  # transfered to second stage, this is actually in effect., needs to modify, check later.
                # with including first stage generation cost and other cost as well.
                return sum(model.gen_curtail_ss[g, t] * model.gen_curtail_cost_rate for g in model.Gen_index_exc_wind_solar for t in model.Time_index) \
                    + sum(model.load_curtail_ss[i, t] * model.load_curtail_cost_rate for i in model.Bus_index for t in model.Time_index) \
                    + sum(model.wind_curtail_ss[g, t] * model.wind_curtail_cost_rate for g in model.wind_Gen_index for t in model.Time_index) \
                    + sum(model.solar_curtail_ss[g, t] * model.solar_curtail_cost_rate for g in model.solar_Gen_index for t in model.Time_index) \
                    + sum(model.gen_cost_piecewise_ss[g, t] for g in model.Gen_index_exc_wind_solar for t in model.Time_index) \
                    + sum(model.gen_Pg_plus[_, time_index] * model.gen_up_reserve_cost_rate[_] \
                          + model.gen_Pg_minus[_, time_index] * model.gen_down_reserve_cost_rate[_] + model.gen_Pg_curtail[_, time_index] * model.gen_curtail_cost_rate \
                          for _ in model.Gen_index_exc_wind_solar for time_index in model.Time_index) \
                    + sum(model.P_load_curtail[_, time_index] * model.load_curtail_cost_rate \
                          for _ in model.Bus_index for time_index in model.Time_index) \
                    + sum(model.wind_power_curtail[_, time_index] * model.wind_curtail_cost_rate \
                          for _ in model.wind_Gen_index for time_index in model.Time_index) \
                    + sum(model.solar_power_curtail[_, time_index] * model.solar_curtail_cost_rate \
                          for _ in model.solar_Gen_index for time_index in model.Time_index)

    # for regulation cost with respect to current generation level., quadratic regulation cost.
    # def objective_function_rule(model):
    #     return sum(model.generator_up_reserve_cost_multiplier*(model.gen_Pg_plus[_,time_index]*model.gen_cost[_][1]\
    #             + model.gen_Pg_minus[_,time_index]*model.gen_cost[_][1] + ((model.gen_Pg_ss[_,time_index]+ model.gen_Pg_plus[_,time_index])**2 - model.gen_Pg_ss[_,time_index]**2)*model.gen_cost[_][0]\
    #             + ((model.gen_Pg_ss[_,time_index]- model.gen_Pg_plus[_,time_index])**2 - model.gen_Pg_ss[_,time_index]**2)*model.gen_cost[_][0])
    #             + model.gen_Pg_curtail[_,time_index]*model.gen_curtail_cost_rate\
    #             for _ in model.Gen_index_exc_wind_solar for time_index in model.Time_index)\
    #             + sum(model.P_load_curtail[_, time_index]*model.load_curtail_cost_rate\
    #             for _ in model.Bus_index for time_index in model.Time_index)\
    #             + sum(model.wind_power_curtail[_,time_index]*model.wind_curtail_cost_rate\
    #             for _ in model.wind_Gen_index for time_index in model.Time_index) \
    #             + sum(model.solar_power_curtail[_,time_index]*model.solar_curtail_cost_rate\
    #             for _ in model.solar_Gen_index for time_index in model.Time_index)

    model = stage_linking_constraint(model)
    model = power_balance_constraint(model=model)

    # generator lower limit
    model.gen_lower_limit_const = Constraint(model.Gen_index_exc_wind_solar, model.Time_index, rule=gen_lower_limit_rule)

    # generator upper limit
    model.gen_upper_limit_const = Constraint(model.Gen_index_exc_wind_solar, model.Time_index, rule=gen_upper_limit_rule)
    # model.gen_res_plus_limit_const = Constraint(model.Gen_index_exc_wind_solar, model.Time_index, rule=gen_res_plus_limit_rule)
    # model.gen_res_minus_limit_const = Constraint(model.Gen_index_exc_wind_solar, model.Time_index, rule=gen_res_minus_limit_rule)

    # line flow calculation
    model.line_flow_calculation_const = Constraint(model.Branch_index, model.Time_index, rule=line_flow_calculation_const_rule)

    # assigning wind power as expected value# line rating constraints
    model.line_rating_lower_const = Constraint(model.Branch_index, model.Time_index, rule=line_rating_lower_limit_rule)
    model.line_rating_upper_const = Constraint(model.Branch_index, model.Time_index, rule=line_rating_upper_limit_rule)

    # line angle differnce is relaxed as value is 0 in data which is equivalent to relaxing.
    # model.line_angle_difference_lower_limit = Constraint(model.Branch_index, model.Time_index, rule=line_angle_difference_lower_limit_rule)
    # model.line_angle_difference_upper_limit = Constraint(model.Branch_index, model.Time_index, rule=line_angle_difference_upper_limit_rule)

    model.wind_power_curtail_limit_const = Constraint(model.wind_Gen_index, model.Time_index, rule=wind_power_curtail_limit_rule)
    model.solar_power_curtail_limit_const = Constraint(model.solar_Gen_index, model.Time_index, rule=solar_power_curtail_limit_rule)
    model.ramp_rate_lower_limit_const = Constraint(model.Gen_index_exc_wind_solar, model.Time_index, rule=ramp_rate_lower_limit_rule)
    model.ramp_rate_upper_limit_const = Constraint(model.Gen_index_exc_wind_solar, model.Time_index, rule=ramp_rate_upper_limit_rule)
    model.slack_bus_angle_const = Constraint(model.Time_index, rule=slack_bus_angle_assign_rule)

    # objective function calling
    model.second_stage_objective = Objective(rule=objective_function_rule, sense=minimize)
    return model


# alpha update
def alpha_update(iteration_count, numerator_coefficient=20, denominator_coefficient=40):
    ''' returns alpha for interation equal to count'''
    # if count > 200:
    #   return 15/(40+count-200)
    return numerator_coefficient / (denominator_coefficient + iteration_count)
    # if iteration_count>=1: # for different alpha .
    #     return min(1,20/iteration_count)
    # else:
    #     return 1


# slope update
def slope_update(stage1_gen_dispatch_solutions, dual_slope, value_function_slope, alpha, include_spar_obj_algorithm_flag, second_stage_obj_value, value_function_cost):
    ''' improves slope of the value function at decision point'''

    def floor_with_isclose(x, eps=1e-2):
        ''' just to deal with floating point as 99.999 should be actually 100 '''
        n = round(x)
        if math.isclose(x, n, rel_tol=0.0, abs_tol=eps):
            return int(n)
        return math.floor(x)

    value_function_slope_pre_projection = deepcopy(value_function_slope)
    for gen, time in stage1_gen_dispatch_solutions.keys():
        # decision_point = floor_with_isclose(stage1_gen_dispatch_solutions[gen, time])
        decision_point = int(stage1_gen_dispatch_solutions[gen, time])

        if not include_spar_obj_algorithm_flag:  # if spar-obj algorithm not implemented
            value_function_slope_pre_projection[gen, time, decision_point] = (1 - alpha) * value_function_slope[gen, time, decision_point] + alpha * dual_slope[gen, time]

        else:  # otherwise implement spar-obj algorithm
            obj_noise = -alpha / 100000 * (second_stage_obj_value - value_function_cost[gen, time, decision_point])
            for point in range(decision_point):  # upto decision point - 1
                value_function_slope_pre_projection[gen, time, point] = value_function_slope_pre_projection[gen, time, point] + obj_noise
            # at decision point do following update
            value_function_slope_pre_projection[gen, time, decision_point] = (1 - alpha) * value_function_slope[gen, time, decision_point] + alpha * dual_slope[gen, time] + obj_noise

    return value_function_slope_pre_projection


def projection(Z, s, M, B):
    ''' this function will take a list of slope, integer decision point and convexify the function i.e. makes sure that points to the left has smaller slope than points to the right'''

    found = 0  # flag whether extreme points are hit
    # if left slope is larger (for convex) than updated slope of sampled point s
    V = deepcopy(Z)
    Z[-1] = -B
    Z[M + 1] = B
    if Z[s - 1] > Z[s]:
        # find maximum i such that average value to right is greater(for convex) than or equal to slope at i-1
        for i in range(s, 0, -1):
            # c is average value to slopes from i to s
            c = 1 / (s - i + 1) * sum(value for key, value in Z.items() if i <= key <= s)
            if Z[i - 1] <= c:  # (<= for convex)
                # if such condition is met, no need to go futher left for averaging
                found = 1
                break
                # updating the slopes from i to s and equating all to same value as c
        # if no left point is found until 1, assign i = 0
        # as slope will update from 1 to s
        if found == 0:
            i = 0
        for j in range(i, s + 1):
            if found == 0:
                # sum to rom s to i=1
                c = 1 / (s - 0 + 1) * sum(value for key, value in Z.items() if 0 <= key <= s)
                # if i =1, equate to minimum of some large number and average value
                V[j] = max(-B, c)  # maximum for convex
            else:
                V[j] = c

    # if right side point slope is smaller(convex) than updated slope of sampled point s
    elif Z[s] > Z[s + 1]:  # > for convex
        for i in range(s, M, 1):  # from i = s to M-1 is iterated
            c = 1 / (i - s + 1) * sum(value for key, value in Z.items() if s <= key <= i)
            if Z[i + 1] >= c:
                found = 1
                break
        if found == 0:
            i = M

        # updating slopes of points (s,i) to average value
        for j in range(s, i + 1):
            if found == 0:
                # sum to from s to i= M
                c = 1 / (M - s + 1) * sum(value for key, value in Z.items() if s <= key <= M)
                V[j] = min(B, c)
            else:
                V[j] = c
    else:
        None
    return V


def projection_all(model2, gen_decision_space_dict, value_function_slope_pre_projection, stage1_gen_dispatch_solutions, maximum_slope):
    ''' this function takes pre-projection slope and projects it to make convex function for all bus functions'''

    def floor_with_isclose(x, eps=1e-2):
        ''' just to deal with floating point as 99.999 should be actually 100 '''
        n = round(x)
        if math.isclose(x, n, rel_tol=0.0, abs_tol=eps):
            return int(n)
        return math.floor(x)

    value_function_slope_post_projection = {}
    B = maximum_slope
    for gen, time in model2.Gen_index_exc_wind_solar * model2.Time_index:
        Z = {}
        for l in gen_decision_space_dict[gen]:
            Z[int(l)] = value_function_slope_pre_projection[gen, time, l]
        M = max(Z.keys())
        # s = floor_with_isclose(stage1_gen_dispatch_solutions[gen, time])
        s = int(stage1_gen_dispatch_solutions[gen, time])
        V_f_temp = projection(Z=Z, s=s, M=M, B=B)  # for each gen, time, call projection function to approximate convex function

        for l in gen_decision_space_dict[gen]:
            value_function_slope_post_projection[gen, time, l] = V_f_temp[int(l)]

    return value_function_slope_post_projection


# calculating value function cost using slope
def value_function_cost_update(model2, gen_decision_space_dict, value_function_slope_post_projection):
    ''' this function takes post projection slope and update the value function cost'''

    value_function_cost = {}
    for gen, time in model2.Gen_index_exc_wind_solar * model2.Time_index:
        for l in gen_decision_space_dict[gen]:
            l = int(l)
            if l == 0:
                value_function_cost[gen, time, l] = 0
            else:
                value_function_cost[gen, time, l] = value_function_cost[gen, time, l - 1] + value_function_slope_post_projection[gen, time, l - 1]

    return value_function_cost


# actual first stage cost calculation
def actual_first_stage_cost_calc(model1, gen_decision_resolution, scenarios_index_list, wind_scenarios_dict, load_scenarios_dict, solar_scenarios_dict, stage1_gen_dispatch_solutions, bus_df, gen_df, gen_cost_df, branch_df, interval_minutes, load_curtail_cost_rate, wind_curtail_cost_rate, \
                                 solar_curtail_cost_rate, gen_curtail_cost_rate, time_steps, wind_gen_index_list, solar_gen_index_list, baseMVA, ramp_percentage_dict, consider_only_committed_generator_flag, \
                                 wind_power_available_multiplier_dict, load_power_available_multiplier_dict, solar_power_available_multiplier_dict, warm_start_second_stage, use_first_stage_cost_to_second_stage_flag, \
                                 generator_up_reserve_cost_multiplier, generator_down_reserve_cost_multiplier, flat_regulation_cost_flag, flat_regulation_cost, wind_gen_expected_power_multiplier_dict, load_expected_power_multiplier_dict, \
                                 solar_gen_expected_power_multiplier_dict):
    ''' this function will calculate actual cost of first stage simulating all scenarios'''

    if not use_first_stage_cost_to_second_stage_flag:  # if first stage is not trasnfered to second stage

        first_stage_cost = value(sum(model1.gen_cost[g][0] * (model1.gen_Pg_ss[g, t] * gen_decision_resolution[g]) ** 2 + model1.gen_cost[g][1] * model1.gen_Pg_ss[g, t] * gen_decision_resolution[g] + model1.gen_cost[g][2] \
                                     + model1.gen_curtail_ss[g, t] * model1.gen_curtail_cost_rate \
                                     for g in model1.Gen_index_exc_wind_solar for t in model1.Time_index) \
                                 + sum(model1.load_curtail_ss[i, t] * model1.load_curtail_cost_rate for i in model1.Bus_index for t in model1.Time_index) \
                                 + sum(model1.wind_curtail_ss[g, t] * model1.wind_curtail_cost_rate for g in model1.wind_Gen_index for t in model1.Time_index) \
                                 + sum(model1.solar_curtail_ss[g, t] * model1.solar_curtail_cost_rate for g in model1.solar_Gen_index for t in model1.Time_index))

    else:
        first_stage_cost = 0  # if all cost is transferred to second stage, then first stage cost is 0
        # first_stage_cost = value(sum(model1.gen_curtail_ss[g, t] * model1.gen_curtail_cost_rate \
        #                        for g in model1.Gen_index_exc_wind_solar for t in model1.Time_index) \
        #                    + sum(model1.load_curtail_ss[i, t] * model1.load_curtail_cost_rate for i in model1.Bus_index for t in model1.Time_index) \
        #                    + sum(model1.wind_curtail_ss[g, t] * model1.wind_curtail_cost_rate for g in model1.wind_Gen_index for t in model1.Time_index) \
        #                    + sum(model1.solar_curtail_ss[g, t] * model1.solar_curtail_cost_rate for g in model1.solar_Gen_index for t in model1.Time_index))

    scenarios_cost_list = []
    scenario_count = 0  # just for putting if else in warm start

    for scenario_index_chosen in scenarios_index_list:
        wind_power_available_multiplier_dict = wind_scenarios_dict[scenario_index_chosen]
        load_power_available_multiplier_dict = load_scenarios_dict[scenario_index_chosen]
        solar_power_available_multiplier_dict = solar_scenarios_dict[scenario_index_chosen]

        if warm_start_second_stage == True and scenario_count >= 1:
            for wind_index, t in model2.wind_Gen_index * model2.Time_index:
                model2.wind_power_available_multiplier[wind_index, t] = wind_power_available_multiplier_dict[wind_index, t]

            for solar_index, t in model2.solar_Gen_index * model2.Time_index:
                model2.solar_power_available_multiplier[solar_index, t] = solar_power_available_multiplier_dict[solar_index, t]

            for bus_index, t in model2.Bus_index * model2.Time_index:
                model2.load_power_available_multiplier[bus_index, t] = load_power_available_multiplier_dict[bus_index, t]


        else:

            model2 = second_stage_model(stage1_gen_dispatch_solutions=stage1_gen_dispatch_solutions, gen_decision_resolution=gen_decision_resolution, bus_df=bus_df, gen_df=gen_df, gen_cost_df=gen_cost_df, branch_df=branch_df, baseMVA=baseMVA, wind_gen_index_list=wind_gen_index_list, \
                                        wind_power_available_multiplier_dict=wind_power_available_multiplier_dict, solar_power_available_multiplier_dict=solar_power_available_multiplier_dict, \
                                        generator_up_reserve_cost_multiplier=generator_up_reserve_cost_multiplier, time_steps=time_steps, interval_minutes=interval_minutes, \
                                        generator_down_reserve_cost_multiplier=generator_down_reserve_cost_multiplier, load_power_available_multiplier_dict=load_power_available_multiplier_dict, \
                                        flat_regulation_cost_flag=flat_regulation_cost_flag, flat_regulation_cost=flat_regulation_cost, consider_only_committed_generator_flag=consider_only_committed_generator_flag, \
                                        ramp_percentage_dict=ramp_percentage_dict, load_curtail_cost_rate=load_curtail_cost_rate, wind_curtail_cost_rate=wind_curtail_cost_rate, \
                                        solar_curtail_cost_rate=solar_curtail_cost_rate, gen_curtail_cost_rate=gen_curtail_cost_rate, solar_gen_index_list=solar_gen_index_list, use_first_stage_cost_to_second_stage_flag=use_first_stage_cost_to_second_stage_flag,
                                        wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict, \
                                        load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, \
                                        solar_gen_expected_power_multiplier_dict=solar_gen_expected_power_multiplier_dict)

        my_options = dict()
        my_options['mipgap'] = 0
        my_options["Method"] = 2  # 2 barrier method, 1 simplex method
        my_options["Crossover"] = 0
        solver = SolverFactory('gurobi')
        solver.solve(model2, tee=False, options=my_options)
        cost = model2.second_stage_objective()
        scenarios_cost_list.append(cost)
        scenario_count += 1

    second_stage_expected_cost = np.average(scenarios_cost_list)

    return first_stage_cost, second_stage_expected_cost

