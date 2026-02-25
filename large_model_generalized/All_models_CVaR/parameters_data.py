import os

from functions_list1 import *
from plot_results_functions_list import *
import pickle

# inputs
test_case_name ="IEEE_39_bus" # "Texas_2000_bus", "IEEE_5_bus", "Texas_7000_bus", "IEEE_39_bus"
# save scenarios pickle file if first time, otherwise load the same scenario file for given number of scenarios
save_scenario_file = False # make true if first time you are generating scenarios with given level of renewables penetration


scenario_number = 50 # scenarios number, useful to locate file as well

# CVaR parameters
lambda_CVaR =  0.000001 # 0 means no CVaR considered
alpha_CVaR = 0.8 # confidence level for CVaR

# path arrangements
current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)

test_case_file_path_mat = current_working_dir + f"\\..\\Data\\Test_case\\{test_case_name}.mat"

bus_scenarios_file_path = current_working_dir + f"\\..\\Data\\{test_case_name}\\bus_scenarios\\" # bus level scenarios path
os.makedirs(bus_scenarios_file_path, exist_ok = True)

# results directory
results_dir = current_working_dir + f"\\..\\results\\{test_case_name}\\VFA_related\\scenario_{scenario_number}\\" # fort saving cost, dispatch result
os.makedirs(results_dir, exist_ok = True) # creating results directory if not exists


#parameters
stochastic = True # if true, stochastic model will be solved, otherwise deterministic dynamic economic dispatch
static = False
consider_only_committed_generator_flag = False # if true, only committed generators will be considered for dispatch
flat_regulation_cost_flag = False # if true, regulation cost will be flat, otherwise it will be based on generator cost.
add_solar_flag = True # just to add zero power solar to deal with error for generalized code.
line_rating_multiplier = 1 # line rating multiplier, 2 means 2 times the original line rating, 1 is default.
load_growth = 1 # load growth multiplier, 1.2 means 20% increase in load, 1 is default.
dispatch_horizon = 1 # dispatch horizon you want to dispatch. , useful for naming file as well.

interval_minutes = 15
reserve_required_percent_for_deterministic = 1.5 # percent of reserve required for deterministic model, 10 % of load.
generator_up_reserve_cost_multiplier  = 1.5 # cost rate for up reserve per MW, can be dictionary as well with pyomo generator index: value,1.5 is default
generator_down_reserve_cost_multiplier  = 1.5 # cost rate for down reserve per MW, can be dictionary as well with pyomo generator index: value, 1.5 is default
reserve_cost_multiplier = 1.5 # 1.5 times the normal energy cost is considered here based on tentative reference to one paper., 1.5 is default.
flat_regulation_cost = 500 # flat regulation cost per MW, 100 is default.
load_curtail_cost_rate = 3000 # cost rate for load curtailment per MW, 3000 default
wind_curtail_cost_rate = 300   # cost rate for wind curtailment per MW, 300 default
solar_curtail_cost_rate = 300 # cost rate for solar curtailment per MW, 300 default
gen_curtail_cost_rate = 400 # cost rate for generation curtailment per MW, 400 default.
starting_time_index = 19399   #19453  #19399 #611  # 737 # from scenario file, which time index you want to start from to do dispatch, was 400 earlier

# calling function to get require data in pandas data frame
bus_df, gen_df, gen_cost_df, branch_df, gen_type_df, baseMVA = get_test_data(test_case_file_path_mat = test_case_file_path_mat, load_growth = load_growth, line_rating_multiplier = line_rating_multiplier)






if consider_only_committed_generator_flag: # considering only generators whose status are 1., now embedded inside model.
    gen_df =gen_df[gen_df["status"]!=0]
    # getting generator cost data
    gen_cost_df = gen_cost_df[gen_cost_df["py_index"].isin(gen_df["py_index"])]
    # getting generator type data
    gen_type_df = gen_type_df[gen_type_df["py_index"].isin(gen_df["py_index"])]



# dictionary of area with their name
area_num_name_dict = {1:"Far_West", 2:"North", 3:"West",4:"Southern",5:"North_Central",6:"South_Central",7:"Coast",8:"East"}
# area_num_name_dict = {1:"Far_West", 2:"North", 3:"West",4:"Southern",5:"North_Central",6:"South_Central",7:"Coast",8:"East"} # manipulated one.
# area_num_name_dict = {2:"North"} # commnt this out, dont forget.
# getting dictionary of pyomo bus index for each area number,
area_index_bus_list_dict = {1:[],2:[],3:[],4:[],5:[],6:[],7:[],8:[]} # for ERCOT as it has 8 areas
for _, row in bus_df.iterrows():
    area_number = int(row["area_num"])
    area_index_bus_list_dict[area_number].append(row["py_index"])


# wind power plant, index is pyomo index.
wind_gen_index_list = []
hydro_gen_index_list = []
solar_gen_index_list = []
all_gen_index_list = []


# making 30% generation as wind power plant
# random.seed(1)
# wind_gen_index_list.append(random.sample(range(0, 20 + 1), int(0.2 * (20 - 0 + 1)))) # for FW area
# wind_gen_index_list.append(random.sample(range(43, 73 + 1), int(0.4 * (73 - 43 + 1)))) # for N area
# wind_gen_index_list.append(random.sample(range(74, 118 + 1), int(0.8 * (118 - 74 + 1)))) # for W area
# wind_gen_index_list.append(random.sample(range(119, 180 + 1), int(0.4 * (180 - 119 + 1)))) # for S area
# wind_gen_index_list.append(random.sample(range(180, 261 + 1), int(0.4 * (261 - 180 + 1)))) # for NC area

# wind_gen_index_list = [item for sublist in wind_gen_index_list for item in sublist] # flattening the list


if gen_type_df is not None: # for 2000 bus system # ST is steam turbine, GT is gas turbine, BT is binary cycle,
    for _, row in gen_type_df.iterrows():
        if row["gen_type"] == ["W2"] or row["gen_type"] == ["WT"]: # wind turbine, WT is in 7000 bus system
            wind_gen_index_list.append(row["py_index"])
        elif row["gen_type"] == ["HY"]:
            hydro_gen_index_list.append(row["py_index"])
        if row["gen_type"] == ["PV"]:
            solar_gen_index_list.append(row["py_index"])

        all_gen_index_list.append(row["py_index"]) # all generators index
    # to deal with error, now removing generators in wind index list if they are not active, do this in future, for now all generators are assumed to be capable of generation.

    # random.seed(1)
    # for 2000 bus, adding from S and NC area to increase wind penetration to 20% (now capacity is 18000MW., note that last one is randomly added just to see effect.
    # wind_gen_index_list = list(set(wind_gen_index_list + random.sample(range(119, 180 + 1), int(0.4 * (180 - 119 + 1))) + random.sample(range(180, 261 + 1), int(0.4 * (261 - 180 + 1)))))

    # for 2000 bus, with increase further to 30 % penetration (increasing further 10\%), 0.3 coefficient ofr it.
    # wind_gen_index_list = list(set(wind_gen_index_list + random.sample(range(261, 351 + 1), int(0.3 * (351 - 261 + 1))) + random.sample(range(351, 508 + 1), int(0.3 * (508 - 351 + 1)))))

    # for 2000 bus,
    # with increase further to 40 % penetration, comment above 30% and uncomment below line but keep 10% line same.
    # wind_gen_index_list = list(set(wind_gen_index_list + random.sample(range(261, 351 + 1), int(0.4 * (351 - 261 + 1))) + random.sample(range(351, 508 + 1), int(0.4 * (508 - 351 + 1))) + random.sample(range(508, 543 + 1), int(0.4 * (543 - 508 + 1)))))

    # if solar generatoris chosen randomly, remove it.
    wind_gen_index_list = [gen for gen in wind_gen_index_list if gen not in solar_gen_index_list] # removing solar generators from wind generators list

    # sum(gen_df[gen_df["py_index"].isin(wind_gen_index_list)]['Pmax'].tolist()) getting total gen
elif test_case_name == "IEEE_5_bus": # for 5 bus system
    wind_gen_index_list = [4]
    hydro_gen_index_list = [1]
    solar_gen_index_list = [3]
    all_gen_index_list = [0,1,2,3,4] # all generators index

elif test_case_name == "IEEE_39_bus": # for 39 bus system

    if add_solar_flag:  # this is just to deal with generalized code error as it needs at least one solar, will change this inflexibility later.
        # adding on bus number 29
        gen_df.loc[len( gen_df)] =  gen_df.iloc[-1].copy()
        gen_df.loc[10, "bus_number"] = 29
        gen_df.loc[10, "py_index"] = 10
        # making capacity as 500
        gen_df.loc[10, "Pmax"] = 0 # 0 since we don't want any solar.
        gen_cost_df.loc[len(gen_cost_df)] = gen_cost_df.iloc[-1].copy()
        gen_cost_df.loc[10, "bus_number"] = 29
        gen_cost_df.loc[10, "py_index"] = 10

        square_cost_coeff_list = [0.00048, 0.00031, 0.00211, 0.002, 0.00398, 0.00712, 0.00079, 0.00413, 0.00222, 0.00173, 0.0012]
        linear_cost_coeff_list = [16.19, 17.26, 16.5, 16.6, 19.7, 22.26, 27.74, 25.92, 27.27, 27.79,23]
        const_cost_coeff_list = [1000, 970, 680, 700, 450, 370, 480, 660, 665, 670,0]
        gen_cost_df["c1"] = square_cost_coeff_list
        gen_cost_df["c1"] = gen_cost_df["c1"]  # to get rid of quadratic function., multiply by 0.
        gen_cost_df["c2"] = linear_cost_coeff_list
        gen_cost_df["c3"] = const_cost_coeff_list
        all_gen_index_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10]  # all generators index

    else: # if solar is already considered in data.

        square_cost_coeff_list = [0.00048, 0.00031, 0.00211, 0.002, 0.00398, 0.00712, 0.00079, 0.00413, 0.00222, 0.00173]
        linear_cost_coeff_list = [16.19, 17.26, 16.5, 16.6, 19.7, 22.26, 27.74, 25.92, 27.27, 27.79]
        const_cost_coeff_list = [1000, 970, 680, 700, 450, 370, 480, 660, 665, 670]
        gen_cost_df["c1"] = square_cost_coeff_list
        gen_cost_df["c1"] = gen_cost_df["c1"] # to get rid of quadratic function., multiply by 0.
        gen_cost_df["c2"] = linear_cost_coeff_list
        gen_cost_df["c3"] = const_cost_coeff_list
        all_gen_index_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # all generators index



    wind_gen_index_list = [4, 6] # 4,6is 14%
    hydro_gen_index_list = [1] # solar 1  is 8.85%
    solar_gen_index_list = [10]



# getting total generation capacity of system, just to know
generation_capacity = sum(gen_df[gen_df["py_index"].isin(all_gen_index_list)]["Pmax"].tolist())

# wind_gen_index_list = [4] # pyomo index actually for wind power plant, mae it more general later.
ramp_percentage_dict = {}
for _ in all_gen_index_list:
    if _ in wind_gen_index_list+solar_gen_index_list:
        ramp_percentage_dict[_] = 0 # if PV and wind, make it 0
    elif _ in hydro_gen_index_list:
        ramp_percentage_dict[_] = 10
    else:
        ramp_percentage_dict[_] = 0.7 # make 2 percent ramp for remaining generators.


scenarios_file_path = current_working_dir + f"\\..\\Data\\ERCOT_data\\scenarios_data\\scenarios_{scenario_number}\\" # system level scenario path

# will obtain multiplier for load, wind, solar for each bus for each time for each scenario i.e. {scenario:{(bus_ind, time_idx):value}

if save_scenario_file:
    bus_level_scenarios_dict = {}
    load_scenarios_dict, wind_scenarios_dict, solar_scenarios_dict = scenarios_generator(scenarios_file_path = scenarios_file_path, interval_minutes = interval_minutes,\
                                                                                        bus_df = bus_df, scenario_number = scenario_number, \
                                                                                         starting_time_index = starting_time_index, area_num_name_dict  = area_num_name_dict , area_index_bus_list_dict = area_index_bus_list_dict) # note that hours ahead is kept 2, but only required will be chosen
    bus_level_scenarios_dict["load_scenarios_dict"] = load_scenarios_dict
    bus_level_scenarios_dict["wind_scenarios_dict"] = wind_scenarios_dict
    bus_level_scenarios_dict["solar_scenarios_dict"] = solar_scenarios_dict

    scenario_file_name = bus_scenarios_file_path + f"scenarios_{scenario_number}_starting_time{starting_time_index}.pkl"

    # Save the dictionary as a JSON file
    with open(scenario_file_name, 'wb') as pickle_file:
        pickle.dump(bus_level_scenarios_dict, pickle_file)

else:
    scenario_file_name = bus_scenarios_file_path + f"scenarios_{scenario_number}_starting_time{starting_time_index}.pkl"
    # Load the JSON file as a dictionary
    with open(scenario_file_name, 'rb') as pickle_file:
        bus_level_scenarios_dict = pickle.load(pickle_file)

    load_scenarios_dict = bus_level_scenarios_dict["load_scenarios_dict"]
    wind_scenarios_dict = bus_level_scenarios_dict["wind_scenarios_dict"]
    solar_scenarios_dict = bus_level_scenarios_dict["solar_scenarios_dict"]


scenarios_name_list = [f"scenario_{_}" for _ in range(1, scenario_number + 1)] # scenario_name required for EF
# removing some infeasible scenarios
scenarios_to_remove = []
scenarios_name_list = [scenario for scenario in scenarios_name_list if scenario not in scenarios_to_remove]



wind_gen_expected_power_multiplier_dict = wind_scenarios_dict['scenario_0'] # scenario_0 is expected value
load_expected_power_multiplier_dict = load_scenarios_dict['scenario_0'] # scenario_0 is expected value
solar_gen_expected_power_multiplier_dict = solar_scenarios_dict['scenario_0']
#
# for plotting
# area_num_name_dict = {3:"West"}  # commnt this out, dont forget.
# plot_load_multiplier(load_scenarios_dict =load_scenarios_dict , wind_scenarios_dict = wind_scenarios_dict,solar_scenarios_dict = solar_scenarios_dict,\
#                          scenarios_file_path = scenarios_file_path,bus_df = bus_df, area_index_bus_list_dict = area_index_bus_list_dict,area_num_name_dict = area_num_name_dict,\
#                         starting_time_index = starting_time_index,\
#                          scenario_number = scenario_number, save_plots = False, relative_time_index_to_plot = 0)

1+1