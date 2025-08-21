import os

from functions_list1 import *
import pickle

# inputs
test_case_name = "IEEE_5_bus"
# save scenarios pickle file if first time, otherwise load the same scenario file for given number of scenarios
save_scenario_file = False # make true if firsdt time you are generating scenarios

scenario_number = 50 # scenarios number, useful to locate file as well

# path arrangements
current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)

test_case_file_path_mat = current_working_dir + f"\\..\\Data\\Test_case\\{test_case_name}.mat"

bus_scenarios_file_path = current_working_dir + f"\\..\\Data\\{test_case_name}\\bus_scenarios\\" # bus level scenarios path
os.makedirs(bus_scenarios_file_path, exist_ok = True)


#parameters
stochastic = True
static = False
hours_ahead =  8 / 4 # how much hour you want to look ahead, 1/4 means 15 minutes
interval_minutes = 15
generator_up_reserve_cost_multiplier  = 1.5 # cost rate for up reserve per MW, can be dictionary as well with pyomo generator index: value
generator_down_reserve_cost_multiplier  = 1.5 # cost rate for down reserve per MW, can be dictionary as well with pyomo generator index: value
reserve_cost_multiplier = 1.5 # 1.5 times the normal energy cost is considered here based on tentative reference to one paper.
load_curtail_cost_rate = 3000 # cost rate for load curtailment per MW
wind_curtail_cost_rate = 200   # cost rate for wind curtailment per MW
gen_curtail_cost_rate = 300 # cost rate for generation curtailment per MW
starting_time_index = 350 # from scenario file, which time index you want to start from to do dispatch

# calling function to get require data in pandas data frame
bus_df, gen_df, gen_cost_df, branch_df, baseMVA = get_test_data(test_case_file_path_mat = test_case_file_path_mat)

# wind power plant
wind_gen_index_list = [4] # pyomo index actually for wind power plant, mae it more general later.
ramp_percentage_dict = {0:2, 1:2, 2:1, 3:10, 4:2} # ramp percentage for each generator work for PJM 5bus system only
scenarios_file_path = current_working_dir + f"\\..\\Data\\ERCOT_data\\scenarios_data\\scenarios_{scenario_number}\\" # system level scenario path

# will obtain multiplier for load, wind for each bus for each time for each scenario i.e. {scenario:{(bus_ind, time_idx):value}

if save_scenario_file:
    bus_level_scenarios_dict = {}
    load_scenarios_dict, wind_scenarios_dict, solar_scenarios_dict = scenarios_generator(scenarios_file_path = scenarios_file_path, interval_minutes = interval_minutes,\
                                                                                        bus_df = bus_df, scenario_number = scenario_number, starting_time_index = starting_time_index) # note that hours ahead is kept 2, but only required will be chosen
    bus_level_scenarios_dict["load_scenarios_dict"] = load_scenarios_dict
    bus_level_scenarios_dict["wind_scenarios_dict"] = wind_scenarios_dict
    bus_level_scenarios_dict["solar_scenarios_dict"] = solar_scenarios_dict

    scenario_file_name = bus_scenarios_file_path + f"scenarios_{scenario_number}.pkl"

    # Save the dictionary as a JSON file
    with open(scenario_file_name, 'wb') as pickle_file:
        pickle.dump(bus_level_scenarios_dict, pickle_file)

else:
    scenario_file_name = bus_scenarios_file_path + f"scenarios_{scenario_number}.pkl"
    # Load the JSON file as a dictionary
    with open(scenario_file_name, 'rb') as pickle_file:
        bus_level_scenarios_dict = pickle.load(pickle_file)

    load_scenarios_dict = bus_level_scenarios_dict["load_scenarios_dict"]
    wind_scenarios_dict = bus_level_scenarios_dict["wind_scenarios_dict"]
    solar_scenarios_dict = bus_level_scenarios_dict["solar_scenarios_dict"]


scenarios_name_list = [f"scenario_{_}" for _ in range(1, scenario_number + 1)] # scenario_name required for EF
wind_gen_expected_power_multiplier_dict = wind_scenarios_dict['scenario_0'] # scenario_0 is expected value
load_expected_power_multiplier_dict = load_scenarios_dict['scenario_0'] # scenario_0 is expected value


