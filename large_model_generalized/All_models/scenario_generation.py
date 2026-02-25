# import h5py
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np


current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)

def PERFORM_data_to_normalized_data(zone):
    # data path arrangements, note that this does not generate reduced scenarios tailoered to model, it just generates\
    # csv file that will be fed to scenario generation function insoired by importance and stratified sampling.
    PERFORM_data_path = current_working_dir + "\\..\\Data\\ERCOT_data\\PERFORM\\"
    load_path_file = PERFORM_data_path + f"\\Zone_{zone}_load_intra-hour_fcst_2018.h5"
    wind_path_file = PERFORM_data_path + f"\\Zone_{zone}_wind_intra-hour_fcst_2018.h5"
    solar_path_file = PERFORM_data_path + f"\\Zone_{zone}_solar_intra-hour_fcst_2018.h5"

    # normalized data saving folder
    normalized_data_path = current_working_dir + "\\..\\Data\\ERCOT_data\\normalized_data\\"
    os.makedirs(normalized_data_path, exist_ok=True)

    # Open the HDF5 file
    with h5py.File(load_path_file, 'r') as f:
        # Print the top-level keys (groups or datasets)
        print("Keys:", list(f.keys()))
        # Example: Access a dataset and print its values
        dataset_name = list(f.keys())  # first dataset
        data = pd.DataFrame()
        forecast_time = pd.to_datetime(f['forecast_time'][...].astype(str))
        load_fcsts = f['forecasts'][...]
        load_df = pd.DataFrame(load_fcsts)
        load_df.index = forecast_time
        max_value = load_df.values.max()
        load_df_normalized = load_df / max_value
        load_df_normalized.to_csv(normalized_data_path + f"normalized_load_{zone}.csv")

    with h5py.File(wind_path_file, 'r') as f:
        ''' will save normalized wind power value'''
        data = pd.DataFrame()
        wind_fcsts = f['forecasts'][...]
        wind_df = pd.DataFrame(wind_fcsts)
        wind_df.index = forecast_time # using same time as above
        max_value = wind_df.values.max()
        wind_df_normalized = wind_df / max_value
        wind_df_normalized.to_csv(normalized_data_path + f"normalized_wind_{zone}.csv")

    with h5py.File(solar_path_file, 'r') as f:
        ''' will save normalized solar power value'''
        data = pd.DataFrame()
        solar_fcsts = f['forecasts'][...]
        solar_df = pd.DataFrame(solar_fcsts)
        solar_df.index = forecast_time # using same time as above
        max_value = solar_df.values.max()
        solar_df_normalized = solar_df / max_value
        solar_df_normalized.to_csv(normalized_data_path + f"normalized_solar_{zone}.csv")

def plot_cdf(cdf_data, time_index):
    probability_list = list(range(1,100))
    plt.figure(figsize=(6, 4))
    plt.plot( cdf_data, probability_list, label='CDF', color='blue')
    plt.xlabel('probability')
    plt.ylabel('normalized load')
    plt.title(f'CDF of normalized load for time index: {time_index}')
    plt.show()



def scenarios_generate_zone_wise(zone = None, start_time_index = 116, num_time_steps = 96, num_scenarios = 50):
    ''' this function reads data from normalized data and create scenarios with scenario_0 as expected value. First stratifiy the data and then\
    choose expected value from strata, kind opf stratified and importance sampling.'''

    normalized_data_path = current_working_dir + "\\..\\Data\\ERCOT_data\\normalized_data\\"
    start_time_index = start_time_index
    end_time_index = start_time_index + num_time_steps*2 # *2 because data is repeated for each time
    num_scenarios = num_scenarios
    # path to save scenario_files
    scenarios_data_path = current_working_dir + f"\\..\\Data\\ERCOT_data\\scenarios_data\\scenarios_{num_scenarios}\\"
    os.makedirs(scenarios_data_path, exist_ok=True)

    # load data to scenarios
    load_df = pd.read_csv(normalized_data_path + f"normalized_load_{zone}.csv")
    load_scenarios_df = pd.DataFrame(columns = [f'scenario_{i}' for i in range(num_scenarios+1)]) # scenario_0 is expected value
    for time_index in range(start_time_index, end_time_index,2):
        load_values_list = np.array(load_df.iloc[time_index].tolist()[1:]) # values
        load_values_list = np.append(load_values_list, load_values_list[-1]) # making size to 100

        # added on 6/11/2025 to generate scenarios size not multiple of 100.
        # but if scenario size does not divide 100, append by by expected value to nearest multiple number.
        scenario_extra_to_append = num_scenarios - 100 % num_scenarios # gives number of extra values to be appended.
        if scenario_extra_to_append != num_scenarios:
            avg = np.mean(load_values_list)
            load_values_list = np.append(load_values_list, [avg]*scenario_extra_to_append)
            load_values_list = np.sort(load_values_list) # sorting the values to make sure that scenarios are generated in sorted order.

        expected_value = np.mean(load_values_list)
        strata_size = int(len(load_values_list)/num_scenarios) # getting number of strata
        new_load_values_list = [sum(load_values_list[i:i+strata_size]) / strata_size\
                                for i in range(0, len(load_values_list), strata_size)] # getting stratifid load values and taking mean
        load_scenarios_df.loc[len(load_scenarios_df)] = [expected_value] + new_load_values_list # appending to data frame
    load_scenarios_df = load_scenarios_df.replace(0, load_scenarios_df.values.mean()) # if 0 is present which is bad data, replace it with expected value
    load_scenarios_df.to_csv(scenarios_data_path + f"scenarios_load_{zone}.csv", index = False)

    # solar data to scenarios
    solar_df = pd.read_csv(normalized_data_path + f"normalized_solar_{zone}.csv")
    solar_scenarios_df = pd.DataFrame(columns = [f'scenario_{i}' for i in range(num_scenarios+1)]) # scenario_0 is expected value
    for time_index in range(start_time_index, end_time_index,2):
        solar_values_list = np.array(solar_df.iloc[time_index].tolist()[1:]) # values
        solar_values_list = np.append(solar_values_list, solar_values_list[-1]) # making size to 100

        # added on 6/11/2025 to generate scenarios size not multiple of 100.
        # but if scenario size does not divide 100, append by by expected value to nearest multiple number.
        scenario_extra_to_append = num_scenarios - 100 % num_scenarios  # gives number of extra values to be appended.
        if scenario_extra_to_append != num_scenarios:
            avg = np.mean(solar_values_list)
            solar_values_list = np.append(solar_values_list, [avg] * scenario_extra_to_append)
            solar_values_list = np.sort(solar_values_list)  # sorting the values to make sure that scenarios are generated in sorted order.

        expected_value = np.mean(solar_values_list)
        strata_size = int(len(solar_values_list)/num_scenarios) # getting number of strata
        new_solar_values_list = [sum(solar_values_list[i:i+strata_size]) / strata_size\
                                for i in range(0, len(solar_values_list), strata_size)] # getting stratifid solar values and taking mean
        solar_scenarios_df.loc[len(solar_scenarios_df)] = [expected_value] + new_solar_values_list # appending to data frame
    solar_scenarios_df.to_csv(scenarios_data_path + f"scenarios_solar_{zone}.csv", index = False)

    # wind data to scenarios
    wind_df = pd.read_csv(normalized_data_path + f"normalized_wind_{zone}.csv")
    wind_scenarios_df = pd.DataFrame(columns = [f'scenario_{i}' for i in range(num_scenarios+1)]) # scenario_0 is expected value
    for time_index in range(start_time_index, end_time_index,2):
        wind_values_list = np.array(wind_df.iloc[time_index].tolist()[1:]) # values
        wind_values_list = np.append(wind_values_list, wind_values_list[-1]) # making size to 100

        # added on 6/11/2025 to generate scenarios size not multiple of 100.
        # but if scenario size does not divide 100, append by by expected value to nearest multiple number.
        scenario_extra_to_append = num_scenarios - 100 % num_scenarios  # gives number of extra values to be appended.
        if scenario_extra_to_append != num_scenarios:
            avg = np.mean(wind_values_list)
            wind_values_list = np.append(wind_values_list, [avg] * scenario_extra_to_append)
            wind_values_list = np.sort(wind_values_list)  # sorting the values to make sure that scenarios are generated in sorted order.

        expected_value = np.mean(wind_values_list)
        strata_size = int(len(wind_values_list)/num_scenarios) # getting number of strata
        new_wind_values_list = [sum(wind_values_list[i:i+strata_size]) / strata_size\
                                for i in range(0, len(wind_values_list), strata_size)] # getting stratifid wind values and taking mean
        wind_scenarios_df.loc[len(wind_scenarios_df)] = [expected_value] + new_wind_values_list # appending to data frame
    wind_scenarios_df.to_csv(scenarios_data_path + f"scenarios_wind_{zone}.csv", index = False)





# calling function to convert original perform data to normalized data and save as csv
# PERFORM_data_to_normalized_data(zone = "North" )

# calling function to generate scenarios
# start_time_index is starting time index in original data file, num_time_steps is number of future steps you want to consider

# scenarios_generate_zone_wise(zone = "West", start_time_index = 0, num_time_steps = 96*365, num_scenarios = 50)




1+1