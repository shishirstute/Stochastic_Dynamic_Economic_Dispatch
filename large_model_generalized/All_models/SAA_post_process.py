import pickle
import os
import numpy as np
import scipy.stats as stats

def SAA_post_process():
    M = 10 # number of repeatitions
    N = 20 # sample size

    confidence_level = 0.95

    current_working_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = current_working_dir + '/SAA_results'
    results_file_name = f"7000_bus_SAA_N{N}_M{M}.pkl" # be careful with this name convention

    with open(os.path.join(results_dir, results_file_name), 'rb') as file:
        results_SAA_dict = pickle.load(file)

    expected_cost_list = [results_SAA_dict[_]["expected_cost"] for _ in results_SAA_dict.keys()]

    mean = np.mean(expected_cost_list)
    sem = stats.sem(expected_cost_list)

    confidence_interval = stats.t.interval(confidence_level, len(expected_cost_list)-1, loc=mean, scale=sem)
    # confidence_interval = stats.norm.interval(alpha = confidence_level, loc=mean, scale=sem)
    lower_confidence_level, upper_confidence_level = confidence_interval
    print(f"Mean: {mean}")
    print(f"Lower Confidence Level (95%): {lower_confidence_level}")
    print(f"Upper Confidence Level (95%): {upper_confidence_level}")


SAA_post_process()