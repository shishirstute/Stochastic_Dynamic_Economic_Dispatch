from plotting_functions_list import *
import os
import pickle
import numpy as np
from post_results_functions_list import *


#
# # for loading specific seed vfa cost function
# # with open("vfa_value_function_cost_seed_3.pkl", "rb") as f:
# #     value_function_cost = pickle.load(f)

# path arrangements
current_working_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_working_dir)
test_case_name = "Texas_7000_bus" # "IEEE_39_bus", "Texas_2000_bus", "Texas_7000_bus"
scenario_number = 50
starting_time_index = 19399

step_size_rule_dict = {"step rule 1":"alpha_20_40"} #,  "step rule 2":"alpha_min_08_1_20", "step rule 3": "alpha_const_05"} #"step rule 2":"alpha_1_1", step rule 4: alpha_min_05_1_20
vfa_actual_expected_cost_list_dict = {} # utilized for plotting approximation error
vfa_tolerance_values_list_dict = {} # utilized for plotting convergence metric

for step_size_rule in step_size_rule_dict.keys():

    seed = 1
    results_dir = current_working_dir + f"\\..\\vfa_results\\{test_case_name}\\scenario_{scenario_number}\\Ts_{starting_time_index}\\{step_size_rule_dict[step_size_rule]}\\"   # \\{step_size_rule_dict[step_size_rule]}\\"
    #
    # value_function_cost = load_and_average_value_functions(seed_start=1, seed_end=17, file_template= results_dir + "/value_function_cost_collections_seed_{seed}.pkl") # this is just for last iteration, please proceed below.
    # value_function_slope = load_and_average_value_functions(seed_start=1, seed_end=17, file_template=results_dir + "/value_function_slope_collections_seed_{seed}.pkl")
    # with open(f"vfa_results/vfa_value_function_cost_averaged.pkl", "wb") as f:
    #     pickle.dump(value_function_cost, f)
    #
    # with open(f"vfa_results/vfa_value_function_slope_averaged.pkl", "wb") as f:
    #     pickle.dump(value_function_slope, f)
    # plot_value_function(value_function_cost)# just for last iteration only


    #################### for averaging, saving and plotting objective value with respect to iterations
    file_template = results_dir + "/vfa_actual_obj_cost_collections_seed_{seed}.pkl" # for actual cost
    # file_template = results_dir + "/vfa_simulated_obj_cost_collections_seed_{seed}.pkl" # for simulated cost
    save_average_file_template = results_dir + "/vfa_actual_obj_cost_collections_averaged.pkl"
    data_to_plot = None


    # # here below it will average values from seed to to seed.
    avg_values = plot_averaging_obj_value_seeds(from_seed=seed, to_seed=seed+18, file_template=file_template, save_average_file_flag=False, save_average_file_template = save_average_file_template, data_to_plot = data_to_plot, show_plot = True)
    # print(avg_values)
    1+1

#     ############ for moving average calculation and plotting #################
#
    # vfa_actual_expected_cost_list  = avg_values # if using averaged value from above averaging function
#     # window_size = 25
#     # relative_improvements = window_relative_improvement(data = vfa_actual_expected_cost_list, window_size = window_size)
#     #
#     # moving_average_window = moving_average_window_size(data = avg_values, window_size = window_size)
#     moving_average_cumulative = cumulative_moving_average(data = avg_values)
#     # # difference with respect to current value
#     # difference_moving_average_window = (np.array(moving_average_window) - np.array(avg_values[window_size-1:]).reshape(-1))
#     difference_moving_average_cumulative =(np.array(moving_average_cumulative) - np.array(avg_values))
#     # # difference within moving average
#     # moving_average_window_intra_difference = (np.array(moving_average_window[:-1]) - np.array(moving_average_window[1:]))/np.array(moving_average_window[:-1])
#     # moving_average_window_intra_difference  = [abs(_) for _ in moving_average_window_intra_difference ] # making absolute value
#     moving_average_cumulative_intra_difference = (np.array(moving_average_cumulative[:-1]) - np.array(moving_average_cumulative[1:]))/np.array(moving_average_cumulative[:-1])
#     moving_average_cumulative_intra_difference = [abs(_) for _ in moving_average_cumulative_intra_difference ] # making absolute value
#     # plotting
#     # plot_averaging_obj_value_seeds(  data_to_plot =moving_average_window)
#     # plot_averaging_obj_value_seeds(  data_to_plot =moving_average_cumulative)
#     # plot_averaging_obj_value_seeds(  data_to_plot =difference_moving_average_window)
#     # plot_averaging_obj_value_seeds(  data_to_plot =difference_moving_average_cumulative)
#     # plot_averaging_obj_value_seeds(data_to_plot =moving_average_window_intra_difference, semilogy_flag = True)
#     plot_averaging_obj_value_seeds( data_to_plot =moving_average_cumulative_intra_difference, semilogy_flag = True)
#     # plot_averaging_obj_value_seeds( data_to_plot =relative_improvements, semilogy_flag = True)
#
#
#     # ##################### for plotting value function cost with respect to iterations ############################
#     # path = r"C:\Users\shishir\OneDrive - Washington State University (email.wsu.edu)\made_by_me\Economic_dispatch\Stochastic_Dynamic_Economic_Dispatch\large_model_generalized\vfa_results\IEEE_39_bus\scenario_50\Ts_19399\value_function_cost_collections_seed_0.pkl"
#     file_template = results_dir + f"/value_function_cost_collections_seed_{seed}.pkl"
#     with open(file_template,"rb") as f:
#         test_data = pickle.load(f)
#     # out_dir = os.path.join(os.path.dirname(__file__), 'plots_test')
#     file_template = results_dir + f"/generator_decision_resolutions.pkl"
#     with open(file_template,"rb") as f:
#         gen_resolutions = pickle.load(f)
#     # plot_value_function_iterations(test_data, num_iterations=10, save_dir=False, show=True, gen_index_list = [1], time_index_list = None, iterations = [0, 1,2,3,4,5, 100], gen_resolutions = gen_resolutions)
#     #
#
#
# # for plotting single picture of for different generators with different iterations
# # plot_vf_grid(test_data,
# #                  gens = [0,1,2,5,7,8,9], times =[0,1,2,3],
# #                  iterations = [0,1,2,3,4,50],
# #                  decision_scale=gen_resolutions,     # dict: decision_scale[g] = multiplier (optional)
# #                  save_path=None,
# #                  dpi=600)
#
#     plot_dir = results_dir.split("\\alpha_")[0]
#     save_path = os.path.join(plot_dir, f"post_plots\\value_function_grid_iterations_3gens_3times.png")
#     plot_vf_grid(test_data,
#                      gens = [0,1,2], times =[0,1,2],
#                      iterations = [0,1,2,3,4,50],
#                      decision_scale=gen_resolutions,     # dict: decision_scale[g] = multiplier (optional)
#                      save_path=None,
#                      dpi=600)
#
#
# ### for plotting qualiity of function approximation ####
#     vfa_actual_expected_cost_list_dict [step_size_rule] = avg_values # note that it is inside for loop
# actual_value =  1379370.8 #1379370.8
# save_plot_flag = False
# plot_dir = results_dir.split("\\alpha_")[0]
# plot_quality_approximation(vfa_actual_expected_cost_list_dict = vfa_actual_expected_cost_list_dict, seed_number = seed,\
#                                plot_dir = plot_dir, save_plot_flag = save_plot_flag, actual_value = actual_value)
#
#
#
#
# #
# # # #
# # # # ### for plotting convergence metric for all alphas #####, note that above also, there is code to plot tolerance but unmanagaed.
#     vfa_tolerance_values_list_dict [step_size_rule] =moving_average_cumulative_intra_difference
# plot_dir = results_dir.split("\\alpha_")[0]
# plot_convergence_all_alphas(vfa_tolerance_values_list_dict = vfa_tolerance_values_list_dict, seed_number = None,\
#                                                plot_dir = plot_dir, save_plot_flag = False)
#



#
# ###############################################
# # for plotting quality approximations for different seeds for 39 bus system, you can commt all above codes ########
# ######################################################
#
# current_working_dir = os.path.dirname(os.path.abspath(__file__))
# os.chdir(current_working_dir)
#
# test_case_name = "IEEE_39_bus"
# scenario_number = 50
# starting_time_index = 19399
#
# # only one step rule used (as in your current experiments)
# step_size_rule_dict = {
#     "step rule 1": "alpha_20_40"
# }
#
# int_list = (2, 3, 5, 10,15,25,50,100)
#
# # extensive-form benchmark
# actual_value = 1379370.8
#
# save_plot_flag = False   # set True when finalizing paper figures
#
# # --------------------------------------------------
# # Load + average
# # --------------------------------------------------
# avg_cost_by_int, plot_dir = load_avg_actual_cost_for_ints(
#     current_working_dir=current_working_dir,
#     test_case_name=test_case_name,
#     scenario_number=scenario_number,
#     starting_time_index=starting_time_index,
#     step_size_rule_dict=step_size_rule_dict,
#     int_list=int_list,
#     seed_start=1,
#     seed_end=19
# )
#
# # --------------------------------------------------
# # Plot quality comparison
# # --------------------------------------------------
# plot_quality_int_comparison(
#     avg_cost_by_int=avg_cost_by_int,
#     actual_value=actual_value,
#     iterations_to_plot=150,
#     save_plot_flag=save_plot_flag,
#     plot_dir=plot_dir,
#     filename="quality_int_different_comparison.png"
# )
#
#








1+1
