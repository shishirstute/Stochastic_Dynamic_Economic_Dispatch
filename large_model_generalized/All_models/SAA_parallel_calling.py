import os
import pyomo.pysp.util.rapper as rapper
import SAA_main
import pickle
from multiprocessing import Pool, Lock, Manager
import shutil

# parameters to change here
M = 10 # number of times you want to run SAA
N =20 # number of samples, check main file for this number


result_file_name = f"7000_bus_SAA_N{N}_M{M}"

current_working_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = current_working_dir + '/SAA_results'
os.makedirs(results_dir, exist_ok=True)

results_SAA_dict = {}

def SAA_parallel_call_function(iteration_number, lock):


    temp_dir = current_working_dir +  f'/temp_M{M}N{N}'
    os.makedirs(temp_dir, exist_ok=True)

    results_SAA_dict = {}


    with lock: # to prevent from accessing this below lines at the same time by all seeds/iteration as it will conflict
        with open(os.path.join(current_working_dir,"temp.txt"),'w') as file:
            file.write(str(iteration_number))
        stsolver = rapper.StochSolver("SAA_main.py")

    # stsolver = rapper.StochSolver("main_pysp.py")

    # memory_calculation() # activate to calculate memory usage
    sopts = dict()
    sopts["Crossover"] = 0
    sopts["Method"] = 2 # 2 for barrier method, 1 for simplex method
    # sopts["Presolve"] = 0
    # sopts["Heuristics"] = 0
    # sopts["FeasibilityTol"] = 1e-8
    # sopts["ScaleFlag"] = 1
    ef_sol = stsolver.solve_ef("gurobi", sopts = sopts, tee = True)
    # ef_sol = stsolver.solve_ph("gurobi", default_rho=1) # for ph




    ### post processing of results

    # getting expected cost
    expected_cost = stsolver.root_E_obj()
    results_SAA_dict["expected_cost"] = expected_cost # writing solution
    print("The expected objective value is", expected_cost)

    # saving results to pickle file
    # saving results_SAA_dict temporarily to pickle file
    with open(f"{temp_dir}/SAA_iter{iteration_number}.pkl", 'wb') as file:
        pickle.dump(results_SAA_dict, file, protocol=pickle.HIGHEST_PROTOCOL)

def collect_compile_save_result():

    ''' here finally collects all above independent seeds file and create one dictionary which can then be saved'''

    results_SAA_dict = {}
    temp_dir = current_working_dir + f'/temp_M{M}N{N}' # ensure that it is same directory where you store temp result.

    for iteration_number in range(0, M):
        results_SAA_dict[f"SAA_{iteration_number}"] = {}
        with open(f"{temp_dir}/SAA_iter{iteration_number}.pkl", 'rb') as file:
            results_SAA_dict[f"SAA_{iteration_number}"] = pickle.load(file)

    with open(f"{results_dir}/{result_file_name}.pkl", 'wb') as file:
        pickle.dump(results_SAA_dict, file, protocol=pickle.HIGHEST_PROTOCOL)

#
# if __name__ == "__main__":
#
#     manager = Manager() # for locking option
#     lock = manager.Lock()
#
#     with Pool(1) as pool:
#         pool.starmap(SAA_parallel_call_function, [(i, lock) for i in range(0,M)])

    collect_compile_save_result()
