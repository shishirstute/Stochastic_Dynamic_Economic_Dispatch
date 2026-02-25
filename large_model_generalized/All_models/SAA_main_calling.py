import os
import pyomo.pysp.util.rapper as rapper
from pyomo.environ import *
import pandas as pd
import pickle
import time
import numpy as np
from scipy.stats import t


# from parameters_data import *
# import SAA_main # importing main.py which contains the model


method_solve = "EF" #"PH", "EF"

RESULT_FILE = "SAA_results.pkl"

if os.path.exists(RESULT_FILE):
    with open(RESULT_FILE, "rb") as f:
        results = pickle.load(f)
else:
    results = []


for time_interval in range (1,20): #range (3,9,3): # saving number in temporary file
    with open("temp.txt", "w") as f:
        f.write(str(time_interval))  # convert number to string before writing

    # importlib.reload(SAA_main)


    start_time_inc_model = time.time()
    # starting time index
    stsolver = rapper.StochSolver("SAA_main.py")

    # EF method
    sopts = dict()
    # sopts["Presolve"] = 2
    # sopts["Crossover"] = 0
    # sopts["Heuristics"] = 0
    # sopts["mipgap"] = 0.0005
    # sopts["FeasibilityTol"] = 1e-8
    # sopts["ScaleFlag"] = 1
    if method_solve == "EF":
        start_time_exc_model = time.time()
        ef_sol = stsolver.solve_ef("gurobi", sopts=sopts, tee=True)
        # getting expected cost

        expected_cost = stsolver.root_E_obj()
        end_time = time.time()
        print("The expected objective value is", expected_cost)
        results.append(expected_cost)
        with open(RESULT_FILE, "wb") as f:
            pickle.dump(results, f)

def compute_CI(data, confidence_level=0.95):
    vals = np.array(data, dtype=float)  # your list of 20 numbers
    n = len(vals)

    mean = vals.mean()
    s = vals.std(ddof=1)  # sample std
    se = s / np.sqrt(n)

    alpha = 0.05
    tcrit = t.ppf(1 - alpha / 2, df=n - 1)
    ci_low = mean - tcrit * se
    ci_high = mean + tcrit * se

    print("n =", n)
    print("mean =", mean)
    print("95% CI = [{}, {}]".format(ci_low, ci_high))


compute_CI(results, confidence_level=0.95)
