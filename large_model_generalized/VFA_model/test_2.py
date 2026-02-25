
import pickle
import matplotlib.pyplot as plt


# load pickle file
file_path = r"C:\Users\shishir\OneDrive - Washington State University (email.wsu.edu)\made_by_me\Economic_dispatch\Stochastic_Dynamic_Economic_Dispatch\large_model_generalized\VFA_model\vfa_results\vfa_actual_obj_cost_collections_seed_9.pkl"
with open(file_path, "rb") as f:
    values = pickle.load(f)   # this should be a list

# iterations
iterations = range(1, len(values) + 1)

# plot
plt.figure()
plt.plot(iterations, values)
plt.xlabel("Iteration")
plt.ylabel("Value")
plt.title("Value vs Iterations")
plt.show()
