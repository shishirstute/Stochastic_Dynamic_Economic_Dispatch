import sys
import traceback
from copy import deepcopy
from pyomo.environ import value

# Import project parameters and model builder
try:
    from parameters_data_another import *
    from vfa_functions_list_modified_stage import vfa_first_stage_model
except Exception as e:
    print("IMPORT_ERROR", e)
    traceback.print_exc()
    sys.exit(1)

# Recreate the gen_decision_space_dict and resolution used by the main script
try:
    gen_decision_space_dict = {}
    gen_decision_resolution = {}
    normalize_to_limit_integer_flag = True
    normalizing_value_integer = 100
    for index, gen_data in gen_df.iterrows():
        if gen_data["py_index"] in Gen_index_exc_wind_solar:
            if normalize_to_limit_integer_flag:
                Pmax = gen_data['Pmax']
                if Pmax > normalizing_value_integer:
                    rate_to_kW = Pmax/normalizing_value_integer
                    Pmax = normalizing_value_integer
                    gen_decision_resolution[gen_data["py_index"]] = rate_to_kW
                    gen_decision_space_dict[gen_data["py_index"]] = list(range(Pmax + 4))
                else:
                    rate_to_kW = 1
                    gen_decision_resolution[gen_data["py_index"]] = 1
                    gen_decision_space_dict[gen_data["py_index"]] = list(range(int(gen_data["Pmax"]) + 4))
            else:
                gen_decision_resolution[gen_data["py_index"]] = 1
                gen_decision_space_dict[gen_data["py_index"]] = list(range(int(gen_data["Pmax"]) + 4))
        else:
            gen_decision_resolution[gen_data["py_index"]] = 1
except Exception as e:
    print("ERROR building gen_decision_space_dict:", e)
    traceback.print_exc()
    sys.exit(1)

# Build initial value function slope and cost dicts
try:
    time_steps_local = int((int(open('temp.txt').read())/4) * 60 / interval_minutes)
    time_list = list(range(time_steps_local))
except Exception:
    # fallback to provided time_steps if available
    try:
        time_steps_local = time_steps
        time_list = list(range(time_steps_local))
    except Exception as e:
        print("Cannot determine time_steps", e)
        sys.exit(1)

value_function_slope = {(gen, t, l): 0 for gen in Gen_index_exc_wind_solar for l in gen_decision_space_dict[gen] for t in time_list}
value_function_cost = deepcopy(value_function_slope)

print("Counts: gen_decision_space_dict entries:", len(gen_decision_space_dict), "value_function_cost size:", len(value_function_cost))

# Build model
try:
    model1 = vfa_first_stage_model(epigraph_flag=True, gen_decision_resolution=gen_decision_resolution,
                                   value_function_slope=value_function_slope, value_function_cost=value_function_cost,
                                   gen_decision_space_dict=gen_decision_space_dict, bus_df=bus_df, gen_df=gen_df,
                                   gen_cost_df=gen_cost_df, branch_df=branch_df, baseMVA=baseMVA,
                                   wind_gen_index_list=wind_gen_index_list, wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict,
                                   solar_gen_expected_power_multiplier_dict=solar_gen_expected_power_multiplier_dict, time_steps=time_steps_local,
                                   load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, interval_minutes=interval_minutes,
                                   ramp_percentage_dict=ramp_percentage_dict, regularization_parameter=0.000001, use_first_stage_cost_to_second_stage_flag=True,
                                   load_curtail_cost_rate=load_curtail_cost_rate, wind_curtail_cost_rate=wind_curtail_cost_rate,
                                   solar_curtail_cost_rate=solar_curtail_cost_rate, gen_curtail_cost_rate=gen_curtail_cost_rate,
                                   solar_gen_index_list=solar_gen_index_list, consider_only_committed_generator_flag=False)
except Exception as e:
    print("ERROR building model1:", e)
    traceback.print_exc()
    sys.exit(1)

# Extract model keys and dict keys samples
model_keys = list(model1.Gen_decision_time_index)
dict_keys = list(value_function_cost.keys())

print("Sample model keys (first 6):", model_keys[:6])
print("Sample dict keys (first 6):", dict_keys[:6])

# Types
print("Type of first model key:", type(model_keys[0]), "contents:", model_keys[0])
print("Type of first dict key:", type(dict_keys[0]), "contents:", dict_keys[0])

# Missing keys tests
missing_in_model = [k for k in dict_keys if k not in model1.Gen_decision_time_index]
missing_in_dict = [k for k in model_keys if k not in value_function_cost]

print("missing_in_model count:", len(missing_in_model))
print("missing_in_dict count:", len(missing_in_dict))
if len(missing_in_model) > 0:
    print("examples missing_in_model:", missing_in_model[:10])
if len(missing_in_dict) > 0:
    print("examples missing_in_dict:", missing_in_dict[:10])

# Try updating Params using model's index set and set_value
try:
    for idx in model1.Gen_decision_time_index:
        # get value from dict using exact idx
        v = value_function_cost.get(idx, None)
        s = value_function_slope.get(idx, None)
        model1.value_function_cost.set_value(idx, v)
        model1.value_function_slope.set_value(idx, s)
except Exception as e:
    print("Error during Param.set_value loop:", e)
    traceback.print_exc()

# Verify updated values
not_updated = []
for idx in model1.Gen_decision_time_index:
    wanted = value_function_cost.get(idx, None)
    try:
        got = value(model1.value_function_cost[idx])
    except Exception:
        got = None
    if wanted is None:
        not_updated.append((idx, 'wanted_missing', got))
    else:
        try:
            if not (got == wanted or (isinstance(got, float) and abs(got - wanted) < 1e-9)):
                not_updated.append((idx, wanted, got))
        except Exception:
            not_updated.append((idx, wanted, got))
    if len(not_updated) >= 10:
        break

print("first mismatches (idx, wanted, got) up to 10:", not_updated)
print("total model indices count:", len(list(model1.Gen_decision_time_index)))

# Also check if any part of model stores numeric copies of value_function_cost at build time
import inspect
src = inspect.getsource(vfa_first_stage_model)
if 'value_function_cost' in src and 'value_function_cost[' in src:
    print("Builder references 'value_function_cost' directly in source (OK if used as Param).\nSnippet around occurrences:\n")
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if 'value_function_cost' in line:
            start = max(0, i-2)
            end = min(len(lines), i+3)
            print('\n'.join(lines[start:end]))

print("DIAGNOSTIC DONE")

# Modify: perform parity test comparing in-place update vs rebuild
import random

print('\n--- START PARITY TEST ---')
# Create a modified value_function_cost: set all entries to 1.0 (or small random) to simulate an update
new_value_function_cost = {k: float(1.0) for k in value_function_cost.keys()}
new_value_function_slope = {k: float(0.0) for k in value_function_slope.keys()}

# 1) Update model1 in-place using item-level set_value
try:
    for idx in model1.Gen_decision_time_index:
        # item-level set_value
        try:
            model1.value_function_cost[idx].set_value(new_value_function_cost[idx])
            model1.value_function_slope[idx].set_value(new_value_function_slope[idx])
        except Exception as e:
            # try alternate form
            try:
                model1.value_function_cost[idx] = new_value_function_cost[idx]
                model1.value_function_slope[idx] = new_value_function_slope[idx]
            except Exception:
                pass
    print('In-place Param update completed')
except Exception as e:
    print('Error during in-place item-level set_value:', e)

# 2) Clear any Var.value to avoid MIP-start influence
from pyomo.environ import Var
for v in model1.component_objects(Var, active=True):
    if v.is_indexed():
        for idx in v:
            try:
                v[idx].value = None
            except Exception:
                pass
    else:
        try:
            v.value = None
        except Exception:
            pass
print('Cleared Var.value for model1')

# 3) Solve model1 (updated in-place)
solver_name = 'gurobi'
from pyomo.environ import SolverFactory, value
solver = SolverFactory(solver_name)
# make deterministic options
try:
    solver.options.update({'Threads': 1, 'Seed': 1, 'Heuristics': 0, 'mipgap': 0})
except Exception:
    pass
print('Solving in-place-updated model (model1)...')
res_inplace = solver.solve(model1, tee=False)
obj_inplace = None
try:
    obj_inplace = value(model1.first_stage_objective())
except Exception as e:
    print('Could not evaluate objective for in-place model:', e)
print('Objective (in-place):', obj_inplace)

# capture some stage1 decisions
def extract_stage1(model):
    out = {}
    for (g,t) in list(model.Gen_exc_wind_solar_time_index)[:200]:
        try:
            out[g,t] = float(value(model.gen_Pg_ss[g,t]))
        except Exception:
            out[g,t] = None
    return out

stage_inplace = extract_stage1(model1)

# 4) Rebuild a fresh model with new params
try:
    m_rebuild = vfa_first_stage_model(epigraph_flag=True, gen_decision_resolution=gen_decision_resolution,
                                   value_function_slope=new_value_function_slope, value_function_cost=new_value_function_cost,
                                   gen_decision_space_dict=gen_decision_space_dict, bus_df=bus_df, gen_df=gen_df,
                                   gen_cost_df=gen_cost_df, branch_df=branch_df, baseMVA=baseMVA,
                                   wind_gen_index_list=wind_gen_index_list, wind_gen_expected_power_multiplier_dict=wind_gen_expected_power_multiplier_dict,
                                   solar_gen_expected_power_multiplier_dict=solar_gen_expected_power_multiplier_dict, time_steps=time_steps_local,
                                   load_expected_power_multiplier_dict=load_expected_power_multiplier_dict, interval_minutes=interval_minutes,
                                   ramp_percentage_dict=ramp_percentage_dict, regularization_parameter=0.000001, use_first_stage_cost_to_second_stage_flag=True,
                                   load_curtail_cost_rate=load_curtail_cost_rate, wind_curtail_cost_rate=wind_curtail_cost_rate,
                                   solar_curtail_cost_rate=solar_curtail_cost_rate, gen_curtail_cost_rate=gen_curtail_cost_rate,
                                   solar_gen_index_list=solar_gen_index_list, consider_only_committed_generator_flag=False)
    print('Rebuilt model (m_rebuild) with new params')
except Exception as e:
    print('ERROR rebuilding model:', e)
    traceback.print_exc()
    sys.exit(1)

# Solve rebuilt model
for v in m_rebuild.component_objects(Var, active=True):
    if v.is_indexed():
        for idx in v:
            try:
                v[idx].value = None
            except Exception:
                pass
    else:
        try:
            v.value = None
        except Exception:
            pass
print('Solving rebuilt model (m_rebuild)...')
res_rebuild = solver.solve(m_rebuild, tee=False)
obj_rebuild = None
try:
    obj_rebuild = value(m_rebuild.first_stage_objective())
except Exception as e:
    print('Could not evaluate objective for rebuild model:', e)
print('Objective (rebuild):', obj_rebuild)

stage_rebuild = {}
for (g,t) in list(m_rebuild.Gen_exc_wind_solar_time_index)[:200]:
    try:
        stage_rebuild[g,t] = float(value(m_rebuild.gen_Pg_ss[g,t]))
    except Exception:
        stage_rebuild[g,t] = None

# 5) Compare
print('\n--- COMPARISON ---')
print('obj_inplace == obj_rebuild ?', obj_inplace == obj_rebuild)
if obj_inplace is not None and obj_rebuild is not None:
    print('abs diff:', None if obj_inplace is None or obj_rebuild is None else abs(obj_inplace - obj_rebuild))

# compare stage1 decisions for first 200 pairs
diffs = []
for k in stage_rebuild.keys():
    a = stage_rebuild.get(k)
    b = stage_inplace.get(k)
    if a is None and b is None:
        continue
    if a is None or b is None or abs(a - b) > 1e-6:
        diffs.append((k, a, b))
        if len(diffs) > 10:
            break

print('number of differing (g,t) among first 200:', len(diffs))
if diffs:
    print('examples:', diffs[:10])

print('\nDIAGNOSTIC PARITY DONE')
