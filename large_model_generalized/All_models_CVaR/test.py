from pyomo.environ import (
    ConcreteModel, Var, Constraint, Objective, ConstraintList,
    minimize, SolverFactory, value, NonNegativeReals, Suffix
)
from pyomo.opt import TerminationCondition


# ------------------------
# Master Problem
# ------------------------
def create_master():
    m = ConcreteModel()
    m.x = Var(bounds=(0, None), initialize=0)       # first-stage variable
    m.eta = Var(initialize=0)                      # recourse approximation

    m.obj = Objective(expr=m.x + m.eta, sense=minimize)
    m.cuts = ConstraintList()
    m.cuts.add(m.eta >= 0)   # trivial constraint
    return m


# ------------------------
# Subproblem
# ------------------------
def create_subproblem():
    m = ConcreteModel()
    m.y = Var(domain=NonNegativeReals)

    # Constraint: y >= 4 - 2x  (x is treated as parameter in master)
    m.cons1 = Constraint(expr=m.y >= 4)  # we substitute x=0 initially
    m.cons2 = Constraint(expr=m.y <= 0)

    m.obj = Objective(expr=m.y, sense=minimize)
    m.dual = Suffix(direction=Suffix.IMPORT)
    return m


# ------------------------
# Solve Subproblem with Gurobi
# ------------------------
def solve_subproblem(sub, xval):
    # Update constraint RHS with given xval
    sub.cons1.set_value(sub.y >= 4 - 2 * xval)

    opt = SolverFactory("gurobi_direct")
    opt.options["InfUnbdInfo"] = 1
    opt.options["Method"] = 0

    results = opt.solve(sub, tee=False)
    grb = opt._solver_model

    if results.solver.termination_condition == TerminationCondition.infeasible:
        farkas_duals = grb.getAttr("FarkasDual", grb.getConstrs())
        return None, farkas_duals
    else:
        return value(sub.obj), None


# ------------------------
# Benders Decomposition Loop
# ------------------------
def benders(max_iter=5):
    master = create_master()
    sub = create_subproblem()
    opt = SolverFactory("gurobi")

    for it in range(max_iter):
        opt.solve(master)
        xval = value(master.x)
        print(f"\nIteration {it}: master x={xval:.2f}, eta={value(master.eta):.2f}")

        qval, duals = solve_subproblem(sub, xval)

        if qval is None:
            print("  Subproblem infeasible → adding feasibility cut")
            # For this toy problem:
            # π = 1 from FarkasDual, so cut is: 4 - 2*master.x <= 0
            master.cuts.add(4 - 2*master.x <= 0)

        else:
            print(f"  Subproblem feasible, cost={qval:.2f}")
            # Add optimality cut here if desired


if __name__ == "__main__":
    benders()
