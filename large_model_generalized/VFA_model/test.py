from pyomo.environ import ConcreteModel, Var, Objective, Constraint, NonNegativeReals, SolverFactory, Suffix, value

m = ConcreteModel()

# variables
m.x = Var(domain=NonNegativeReals)
m.y = Var(domain=NonNegativeReals)
m.z = Var(domain=NonNegativeReals)

# equality constraint
m.eq1 = Constraint(expr = 3== m.x)
m.eq2 = Constraint(expr = m.y == 5)
m.eq3 = Constraint(expr = m.x<=3)

m.eq = Constraint(expr = m.x + m.y +m.z >= 5)

# linear objective
m.obj = Objective(expr = m.x + 2*m.y + 3*m.z)

# request duals from solver
m.dual = Suffix(direction=Suffix.IMPORT)

# solve
res = SolverFactory('gurobi').solve(m, tee=True)
# or: SolverFactory('glpk').solve(m)

print("x* =", value(m.x))
print("y* =", value(m.y))
print("obj* =", value(m.obj))
print("dual (eq1) =", m.dual[m.eq1])
print("dual (eq2) =", m.dual[m.eq2])
print("dual (eq) =", m.dual[m.eq])