@echo off

REM ---- Pyro configuration (set ONCE here) ----
set PYRO_NS_PORT=8079
set PYRO_NS_BCPORT=8079
set PYRO_BROKEN_MSGWAITALL=1

REM ---- Run PH with Pyro ----
mpiexec -np 1 pyomo_ns -n localhost ^
  : -np 1 dispatch_srvr -n localhost ^
  : -np 1 phsolverserver --pyro-host=localhost --pyro-port=%PYRO_NS_PORT% ^
  : -np 1 runph -m main.py --solver=gurobi --solver-manager=phpyro ^
      --phpyro-required-workers=1 --pyro-host=localhost --pyro-port=%PYRO_NS_PORT% ^
      --shutdown-pyro --default-rho=1 --max-iterations=20