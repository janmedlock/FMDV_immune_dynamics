# FMDV reinfection

## A transmission model of foot-and-model-disease viruses in African buffalo with reinfection

**Jan Medlock
[\<medlockj@oregonstate.edu\>](mailto:medlockj@oregonstate.edu),
Sara Carpenter, Ricardo Noé Gerardo Reyes Grimaldo, Erin Gorisch,
Brianna Beechler, Peter Buss, Bryan Charleston, Brian Dugovich,
Simon Gubbins, Anna Jolles, Nick Juleff, Lin-Mari de Klerk-Lorist,
Francois Maree, Eva Perez-Martin, O.L. van Schalkwyk, Katherine Scott,
Fuquan Zhang.**

**Copyright 2014–2026, Jan Medlock et al.  All rights reserved.
Released under the [GNU AGPL 3](LICENSE).**

The scripts and model code are written in Python, using many
third-party libraries, most notably:
[Python](https://www.python.org/),
[NumPy & SciPy](https://www.scipy.org/),
[statsmodels](https://www.statsmodels.org/),
[pandas](https://pandas.pydata.org/),
[PyTables](https://www.pytables.org/),
[Sorted Containers](http://www.grantjenks.com/docs/sortedcontainers/),
[matplotlib](https://matplotlib.org/),
& [Seaborn](https://seaborn.pydata.org/).

[uv](https://docs.astral.sh/uv/) can use the included
[pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) to generate
a virtual environment with the Python and library versions that we
used to write and run the code.

### Simulation

The Python module [herd](herd) simulates the FMDV model.

The submodule [herd._fundamental](herd/_fundamental) contains the
solver to find the population stable age distribution.

#### Simulation scripts

The scripts ending in `_run.py` run the model simulations.
**Most of these takes many cpu-days to run.**

* [simulation_run.py](simulation_run.py), for each of the 3 SATs, runs
  one simulation using the baseline parameter values. It produces a
  file called `simulation.h5`.

* [baseline_run.py](baseline_run.py), for each of the 3 SATs, runs
  1,000 simulations using the baseline parameter values. It produces a
  file called `baseline.h5`.

* [population_size_run.py](population_size_run.py), for each of the 3
  SATs and for 14 different population sizes, runs 1,000 simulations
  using the baseline values for the other parameters. It produces a
  file called `population_size.h5`.

#### Analysis and plotting scripts

These scripts analyze and plot the simulation results. Most of them
require having run the simulation scripts above.

* [mortality_and_birth_rates_plot.py](mortality_and_birth_rates_plot.py)
  plots the mortality and birth rates.

* [initial_conditions_plot.py](initial_conditions_plot.py) plots the
  simulation initial conditions.

* [simulation_plot.py](simulation_plot.py) plots the single simulation
  for each serotype with the baseline parameter values. This requires
  the file `simulation.h5`.

* [baseline_plot.py](baseline_plot.py) analyzes and plots the results
  of the simulations with the baseline parameter values. This requires
  the file `baseline.h5`.

* [population_size_plot.py](population_size_plot.py) analyzes and
  plots the results of varying the population size. This requires the
  file `population_size.h5`.

#### Other Python files in the base directory

In the base directory, besides the scripts for simulation, analysis,
and plotting, there are helper Python modules for those scripts.

* [common.py](common.py) contains common functions and other
  definitions.

* [plotting.py](plotting.py) contains common functions and other
  definitions for plotting.

* [h5.py](h5.py) implements reading and writing the HDF5 files used for
  storing simulation output.

* [sensitivity.py](sensitivity.py) has common plotting code used by
  [population_size_plot.py](population_size_plot.py).

* [simulation.py](simulation.py) has common code used by
  [simulation_run.py](simulation_run.py) and
  [simulation_plot.py](simulation_plot.py).

* [baseline.py](baseline.py) has common code used by
  [baseline_run.py](baseline_run.py) and
  [baseline_plot.py](baseline_plot.py).

* [population_size.py](population_size.py) has common code used by
  [population_size_run.py](population_size_run.py) and
  [population_size_plot.py](population_size_plot.py).

#### Test scripts

The [test](test) directory contains some scripts to test various parts
of the model code, along with [context.py](test/context.py) to allow
the test scripts to import from [herd](herd).

* [run_one.py](test/run_one.py) runs 1 model simulation and plots the
  results.

* [run_many.py](test/run_many.py) runs 100 model simulations for one
  SAT and plots the results.

* [age_structure.py](test/age_structure.py) and
  [age_structure_3d.py](test/age_structure_3d.py) plot the stable age
  structure of the model buffalo population.

* [fundamental_benchmark.py](test/fundamental_benchmark.py) times the
  fundamental solver in [herd._fundamental](herd/_fundamental) for
  finding the stable age structure.

* [initial_conditions.py](test/initial_conditions.py) plots the model
  initial conditions.

* [initial_conditions_aggregate.py](test/initial_conditions_aggregate.py)
  plots the initial conditions, similar to
  [initial_conditions.py](test/initial_conditions.py), but using
  more-explicit calculations.

* [endemic_equilibrium.py](test/endemic_equilibrium.py) shows the
  hazard of infection and the proportion of newborns immune at the
  endemic equilibrium for each SAT.

* [solver_check.py](test/solver_check.py) checks the consistency of
  the solver for the initial conditions, plots block structure of the
  solver matrix, and plots a solution.

* [force_of_infection.ipynb](test/force_of_infection.ipynb) is a
  [Jupyter](https://jupyter.org/) notebook that runs one short
  simulation, examines the force of infection over the simulation, and
  examines the force of infection for random samples of initial
  conditions.

#### Metadata files in the base directory

* [pyproject.toml](pyproject.toml) describes the project, including
  the versions of libraries used directly.

	* [uv.lock](uv.lock) describes the versions of all libraries
      used, including those used indirectly.

* [LICENSE](LICENSE).

* [README.md](README.md), i.e. this file.

  * [Makefile](Makefile) to convert `README.md` to HTML.
