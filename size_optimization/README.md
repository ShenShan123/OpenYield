# SRAM sizing optimization

This directory contains two independent workflows: circuit-backed searches that call the current SRAM compiler and Xyce, and the offline `openyield_v2/` surrogate package. Run commands from the repository root. The current release is V2.2.6; array and clock limits are in the [compiler tutorial](../sram_compiler/README.md).

## Circuit-backed search

Install the OpenYield environment from `environment.yml`, confirm `Xyce` is on `PATH`, then install any optional packages required by the chosen method. `config_sram.yaml` and the circuit YAMLs define the parameter ranges; `exp_utils.py` connects them to the compiler. The driver sizes and timing lookup remain fixed across cell candidates and PVT samples.

| Method | Script |
|---|---|
| Simulated annealing, particle swarm, random | `demo_sa.py`, `demo_pso.py`, `demo_random.py` |
| Bayesian and surrogate methods | `demo_cbo.py`, `demo_tssbo.py`, `demo_cpn.py`, `demo_roseopt.py` |
| CMA-ES and SMAC | `demo_cmaes.py`, `demo_smac.py` |
| Multi-objective search | `demo_nsgaii.py`, `demo_moead.py`, `demo_mobo.py` |

A small entry-point example:

```bash
python size_optimization/demo_sa.py
```

`main_opt.py` at the repository root offers an interactive selector for the demo algorithms. `experiment.py` offers joint architecture and transistor sizing or sizing on one or all five fixed array configurations:

```bash
python size_optimization/experiment.py
```

The earlier standalone architecture-stage SMAC class was unused and has been removed. `experiment.py` still uses the historical `TwoStageOptimizer` class name internally; its current interactive choices are joint search and fixed-configuration sizing. Search outputs are written under the optimizer's experiment directories; keep generated runs out of Git.

The [detailed algorithm notes](电路算法说明文档.md) describe the parameter space and objective. The [MOBO](MOBO/README.md) and [NSGA-II](NSGA-II/Readme.md) pages show their direct SRAM entry points. Equivalent circuit evaluations are approximations; compare with a full-transistor mode 0 run before interpreting their metrics.

### Delay limits and returned designs

Every circuit-backed evaluation checks two delay limits. Read delay must stay within 1.20 times the nominal read delay of the default design at the same array size, corner, temperature, and equivalent mode, and never above the clock's `low_read` budget. Write delay must stay within `metrics.delay.upper[1]` in `sram_compiler/config_yaml/global.yaml` (100 ps). Both limits apply to the simulated delays of one array, reported as `raw_read_delay` and `raw_write_delay`. In `experiment.py`, the reported `read_delay` and `write_delay` also include the chip-select and multiplexer stages for multi-array configurations, scaled up when an array has fewer than 64 columns, so they can far exceed the limits of a feasible design. Results carry the signed slack `delay / limit - 1` in `delay_slack`, the summed positive slack in `constraint_violation`, and a `feasible` flag. The default-design read baseline is simulated once per configuration and cached; if that simulation fails, the search stops with `BaselineCalibrationError` instead of running without a read limit. `experiment.py` applies the same limits in joint and fixed-configuration runs.

Single-objective searches rank candidates by `merit - 10 * constraint_violation`, and a failed simulation scores -100. Each search returns its best feasible design, or the least-violating design when none is feasible; the returned `merit` is the raw FoM. NSGA-II uses constrained domination, MOEA/D replaces neighbours feasibility-first, and MOBO weights expected hypervolume improvement by a feasibility model. Their Pareto sets hold only feasible designs when any exist.

The read baseline and the `experiment.py` starting point use the compiler's default cell (pull-down 205 nm, length 50 nm), which lies outside the search ranges in `config_sram.yaml` (pull-down at most 135 nm, length at least 70 nm). In our real-Xyce checks, 1 of 28 successful search candidates met both limits. At 32x1, 10 of 11 missed the read limit; at 16x16 to 32x32, all 17 missed the 100 ps write limit. The returned design was then the starting design or the least-violating candidate.

Many sampled transistor sizes fail in simulation: the write does not finish inside the clock window, precharge overlaps the access, or Xyce aborts. These count as failed evaluations; the search continues.

### Budgets and run cost

`max_iter` is the search budget in circuit evaluations for every method. Single-objective methods and every `experiment.py` joint run also simulate their starting design first, so they make `max_iter + 1` simulations. NSGA-II derives an even population of `2 * round(sqrt(max_iter))`, clipped to 4–100, and runs `max_iter // population - 1` generations after the initial population. MOEA/D uses the largest four-objective weight lattice with at most `max_iter / 5` subproblems unless `--h` is given. MOBO spends `min(20, max_iter // 2)` evaluations on initial samples and the rest on acquisitions.

The single-objective `demo_*.py` entry points simulate a 32-row, 1-column array. `demo_nsgaii.py`, `demo_moead.py`, and `demo_mobo.py` also search the array shape, as do `experiment.py` joint runs; rows range over 16–512 and columns over 16–256. Each new array shape first simulates its own read baseline. In our full-transistor checks, a 16x16 evaluation took about 20–40 minutes and a 32x32 evaluation about 65–110 minutes. The conda Xyce build uses threaded OpenBLAS and otherwise starts one thread per core, so set the thread counts before running several searches at once:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Offline OpenYield V2 package

`openyield_v2/` reads bundled static 6T and 10T datasets. It does not call Xyce during optimization. Those datasets were collected under earlier cell and equivalent-model settings and are not current per-device yield evidence.

```bash
python -m pip install -r size_optimization/openyield_v2/requirements.txt
python -m size_optimization.openyield_v2.run_experiment --dry-run
python -m size_optimization.openyield_v2.run_experiment
```

See the [offline package guide](openyield_v2/README.md) for algorithm selection, budgets, and output files.

The proposed method uses TabPFN. Recent `tabpfn` releases default to the 2.5 or 2.6 weights, which are gated behind a licence acceptance on first download; `export TABPFN_MODEL_VERSION=v2` selects the v2 weights, which download without that step.
