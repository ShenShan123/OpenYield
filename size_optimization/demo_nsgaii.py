"""
SRAM Circuit Optimization using NSGA-II
使用NSGA-II算法的SRAM电路多目标优化
优化目标: SNM(最大化), 功耗(最小化), 面积(最小化), 延时(最小化)
9维输入: row_idx, col_idx, pu_width, pd_width, pg_width, length, pd_model_idx, pg_model_idx, pmos_model_idx
"""

import math
import os
import sys
import time
import numpy as np
import torch
import warnings
import csv
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

if not hasattr(np, 'trapezoid'):
    np.trapezoid = np.trapz

class Tee:
    def __init__(self, *files):
        self.files = files
    
    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()
    
    def flush(self):
        for f in self.files:
            f.flush()

import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from size_optimization.exp_utils import (
    seed_set, create_directories, evaluate_sram, ModifiedSRAMParameterSpace,
    get_default_transistor_features,
    get_peripheral_params_from_yaml, PERIPHERAL_ALL_KEYS,
    BestTracker, constraint_violation,
)
from utils import estimate_bitcell_area

# Import NSGA-II module
# from size_optimization.NSGA_II.evolution import Evolution
sys.path.append(os.path.join(project_root, 'size_optimization', 'NSGA-II'))
from evolution import Evolution

# Define Problem class for NSGA-II
class Problem:
    def __init__(self, objectives, num_of_variables, variables_range, variables_type=None, expand=True, same_range=False, default_features=None,
                 violation=None):
        # ``violation(*features)`` returns the summed delay violation (0 = feasible)
        self.violation = violation
        self.objectives = objectives
        self.num_of_variables = num_of_variables
        self.variables_range = variables_range
        self.variables_type = variables_type
        self.expand = expand
        self.same_range = same_range
        self.default_features = default_features
        self._first_individual = True
        
    def generate_individual(self):
        # from size_optimization.NSGA_II.population import Individual
        # from population import Individual
        import sys
        if os.path.join(project_root, 'size_optimization', 'NSGA-II') not in sys.path:
            sys.path.append(os.path.join(project_root, 'size_optimization', 'NSGA-II'))
        
        # 尝试直接从 individual 模块导入，如果失败则尝试从 population 模块导入（虽然 Individual 定义在 individual.py）
        try:
            from individual import Individual
        except ImportError:
            try:
                from population import Individual
            except ImportError:
                # 最后的手段：手动定义一个简单的 Individual 类，如果原来的太复杂无法导入
                class Individual:
                    def __init__(self, features=None):
                        self.features = features
                        self.objectives = []
                        self.dominated_solutions = []
                        self.domination_count = 0
                        self.rank = 0
                        self.crowding_distance = 0
                        
                    def dominates(self, other_individual):
                        and_condition = True
                        or_condition = False
                        for first, second in zip(self.objectives, other_individual.objectives):
                            if first > second:
                                and_condition = False
                            if first < second:
                                or_condition = True
                        return (and_condition and or_condition)
        
        if self._first_individual and self.default_features is not None:
            self._first_individual = False
            features = list(self.default_features)
        else:
            features = []
            for i in range(self.num_of_variables):
                lower, upper = self.variables_range[i]
                if self.variables_type[i] == 'int':
                    features.append(int(np.random.randint(int(lower), int(upper) + 1)))
                else:
                    features.append(float(np.random.uniform(float(lower), float(upper))))
        
        ind = Individual()
        ind.features = features
        return ind
        
    def calculate_objectives(self, individual):
        if self.expand:
            individual.objectives = [f(*individual.features) for f in self.objectives]
        else:
            individual.objectives = [f(individual.features) for f in self.objectives]
        if self.violation is not None:
            individual.violation = (self.violation(*individual.features) if self.expand
                                    else self.violation(individual.features))


def nsga2_schedule(budget, pop_size=None):
    """Return ``(pop_size, generations)`` simulating at most ``budget`` designs.

    The initial population costs ``pop_size`` evaluations and each generation
    one brood of ``pop_size`` children.
    """
    budget = max(2, int(budget))
    if pop_size is None:
        pop_size = min(100, max(4, 2 * int(round(math.sqrt(budget)))))
    pop_size = max(2, min(int(pop_size), budget))
    pop_size -= pop_size % 2
    return pop_size, max(0, budget // pop_size - 1)


def main(config_path="config_sram.yaml", problem=None, max_iter=None, circuit_mode=1, pop_size=None):
    """
    Main function for NSGA-II joint optimization

    ``max_iter`` is the evaluation budget, as for the other optimizers
    (default 800); ``pop_size`` overrides the population derived from it.
    Delay limits enter through constrained domination, and the returned best
    is the feasible-first design over every evaluation.
    """
    # Save external problem before local variable shadows it
    _external_problem = problem
    _use_external = (_external_problem is not None
                     and isinstance(_external_problem, (tuple, list))
                     and len(_external_problem) >= 2)
    # log_dir = Path(project_root) / "results" / "nsgaii"
    # log_dir.mkdir(parents=True, exist_ok=True)
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # log_file = log_dir / f"nsgaii_output_{timestamp}.txt"
    
    # original_stdout = sys.stdout
    # log_fileobj = open(log_file, 'w', encoding='utf-8')
    # sys.stdout = Tee(original_stdout, log_fileobj)
    
    print("=" * 70)
    print("SRAM Joint Multi-Objective Optimization using NSGA-II")
    print("9输入: row_idx, col_idx + 7个晶体管参数")
    print("4目标: SNM, Power, Area, Delay")
    print("=" * 70)
    
    # NSGA-II parameters: population and generations that fit the evaluation budget
    budget = max_iter if max_iter is not None else 800
    num_of_individuals, num_of_generations = nsga2_schedule(budget, pop_size)
    print(f"Budget {budget}: population {num_of_individuals}, generations {num_of_generations} "
          f"({num_of_individuals * (num_of_generations + 1)} evaluations)")
    tracker = BestTracker()
    
    gen_unused_cells = (circuit_mode == 1)
    
    # 设置日志文件
    # log_dir = Path(project_root) / "results" / "nsgaii"
    # log_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir = Path(project_root) / "size_optimization" / "experiment" / "NSGA-II"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # 确保基础 sim 目录存在
    create_directories()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from size_optimization.experiment import ArchitectureConfigurationSpace, ModifiedSRAMParameterSpace
    
    arch_space = ArchitectureConfigurationSpace()
    param_space = ModifiedSRAMParameterSpace(config_path)
    nmos_choice_count = len(param_space.param_info.get("nmos_model", {}).get("choices", [])) or 1
    pmos_choice_count = len(param_space.param_info.get("pmos_model", {}).get("choices", [])) or 1
    default_vector, pd_model_idx, pg_model_idx, pmos_idx = get_default_transistor_features(param_space, split_nmos=True)
    row_idx = arch_space.row_choices.index(16) if 16 in arch_space.row_choices else 0
    col_idx = arch_space.column_choices.index(16) if 16 in arch_space.column_choices else 0
    default_features = [
        row_idx,
        col_idx,
        default_vector[0],
        default_vector[1],
        default_vector[2],
        default_vector[3],
        pd_model_idx,
        pg_model_idx,
        pmos_idx,
    ]
    variables_range = [
        (0, len(arch_space.row_choices) - 1),
        (0, len(arch_space.column_choices) - 1),
        (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
        (0, nmos_choice_count - 1),
        (0, nmos_choice_count - 1),
        (0, pmos_choice_count - 1),
    ]
    variables_type = ['int', 'int', 'float', 'float', 'float', 'float', 'int', 'int', 'int']
    
    evaluation_counter = {'count': 0}
    iteration_csv_tag = f"NSGAII_{num_of_generations}_{timestamp}"
    experiment_dir = Path(project_root) / "size_optimization" / "experiment" / "NSGA-II"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    iteration_csv_path = experiment_dir / f"stage2_iterations_live_joint_{iteration_csv_tag}.csv"
    iteration_csv_fields = [
        "iteration", "fom", "success", "rows", "cols", "num_arrays",
        "pg_width", "pd_width", "pu_width", "length",
        "pd_model_name", "pg_model_name", "nmos_model_name", "pmos_model_name",
    ] + list(PERIPHERAL_ALL_KEYS) + [
        "min_snm", "hold_snm", "read_snm", "write_snm",
        "read_delay", "write_delay", "max_delay",
        "read_power", "write_power", "max_power", "total_power",
        "single_array_area", "total_area",
        "objective_0", "objective_1", "objective_2", "objective_3",
        "constraint_0", "constraint_1",
    ]
    # 加载外围电路默认参数，用于每次评估
    _peripheral_defaults = get_peripheral_params_from_yaml()

    def _append_iteration_csv(record):
        if not record.get("success", False):
            return
        write_header = not iteration_csv_path.exists()
        with open(iteration_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=iteration_csv_fields)
            if write_header:
                writer.writeheader()
            writer.writerow({k: record.get(k, "") for k in iteration_csv_fields})
            
    def evaluate_joint(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx):
        import torch
        x_norm = torch.tensor([
            pu_width_norm, pd_width_norm, pg_width_norm, length_norm,
            pd_model_idx, pg_model_idx, pmos_idx
        ], dtype=torch.float32)
        params = param_space.convert_params(x_norm, categorical_indices=True)
        
        pu_width = params['pu_width']
        pd_width = params['pd_width']
        pg_width = params['pg_width']
        length = params['length']
        pd_model_name = params['pd_model_name']
        pg_model_name = params['pg_model_name']
        pmos_model_name = params['pmos_model_name']
        
        rows = arch_space.row_choices[int(row_idx)]
        cols = arch_space.column_choices[int(col_idx)]
        array_capacity = rows * cols
        num_arrays = arch_space.total_bits // array_capacity
        
        from size_optimization.experiment import evaluate_sram_with_config
        
        # 构建完整参数字典：bitcell + 外围电路默认参数
        params_dict = dict(_peripheral_defaults)
        params_dict.update({
            'pu_width': pu_width, 'pd_width': pd_width, 'pg_width': pg_width, 'length': length,
            'pd_model_name': pd_model_name, 'pg_model_name': pg_model_name,
            'nmos_model_name': params.get('nmos_model_name'), 'pmos_model_name': pmos_model_name
        })
        
        objectives, constraints, result, success = evaluate_sram_with_config(
            params_dict, num_rows=rows, num_cols=cols, num_arrays=num_arrays,
            stage_label="joint/NSGA-II", gen_unused_cells=gen_unused_cells
        )
        
        iteration_num = evaluation_counter["count"]
        evaluation_counter["count"] += 1
        
        fom = -10.0
        if success and result:
            max_delay = max(result.get("read_delay", 0), result.get("write_delay", 0))
            area = result.get("area", 0)
            min_snm = result.get("min_snm", 0)
            max_power = result.get("max_power", 0)
            if min_snm > 0 and max_power > 0 and area > 0 and max_delay > 0:
                fom = np.log10(min_snm / (max_power * np.sqrt(area) * max_delay))
            result["merit"] = fom
            result["num_arrays"] = num_arrays
        tracker.offer(dict(params_dict, rows=rows, cols=cols), constraints, result, success)
        
        if success and result:
            min_snm = result.get("min_snm", 0.0)
            max_power = result.get("max_power", 0.0)
            max_delay = result.get("max_delay", max(result.get("read_delay", 0.0), result.get("write_delay", 0.0)))
            area = result.get("area", 0.0)
            nsga_objectives = [-min_snm, max_power, area, max_delay]
        else:
            nsga_objectives = [0.0, 10.0, 5e-6, 5e-8]

        record = {
            "iteration": iteration_num, "fom": fom, "success": success,
            "rows": rows, "cols": cols, "num_arrays": num_arrays,
            "pg_width": params.get("pg_width"), "pd_width": params.get("pd_width"),
            "pu_width": params.get("pu_width"), "length": params.get("length"),
            "pd_model_name": params.get("pd_model_name"), "pg_model_name": params.get("pg_model_name"),
            "nmos_model_name": params.get("nmos_model_name"), "pmos_model_name": params.get("pmos_model_name"),
        }
        # 添加外围电路参数到记录
        for pk in PERIPHERAL_ALL_KEYS:
            record[pk] = params_dict.get(pk, "")
        
        if success and result:
            total_power = result.get("total_power", result.get("max_power", 0))
            single_area = result.get("single_array_area", result.get("area", 0))
            total_area = result.get("area", 0)
            record.update({
                "min_snm": result.get("min_snm", 0),
                "hold_snm": result.get("hold_snm", 0),
                "read_snm": result.get("read_snm", 0),
                "write_snm": result.get("write_snm", 0),
                "read_delay": result.get("read_delay", 0),
                "write_delay": result.get("write_delay", 0),
                "max_delay": max(result.get("read_delay", 0), result.get("write_delay", 0)),
                "read_power": result.get("read_power", 0),
                "write_power": result.get("write_power", 0),
                "max_power": result.get("max_power", 0),
                "total_power": total_power,
                "single_array_area": single_area,
                "total_area": total_area,
            })
            
        record["objective_0"] = nsga_objectives[0]
        record["objective_1"] = nsga_objectives[1]
        record["objective_2"] = nsga_objectives[2]
        record["objective_3"] = nsga_objectives[3]
            
        if constraints:
            record["constraint_0"] = constraints[0] if len(constraints) > 0 else 0
            record["constraint_1"] = constraints[1] if len(constraints) > 1 else 0
            
        _append_iteration_csv(record)
        return nsga_objectives, constraints, result, success

    # Every design is simulated once; objectives, violation and the Pareto
    # report all read this cache.
    eval_cache = {}

    def _internal_key(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx):
        return (int(row_idx), int(col_idx), round(float(pu_width_norm), 10), round(float(pd_width_norm), 10),
                round(float(pg_width_norm), 10), round(float(length_norm), 10),
                int(pd_model_idx), int(pg_model_idx), int(pmos_idx))

    def evaluate_cached(*features):
        key = _internal_key(*features)
        if key not in eval_cache:
            eval_cache[key] = evaluate_joint(*features)
        return eval_cache[key]

    def get_objectives_for_params(*features):
        return evaluate_cached(*features)[0]

    def violation_of(*features):
        _, constraints, result, success = evaluate_cached(*features)
        return constraint_violation(constraints) if success and result else float('inf')

    def f1_snm(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx):
        return get_objectives_for_params(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx)[0]
    
    def f2_power(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx):
        return get_objectives_for_params(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx)[1]
    
    def f3_area(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx):
        return get_objectives_for_params(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx)[2]
    
    def f4_delay(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx):
        return get_objectives_for_params(row_idx, col_idx, pu_width_norm, pd_width_norm, pg_width_norm, length_norm, pd_model_idx, pg_model_idx, pmos_idx)[3]

    # 当外部problem提供时, 使用外部参数空间和评估函数(含外围电路参数)
    if _use_external:
        _ext_param_space = _external_problem[0]
        _ext_eval_fn = _external_problem[1]
        _total_dim = int(_ext_param_space.bounds.shape[1])

        variables_range = [
            (float(_ext_param_space.bounds[0, i]), float(_ext_param_space.bounds[1, i]))
            for i in range(_total_dim)
        ]
        variables_type = ['float'] * _total_dim
        default_features = [
            (float(_ext_param_space.bounds[0, i]) + float(_ext_param_space.bounds[1, i])) / 2.0
            for i in range(_total_dim)
        ]

        _ext_results_cache = {}

        def _eval_ext_full(*args):
            x = list(args)
            key = tuple(round(v, 10) for v in x)
            if key in _ext_results_cache:
                return _ext_results_cache[key]
            objectives_ret, constraints_ret, result_ret, success_ret = _ext_eval_fn(x)
            if success_ret and result_ret:
                _min_snm = result_ret.get('min_snm', 0.0)
                _max_power = result_ret.get('max_power', 1e-3)
                _area = result_ret.get('area', 0.0)
                _max_delay = max(result_ret.get('read_delay', 0), result_ret.get('write_delay', 0))
                objs = [-_min_snm, _max_power, _area, _max_delay]
                _violation = constraint_violation(constraints_ret)
            else:
                objs = [0.0, 10.0, 5e-6, 5e-8]
                _violation = float('inf')
            tracker.offer(_ext_param_space.convert_params(torch.tensor(x, dtype=torch.float32)),
                          constraints_ret, result_ret, success_ret)
            _ext_results_cache[key] = (objs, result_ret, success_ret, _violation)
            return _ext_results_cache[key]

        _ext_obj_cache = {'key': None, 'objs': None}

        def _eval_ext_objs(*args):
            x = list(args)
            key = tuple(round(v, 10) for v in x)
            if _ext_obj_cache['key'] == key:
                return _ext_obj_cache['objs']
            objs = _eval_ext_full(*args)[0]
            _ext_obj_cache['key'] = key
            _ext_obj_cache['objs'] = objs
            return objs

        f1_snm = lambda *a: _eval_ext_objs(*a)[0]
        f2_power = lambda *a: _eval_ext_objs(*a)[1]
        f3_area = lambda *a: _eval_ext_objs(*a)[2]
        f4_delay = lambda *a: _eval_ext_objs(*a)[3]
        violation_of = lambda *a: _eval_ext_full(*a)[3]

        print(f"\n使用外部参数空间（包含外围电路优化），维度: {_total_dim}")

    nsgaii_problem = Problem(
        objectives=[f1_snm, f2_power, f3_area, f4_delay],
        num_of_variables=len(variables_range),
        variables_range=variables_range,
        variables_type=variables_type,
        expand=True,
        same_range=False,
        default_features=default_features,
        violation=violation_of,
    )
    
    evolution = Evolution(
        problem=nsgaii_problem,
        num_of_generations=num_of_generations,
        num_of_individuals=num_of_individuals
    )
    
    print(f"\n开始 NSGA-II 优化...")
    pareto_front = evolution.evolve()
    
    # Save results
    output_dir = experiment_dir
    # output_dir = Path(current_dir) / 'experiment' / 'NSGA-II'
    # output_dir.mkdir(parents=True, exist_ok=True)
    
    pareto_solutions = []
    import torch
    
    # pareto_front 是 Individual 对象列表
    for idx, ind in enumerate(pareto_front):
        state = ind.features

        if _use_external:
            # 外部参数空间: state 为全维向量
            params = _ext_param_space.convert_params(torch.tensor(state, dtype=torch.float32))
            rows = params.get('rows', 0)
            cols = params.get('cols', 0)
            num_arrays = arch_space.total_bits // (rows * cols) if rows and cols and rows * cols > 0 else 0
            _, result, _, _violation = _eval_ext_full(*state)
        else:
            # 内部9维: PD/PG 模型独立解码
            row_idx = int(state[0])
            col_idx = int(state[1])
            rows = arch_space.row_choices[row_idx]
            cols = arch_space.column_choices[col_idx]
            num_arrays = arch_space.total_bits // (rows * cols)
            x_tensor = torch.tensor([state[2], state[3], state[4], state[5], state[6], state[7], state[8]], dtype=torch.float32)
            params = param_space.convert_params(x_tensor, categorical_indices=True)
            _, _, result, _ = evaluate_cached(*state)
            _violation = violation_of(*state)
        
        min_snm = result.get('min_snm', 0) if result else 0
        max_power = result.get('max_power', 0) if result else 0
        area = result.get('area', 0) if result else 0
        max_delay = result.get('max_delay', 0) if result else 0
        
        sol_dict = {
            'solution_id': idx + 1,
            'rows': rows,
            'cols': cols,
            'num_arrays': num_arrays,
            'pg_width': params.get("pg_width"),
            'pd_width': params.get("pd_width"),
            'pu_width': params.get("pu_width"),
            'length': params.get("length"),
            'pd_model_name': params.get("pd_model_name"),
            'pg_model_name': params.get("pg_model_name"),
            'nmos_model_name': params.get("nmos_model_name"),
            'pmos_model_name': params.get("pmos_model_name"),
            'min_snm': min_snm,
            'max_power': max_power,
            'area': area,
            'max_delay': max_delay,
            'constraint_violation': _violation,
            'feasible': _violation == 0.0,
        }
        # 添加外围电路参数
        for pk in PERIPHERAL_ALL_KEYS:
            sol_dict[pk] = params.get(pk, _peripheral_defaults.get(pk, ""))
        pareto_solutions.append(sol_dict)
        
    csv_path = output_dir / f"pareto_solutions_{timestamp}.csv"
    fieldnames = [
        "solution_id", "rows", "cols", "num_arrays",
        "pg_width", "pd_width", "pu_width", "length",
        "pd_model_name", "pg_model_name", "nmos_model_name", "pmos_model_name",
    ] + list(PERIPHERAL_ALL_KEYS) + [
        "min_snm", "max_power", "area", "max_delay", "constraint_violation", "feasible",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in pareto_solutions:
            writer.writerow(rec)
            
    print(f"NSGA-II pareto CSV saved to: {csv_path}")
    
    # Feasible-first best over every evaluation (the Pareto front above is
    # constrained, so it holds only feasible designs whenever one exists).
    print(f"NSGA-II: {tracker.summary()}")
    best = tracker.as_result(len(eval_cache) if not _use_external else len(_ext_results_cache))
    best.update({
        'algorithm': 'NSGA-II',
        'is_multiobjective': True,
        'pareto_solutions': pareto_solutions,
        'num_solutions': len(pareto_solutions),
        'generations': num_of_generations,
        'population': num_of_individuals,
    })
    return best

if __name__ == "__main__":
    import argparse
    SEED = 1
    seed_set(seed=SEED)
    parser = argparse.ArgumentParser(description='NSGA-II多目标优化')
    parser.add_argument('--max_iter', type=int, default=800, help='circuit evaluation budget')
    parser.add_argument('--circuit_mode', type=int, default=1, choices=[1, 2])
    args = parser.parse_args()
    main(max_iter=args.max_iter, circuit_mode=args.circuit_mode)
