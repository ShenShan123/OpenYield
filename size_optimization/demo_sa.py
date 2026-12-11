"""
SRAM Circuit Optimization using Simulated Annealing Algorithm
使用模拟退火算法的SRAM电路优化

This file implements a Simulated Annealing optimization algorithm for SRAM parameter optimization.
该文件实现了用于SRAM参数优化的模拟退火优化算法。
"""

import os
import time
import numpy as np
import torch
import random
import warnings
from pathlib import Path
import traceback

warnings.filterwarnings("ignore")

# Import path handling
# 导入路径处理
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# Import utilities from exp_utils
# 从exp_utils导入工具函数
from size_optimization.exp_utils import (
    seed_set, create_directories, evaluate_sram, ModifiedSRAMParameterSpace, CompositeSRAMParameterSpace,
    plot_merit_history, plot_pareto_frontier, get_composite_initial_params, BestTracker, search_merit,
)


# SA optimizer class
# SA优化器类
class SAOptimizer:
    """Simulated annealing on the normalized space.

    The search maximizes the delay-penalized merit (``search_merit``); the
    returned design is the feasible-first incumbent over every evaluation.
    """

    def __init__(self, parameter_space, num_objectives=4, num_constraints=2, initial_result=None, initial_params=None, evaluate_backend=None):
        """
        Initialize SA optimizer
        初始化SA优化器
        """
        self.parameter_space = parameter_space
        self.bounds = parameter_space.bounds
        self.dim = self.bounds.shape[1]
        self.num_objectives = num_objectives
        self.num_constraints = num_constraints
        # Optional external evaluation function (e.g., Stage 2)
        # 可选的外部评估函数（例如第二阶段评估）
        self.evaluate_backend = evaluate_backend

        # Record all evaluation results
        # 记录所有评估结果
        self.all_x = []
        self.all_objectives = []
        self.all_constraints = []
        self.all_results = []
        self.all_success = []
        self.pareto_front = []
        self.all_merit = []
        self.tracker = BestTracker()
        self.evaluations = 0

        # Initialize history data
        # 初始化历史数据
        self.iteration_history = []  # Record evaluation results for each iteration
        self.best_history = []  # Record best Merit for each iteration

    @property
    def best_merit(self):
        return self.tracker.merit

    @property
    def best_result(self):
        return self.tracker.result

    @property
    def best_x(self):
        return self.tracker.x

    def _evaluate_x(self, x, iteration, source):
        """Evaluate one normalized point, record it, and return its search merit."""
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        params = self.parameter_space.convert_params(torch.tensor(x, dtype=torch.float32))
        self.parameter_space.print_params(params)
        eval_func = self.evaluate_backend if self.evaluate_backend is not None else evaluate_sram
        start_time = time.time()
        objectives, constraints, result, success = eval_func(params)
        print(f"Evaluation time: {time.time() - start_time:.2f} seconds")
        print(f"评估用时: {time.time() - start_time:.2f} 秒")
        self.evaluations += 1
        self.observe(x, objectives, constraints, result, success, iteration, source, params=params)
        value = search_merit(success, result, constraints)
        if success and result:
            print(f"Merit: {result['merit']:.6e}, constraints: {constraints}, search merit: {value:.6e}")
        else:
            print("Simulation failed!")
            print("仿真失败！")
        return x, value

    def evaluate(self, x):
        """
        Evaluate single parameter setting for SA optimization; return the value to minimize.
        评估SA优化的单个参数设置；返回待最小化的值
        """
        _, value = self._evaluate_x(x, self.evaluations, "SA_eval")
        return -value

    def run_optimization(self, max_iter=10, T_max=1000, T_min=1e-7):
        """
        Run SA with exactly ``max_iter`` evaluations.
        运行SA优化，共进行 max_iter 次仿真

        ``T_max`` and ``T_min`` are in merit (log10 FoM) units; the
        temperature decays geometrically from ``T_max`` to ``T_min`` over the
        evaluations left after the initial-point search.
        """
        print(f"===== Starting SA optimization, maximum simulations: {max_iter} =====")
        print(f"===== 开始SA优化，最大仿真次数: {max_iter} =====")

        lb = np.zeros(self.dim)
        ub = np.ones(self.dim)

        # Initial-point search: at most 10 random points, 10% of the budget.
        # 初始点搜索：最多10个随机点，占预算的10%
        n_init = min(10, max_iter // 10)
        current_x, current_value = None, float("-inf")
        for i in range(n_init):
            print(f"Evaluating initial point {i + 1}/{n_init}:")
            print(f"评估初始点 {i + 1}/{n_init}:")
            x, value = self._evaluate_x(np.random.uniform(lb, ub), i, "SA_init")
            if value > current_value:
                current_x, current_value = x.copy(), value
        if current_x is None:
            current_x = np.random.uniform(lb, ub)
            print("No valid initial point found, using random initial point")
            print("未找到有效初始点，使用随机初始点")

        sim_counter = n_init
        steps = max(1, max_iter - sim_counter)
        alpha = (T_min / T_max) ** (1.0 / steps) if T_max > 0 and T_min > 0 else 1.0
        T = T_max
        no_improve_count = 0

        # Main loop - each simulation counts as one iteration
        # 主循环 - 每次仿真计为一次迭代
        while sim_counter < max_iter:
            print(f"\n===== SA simulation {sim_counter + 1}/{max_iter} =====")
            print(f"Current temperature: {T:.6e}, No improvement count: {no_improve_count}")
            print(f"\n===== SA仿真 {sim_counter + 1}/{max_iter} =====")

            # Higher temperature means a larger perturbation
            # 温度越高扰动越大
            new_x = np.clip(current_x + np.random.normal(0, max(0.1, T / T_max), size=self.dim), lb, ub)
            new_x, new_value = self._evaluate_x(new_x, sim_counter, "SA")
            sim_counter += 1

            # Metropolis criterion against the current state
            # 相对当前解的Metropolis准则
            if new_value > current_value:
                accepted, prob = True, 1.0
            else:
                prob = np.exp((new_value - current_value) / T) if T > 0 else 0.0
                accepted = np.random.random() < prob
            if accepted:
                no_improve_count = 0 if new_value > current_value else no_improve_count + 1
                current_x, current_value = new_x.copy(), new_value
                print(f"Accepted (p={prob:.4f}): search merit {new_value:.6e}")
            else:
                no_improve_count += 1
                print(f"Rejected (p={prob:.4f}): search merit {new_value:.6e}")

            T = max(T * alpha, T_min)

            # Restart mechanism: if no improvement for long time, restart from a random point
            # 重启机制：长时间无改进时从随机点重启
            if no_improve_count >= 50:
                print("No improvement for long time, restarting search...")
                print("长时间无改进，重启搜索...")
                current_x, current_value = np.random.uniform(lb, ub), float("-inf")
                no_improve_count = 0

        print("\n===== SA optimization completed =====")
        print("\n===== SA优化完成 =====")
        print(self.tracker.summary())
        return self.tracker.as_result(max_iter)

    def observe(self, x, objectives, constraints, result, success, iteration, opt_type="SA", params=None):
        """
        Record observation results
        记录观察结果
        """
        self.all_x.append(x)
        self.all_objectives.append(objectives)
        self.all_constraints.append(constraints)
        self.all_results.append(result)
        self.all_success.append(success)
        if params is None:
            params = self.parameter_space.convert_params(torch.tensor(x, dtype=torch.float32))
        self.tracker.offer(params, constraints, result, success, x=x)
        if success and result:
            self.all_merit.append(result["merit"])
        self.best_history.append(self.best_merit)


# Main function
# 主函数
def main(config_path="config_sram.yaml", problem=None, max_iter=None):
    """
    Main function to run SA optimization
    运行SA优化的主函数
    """
    print("===== SRAM optimization using SA =====")
    print("===== 使用SA的SRAM优化 =====")

    # Create directories
    # 创建目录
    create_directories()

    # Create parameter space
    # 创建参数空间
    if problem is not None and isinstance(problem, (tuple, list)) and len(problem) >= 2:
        parameter_space = problem[0]
        external_eval_fn = problem[1]
    else:
        parameter_space = CompositeSRAMParameterSpace(config_path)  # 支持配置文件
        external_eval_fn = None

    # Evaluate the YAML design once; it competes for the incumbent
    # 评估一次YAML初始设计，并参与最优解比较
    initial_params = get_composite_initial_params()
    print("Running initial point simulation to get baseline performance...")
    print("运行初始点仿真以获得基准性能...")
    eval_func = external_eval_fn if external_eval_fn is not None else evaluate_sram
    objectives, constraints, initial_result, success = eval_func(initial_params)
    if success and initial_result:
        print(f"Initial point simulation successful! Merit = {initial_result['merit']:.6e}, constraints: {constraints}")
        print("初始点仿真成功！")
    else:
        print("Warning: Initial point simulation failed")
        print("警告：初始点仿真失败")

    optimizer = SAOptimizer(parameter_space, evaluate_backend=external_eval_fn)
    optimizer.tracker.offer(initial_params, constraints, initial_result, success)

    # Run SA optimization; temperatures are in merit (log10 FoM) units
    # 运行SA优化；温度以Merit（log10 FoM）为单位
    _max_iter = max_iter if isinstance(max_iter, int) and max_iter > 0 else 5
    best_result = optimizer.run_optimization(max_iter=_max_iter, T_max=1.0, T_min=1e-3)

    # Output best results
    # 输出最佳结果
    print("\n===== SA Optimization Best Results =====")
    print("\n===== SA优化最佳结果 =====")
    if best_result["params"] is not None:
        print(f"Best Merit: {best_result['merit']:.6e} ({'feasible' if best_result['feasible'] else 'INFEASIBLE'})")
        print(f"Iteration count: {best_result['iteration']}")
        print("Best parameters:")
        print("最佳参数:")
        parameter_space.print_params(best_result["params"])
        if best_result["result"]:
            print(f"Min SNM: {best_result['result']['min_snm']:.6f}")
            print(f"Max power: {best_result['result']['max_power']:.6e}")
            print(f"Area: {best_result['result']['area']*1e12:.2f} µm²")
            print(f"最小SNM: {best_result['result']['min_snm']:.6f}")
            print(f"最大功耗: {best_result['result']['max_power']:.6e}")
            print(f"面积: {best_result['result']['area']*1e12:.2f} µm²")
    else:
        print("No valid solution found")
        print("未找到有效解")

    return best_result  # 返回结果供总控文件使用


if __name__ == "__main__":
    # Set random seed for reproducibility
    # 设置随机种子以确保可重现性
    SEED = 1
    seed_set(seed=SEED)
    main()
