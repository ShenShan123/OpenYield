"""
SRAM Circuit Optimization using Constrained Bayesian Optimization
使用约束贝叶斯优化的SRAM电路优化

This file implements a three-objective constrained Bayesian optimization algorithm
for SRAM parameter optimization.
该文件实现了用于SRAM参数优化的三目标约束贝叶斯优化算法。
"""

import os
import time
import numpy as np
import pandas as pd
import torch
from botorch.models import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.fit import fit_gpytorch_model
from botorch.acquisition import ConstrainedExpectedImprovement
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
import matplotlib.pyplot as plt
from matplotlib import ticker
import random
import warnings
import csv

# Import test_sram_array function
# 导入test_sram_array函数
import sys
from pathlib import Path

# Get current file directory
# 获取当前文件目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# Add project root directory to Python path
# 将项目根目录添加到Python路径
project_root = os.path.dirname(current_dir)  # Assume exp_code is directly under project root
sys.path.append(project_root)

# Import utilities from exp_utils
# 从exp_utils导入工具函数
from size_optimization.exp_utils import (
    seed_set, create_directories, evaluate_sram, ModifiedSRAMParameterSpace,
    CompositeSRAMParameterSpace,
    plot_merit_history,
    plot_pareto_frontier, get_default_normalized_vector,
    get_composite_initial_params, BestTracker,
)

warnings.filterwarnings('ignore')

# Set environment variables
# 设置环境变量
os.environ['PATH'] = os.path.join(os.path.dirname(sys.executable), 'Library', 'bin') + os.pathsep + os.environ['PATH']


# Define parameter space
# 定义参数空间
class SRAMParameterSpace:
    def __init__(self, config_path="config_sram.yaml"):  # 添加config_path参数
        """
        Initialize SRAM parameter space
        初始化SRAM参数空间
        """
        # 使用复合参数空间（bitcell + 外围电路）
        try:
            self._modified_space = CompositeSRAMParameterSpace(config_path)
            self.bounds = self._modified_space.bounds
        except Exception:
            # 如果配置加载失败，使用原始默认值
            print("Warning: Config loading failed, using default parameters")
            self._modified_space = None
            lower_bounds = [0, 0, 0, 0, 0, 0]
            upper_bounds = [1, 1, 1, 1, 1, 1]
            self.bounds = torch.tensor([lower_bounds, upper_bounds], dtype=torch.float)

    def convert_params(self, x):
        """
        Convert normalized parameters [0,1] to actual parameter values
        将归一化参数[0,1]转换为实际参数值
        """
        if self._modified_space is not None:
            return self._modified_space.convert_params(x)

        # Fallback: should not reach here in normal operation
        raise RuntimeError("CompositeSRAMParameterSpace not initialized")

    def print_params(self, params):
        """
        Print parameter information
        打印参数信息
        """
        if self._modified_space is not None:
            return self._modified_space.print_params(params)

        print("Parameters / 参数:")
        for key, value in params.items():
            print(f"  {key}: {value}")


# Constrained optimizer
# 约束优化器
def _signed_slacks(result, constraints):
    """Signed relative delay slacks (<= 0 when a limit is met).

    The evaluators publish them as ``result['delay_slack']``; the clipped
    ``constraints`` are the fallback for backends that do not.
    """
    slack = result.get('delay_slack') if result else None
    if slack is not None and len(slack) == len(constraints):
        return [float(v) for v in slack]
    return [float(c) for c in constraints]


def _default_x(parameter_space, dim):
    """Normalized vector of the YAML default design, or None when unavailable."""
    space = getattr(parameter_space, '_modified_space', None) or parameter_space
    try:
        if hasattr(space, 'get_default_normalized_vector'):
            vec = space.get_default_normalized_vector()
        else:
            vec = get_default_normalized_vector(space)
    except Exception:
        return None
    if not vec or len(vec) != dim:
        return None
    return torch.tensor(vec, dtype=torch.float32).clamp(0.0, 1.0)


class ConstrainedBayesianOptimizer:
    """Constrained EI over the raw merit with GP models of the signed delay slacks."""

    def __init__(self, parameter_space, num_objectives=4, num_constraints=2, initial_result=None, initial_params=None,
                 min_train=30):
        """
        Initialize constrained Bayesian optimizer
        初始化约束贝叶斯优化器
        """
        self.parameter_space = parameter_space
        self.bounds = parameter_space.bounds
        self.dim = self.bounds.shape[1]
        self.num_objectives = num_objectives
        self.num_constraints = num_constraints
        # Successful observations needed before the GP-based acquisition starts
        self.min_train = int(min_train)

        # GP training data: merit (maximized) and signed slacks (feasible when <= 0)
        # 训练数据
        self.train_x = torch.zeros((0, self.dim))
        self.train_merit = torch.zeros((0, 1))
        self.train_slack = torch.zeros((0, self.num_constraints))

        # Record all evaluation results
        # 记录所有评估结果
        self.all_x = []
        self.all_objectives = []
        self.all_constraints = []
        self.all_results = []
        self.all_success = []
        self.all_merit = []

        self.initial_merit = initial_result.get('merit') if initial_result else None

        # Feasible-first incumbent
        # 可行优先的最佳结果
        self.tracker = BestTracker()

        # Initialize history data
        # 初始化历史数据
        self.iteration_history = []
        self.best_history = []

    @property
    def best_merit(self):
        return self.tracker.merit

    @property
    def best_params(self):
        return self.tracker.params

    @property
    def best_result(self):
        return self.tracker.result

    def suggest(self, n_suggestions=1):
        """
        Generate next batch of points to evaluate
        生成下一批要评估的点
        """
        if len(self.train_x) < max(2, self.min_train):
            print(f"Training set size: {len(self.train_x)}, using quasi-random sequence")
            print(f"训练集大小: {len(self.train_x)}, 使用准随机序列")
            soboleng = torch.quasirandom.SobolEngine(dimension=self.dim, scramble=True,
                                                     seed=int(torch.randint(0, 2**31 - 1, (1,)).item()))
            points = soboleng.draw(n_suggestions)
            if torch.allclose(points, torch.zeros_like(points), atol=1e-3):
                points = torch.rand(n_suggestions, self.dim)
            return points

        try:
            X = self.train_x.double()
            Y = torch.cat([self.train_merit, self.train_slack], dim=1).double()
            models = [SingleTaskGP(X, Y[:, i:i + 1], outcome_transform=Standardize(m=1)) for i in range(Y.shape[1])]
            model = ModelListGP(*models)
            mll = SumMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_model(mll)

            feasible = (self.train_slack <= 0).all(dim=1)
            if bool(feasible.any()):
                best_f = float(self.train_merit[feasible].max())
            else:
                # No feasible design yet: CEI reduces to (EI over the worst merit) x P(feasible)
                best_f = float(self.train_merit.min())
            acq_func = ConstrainedExpectedImprovement(
                model=model,
                best_f=best_f,
                objective_index=0,
                constraints={i + 1: (None, 0.0) for i in range(self.num_constraints)},
                maximize=True,
            )
            bounds = torch.stack([torch.zeros(self.dim), torch.ones(self.dim)]).double()
            candidate, acq_value = optimize_acqf(acq_func, bounds=bounds, q=1, num_restarts=10, raw_samples=512)
            print(f"Acquisition value (CEI): {acq_value.item():.6e}, best feasible merit: {best_f:.6f}")
            print(f"获取函数值 (CEI): {acq_value.item():.6e}")
            return candidate.float().clamp(0.0, 1.0)

        except Exception as e:
            print(f"BO suggestion failed: {e}, using random generation")
            print(f"BO建议失败: {e}, 使用随机生成")
            return torch.rand(n_suggestions, self.dim)

    def observe(self, x, objectives, constraints, result, success, iteration, opt_type="BO", params=None):
        """
        Record observation results and update model
        记录观察结果并更新模型

        ``params`` defaults to the conversion of ``x``; pass it when the design
        was evaluated from explicit parameters (the YAML baseline).
        """
        self.all_x.append(x)
        self.all_objectives.append(objectives)
        self.all_constraints.append(constraints)
        self.all_results.append(result)
        self.all_success.append(success)

        x_tensor = None if x is None else torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        if params is None:
            params = self.parameter_space.convert_params(x_tensor)
        self.tracker.offer(params, constraints, result, success,
                           x=None if x_tensor is None else x_tensor.numpy())

        if success and result and x_tensor is not None:
            merit = float(result['merit'])
            slacks = _signed_slacks(result, constraints)
            if np.isfinite(merit) and np.all(np.isfinite(slacks)):
                self.all_merit.append(merit)
                self.train_x = torch.cat([self.train_x, x_tensor.unsqueeze(0)])
                self.train_merit = torch.cat([self.train_merit, torch.tensor([[merit]], dtype=torch.float32)])
                self.train_slack = torch.cat([self.train_slack, torch.tensor([slacks], dtype=torch.float32)])

        self.best_history.append(self.tracker.merit)


# Random search phase
# 随机搜索阶段
def random_search(parameter_space, eval_fn=evaluate_sram, num_iterations=20, optimizer=None):
    """
    Random search phase
    随机搜索阶段

    Pass ``optimizer`` to continue from one already seeded with the baseline.
    """
    print(f"===== Starting {num_iterations} rounds of random search (RS) =====")
    print(f"===== 开始 {num_iterations} 轮随机搜索 (RS) =====")

    # Initialize optimizer
    # 初始化优化器
    if optimizer is None:
        optimizer = ConstrainedBayesianOptimizer(parameter_space)

    for i in range(num_iterations):
        print(f"\n===== RS iteration {i + 1}/{num_iterations} =====")
        print(f"\n===== RS迭代 {i + 1}/{num_iterations} =====")

        # Generate random point (the baseline was evaluated by the caller)
        # 生成随机点
        x = torch.rand(optimizer.dim)

        # Map parameters to actual values
        # 将参数映射到实际值
        params = parameter_space.convert_params(x)
        parameter_space.print_params(params)

        # Evaluate parameter performance
        # 评估参数性能
        start_time = time.time()
        objectives, constraints, result, success = eval_fn(params)
        end_time = time.time()
        print(f"Evaluation time: {end_time - start_time:.2f} seconds")
        print(f"评估用时: {end_time - start_time:.2f} 秒")

        if success:
            print("Simulation successful! Results:")
            print("仿真成功！结果:")
            print(f"Min SNM = {-objectives[0]:.6f}")
            print(f"Max power = {objectives[1]:.6e}")
            print(f"Area = {objectives[2]*1e12:.2f} µm²")
            print(f"Delay = {objectives[3]:.6e} s")
            print(f"Constraints: {['satisfied' if c <= 0 else 'violated' for c in constraints]}")
            print(f"约束: {['满足' if c <= 0 else '违反' for c in constraints]}")
            if result:
                print(f"Merit = {result['merit']:.6e}")
        else:
            print("Simulation failed, penalty values assigned")
            print("仿真失败，分配惩罚值")

        # Observe results
        # 观察结果
        optimizer.observe(x, objectives, constraints, result, success, i, "RS")

    print("\n===== Random search completed =====")
    print("\n===== 随机搜索完成 =====")
    return optimizer


# Bayesian optimization phase
# 贝叶斯优化阶段
def bayesian_optimization(optimizer, parameter_space, eval_fn=evaluate_sram, num_iterations=380, iteration_offset=20):
    """
    Bayesian optimization phase
    贝叶斯优化阶段
    """
    print(f"===== Starting {num_iterations} rounds of Bayesian optimization (BO) =====")
    print(f"===== 开始 {num_iterations} 轮贝叶斯优化 (BO) =====")

    # Track repeated suggestions
    # 跟踪重复建议
    recent_suggestions = []
    # 增强：加长重复建议历史与降低重复容忍度
    max_history = 20
    repeat_count = 0
    max_repeat_allowed = 2

    for i in range(num_iterations):
        print(f"\n===== BO iteration {i + 1}/{num_iterations} =====")
        print(f"\n===== BO迭代 {i + 1}/{num_iterations} =====")

        # Get next evaluation point
        # 获取下一个评估点
        next_x = optimizer.suggest()[0]

        # Check if too similar to recent suggestions
        # 检查是否与最近的建议太相似
        is_repeat = False
        for prev_x in recent_suggestions:
            # 增强：更严格的重复检测阈值
            if torch.norm(next_x - prev_x) < 0.03:  # If Euclidean distance is very small
                repeat_count += 1
                is_repeat = True
                print(f"Warning: Current suggestion very similar to previous suggestions (repeat count: {repeat_count})")
                print(f"警告：当前建议与之前的建议非常相似（重复次数：{repeat_count}）")
                break

        # If too many repeats, force random exploration
        # 如果重复太多次，强制随机探索
        if is_repeat and repeat_count >= max_repeat_allowed:
            print(f"Consecutive repeats {repeat_count} times, switching to random exploration mode...")
            print(f"连续重复 {repeat_count} 次，切换到随机探索模式...")
            next_x = torch.rand(optimizer.dim)
            repeat_count = 0
        elif not is_repeat:
            repeat_count = 0

        # Update suggestion history
        # 更新建议历史
        recent_suggestions.append(next_x)
        if len(recent_suggestions) > max_history:
            recent_suggestions.pop(0)  # Remove oldest record

        # Map parameters to actual values
        # 将参数映射到实际值
        params = parameter_space.convert_params(next_x)
        parameter_space.print_params(params)

        # Evaluate parameter performance
        # 评估参数性能
        start_time = time.time()
        objectives, constraints, result, success = eval_fn(params)
        end_time = time.time()
        print(f"Evaluation time: {end_time - start_time:.2f} seconds")
        print(f"评估用时: {end_time - start_time:.2f} 秒")

        if success:
            print("Simulation successful! Results:")
            print("仿真成功！结果:")
            print(f"Min SNM = {-objectives[0]:.6f}")
            print(f"Max power = {objectives[1]:.6e}")
            print(f"Area = {objectives[2]*1e12:.2f} µm²")
            print(f"Delay = {objectives[3]:.6e} s")
            print(f"Constraints: {['satisfied' if c <= 0 else 'violated' for c in constraints]}")
            print(f"约束: {['满足' if c <= 0 else '违反' for c in constraints]}")
            if result:
                print(f"Merit = {result['merit']:.6e}")
        else:
            print("Simulation failed, penalty values assigned")
            print("仿真失败，分配惩罚值")

        # Observe results (index after RS iterations end)
        # 观察结果（RS迭代结束后的索引）
        iteration = i + iteration_offset  # RS阶段后的索引偏移
        optimizer.observe(next_x, objectives, constraints, result, success, iteration, "BO")

    print("\n===== Bayesian optimization completed =====")
    print("\n===== 贝叶斯优化完成 =====")
    return optimizer


# Main function
# 主函数
def main(config_path="config_sram.yaml", problem=None, max_iter=400):  # 统一接口：接受 problem 与 max_iter
    """
    Main function to run CBO optimization
    运行CBO优化的主函数
    """
    print("===== SRAM optimization using CBO =====")
    print("===== 使用CBO的SRAM优化 =====")

    # Create directories
    # 创建目录
    create_directories()

    # Resolve parameter space and evaluation backend
    # 解析参数空间与评估后端
    if problem is not None:
        try:
            parameter_space, eval_fn, _ = problem
        except Exception:
            parameter_space = SRAMParameterSpace(config_path)
            eval_fn = evaluate_sram
    else:
        parameter_space = SRAMParameterSpace(config_path)
        eval_fn = evaluate_sram

    # Define initial parameters (bitcell + peripheral circuits from YAML)
    # 定义初始参数（从YAML获取bitcell + 外围电路参数）
    initial_params = get_composite_initial_params()

    print("Running initial point simulation to get baseline performance...")
    print("运行初始点仿真以获得基准性能...")

    # Evaluate initial parameters using selected backend
    # 使用选定评估后端评估初始参数
    objectives, constraints, initial_result, success = eval_fn(initial_params)

    if not success:
        print("Warning: Initial point simulation failed; continuing without a baseline")
        print("警告：初始点仿真失败，无基准继续")
    else:
        print(f"Initial point simulation successful!")
        print(f"初始点仿真成功！")
        print(f"SNM: Hold={initial_result['hold_snm']:.4f}, Read={initial_result['read_snm']:.4f}, Write={initial_result['write_snm']:.4f}")
        print(f"Delay: Read={initial_result['read_delay']*1e12:.2f}ps, Write={initial_result['write_delay']*1e12:.2f}ps")
        print(f"Power: Read={initial_result['read_power']:.2e}W, Write={initial_result['write_power']:.2e}W")

    # Split the exact budget: small RS + remaining BO (the baseline is extra)
    # 划分迭代：少量随机搜索 + 其余贝叶斯优化
    max_iter = int(max_iter)
    rs_iters = min(max(1, max_iter // 2), max(10, min(50, int(max_iter * 0.10))))
    bo_iters = max_iter - rs_iters

    optimizer = ConstrainedBayesianOptimizer(parameter_space, min_train=min(30, rs_iters))
    optimizer.observe(_default_x(parameter_space, optimizer.dim), objectives, constraints, initial_result, success,
                      0, "INIT", params=initial_params)

    # Run random search phase
    # 运行随机搜索阶段
    optimizer = random_search(parameter_space, eval_fn=eval_fn, num_iterations=rs_iters, optimizer=optimizer)

    # Run Bayesian optimization phase
    # 运行贝叶斯优化阶段
    optimizer = bayesian_optimization(optimizer, parameter_space, eval_fn=eval_fn, num_iterations=bo_iters, iteration_offset=rs_iters)

    # Output best results
    # 输出最佳结果
    print("\n===== CBO Optimization Best Results =====")
    print("\n===== CBO优化最佳结果 =====")
    print(optimizer.tracker.summary())
    if optimizer.tracker.params is not None:
        print(f"Best Merit: {optimizer.best_merit:.6e}")
        print("Best parameters:")
        print("最佳参数:")
        parameter_space.print_params(optimizer.best_params)
        if optimizer.best_result:
            print(f"Min SNM: {optimizer.best_result['min_snm']:.6f}")
            print(f"Max power: {optimizer.best_result['max_power']:.6e}")
            print(f"Area: {optimizer.best_result['area']*1e12:.2f} µm²")
            print(f"最小SNM: {optimizer.best_result['min_snm']:.6f}")
            print(f"最大功耗: {optimizer.best_result['max_power']:.6e}")
            print(f"面积: {optimizer.best_result['area']*1e12:.2f} µm²")

        # Return result
        # 返回结果
        return optimizer.tracker.as_result(rs_iters + bo_iters)
    else:
        print("No valid solution found")
        print("未找到有效解")
        return {
            'params': None,
            'merit': None,
            'result': None,
            'iteration': -1
        }


if __name__ == "__main__":
    # Set random seed for reproducibility
    # 设置随机种子以确保可重现性
    SEED = 1
    seed_set(seed=SEED)
    main()
