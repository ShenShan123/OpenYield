"""
SRAM Circuit Optimization using PSO Algorithm
使用PSO算法的SRAM电路优化

This file implements a Particle Swarm Optimization algorithm for SRAM parameter optimization.
该文件实现了用于SRAM参数优化的粒子群优化算法。
"""

import os
import time
import numpy as np
import torch
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# Import path handling
# 导入路径处理
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# Import utilities from exp_utils
# 从exp_utils导入工具函数
from size_optimization.exp_utils import (
    seed_set, create_directories, evaluate_sram, ModifiedSRAMParameterSpace,
    CompositeSRAMParameterSpace,
    plot_merit_history,
    plot_pareto_frontier, get_default_normalized_vector,
    get_composite_initial_params, BestTracker, search_merit,
)


# PSO optimizer class
# PSO优化器类
class PSOOptimizer:
    def __init__(self, parameter_space, num_objectives=4, num_constraints=2, initial_result=None, initial_params=None, evaluate_backend=None):
        """
        Initialize PSO optimizer
        初始化PSO优化器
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

        # Initialize Merit tracking
        # 初始化Merit跟踪
        self.all_merit = []

        # Feasible-first incumbent over every evaluation
        # 所有评估中的可行解优先最优解
        self.tracker = BestTracker()

        # Initialize history data
        # 初始化历史数据
        self.iteration_history = []  # Record evaluation results for each iteration
        self.best_history = []  # Record best Merit for each iteration

    def evaluate(self, x):
        """
        Evaluate single parameter setting for PSO optimization
        评估PSO优化的单个参数设置
        """
        # Ensure x is numpy array type
        # 确保x是numpy数组类型
        x = np.array(x) if not isinstance(x, np.ndarray) else x

        # Convert to torch.Tensor
        # 转换为torch.Tensor
        x_tensor = torch.tensor(x, dtype=torch.float64)

        # Convert parameters
        # 转换参数
        params = self.parameter_space.convert_params(x_tensor)

        # Evaluate SRAM performance
        # 评估SRAM性能
        eval_func = self.evaluate_backend if self.evaluate_backend is not None else evaluate_sram
        objectives, constraints, result, success = eval_func(params)

        # Calculate optimization objective: Merit = log10(min_snm / (max_power * (area**0.5)))
        # 计算优化目标：Merit = log10(min_snm / (max_power * (area**0.5)))
        self.tracker.offer(params, constraints, result, success, x=x)
        # PSO minimizes the negated delay-penalized merit
        # PSO最小化带延迟约束惩罚的负Merit
        return -search_merit(success, result, constraints)

    def run_optimization(self, max_iter=100, population_size=30):
        """
        Run PSO optimization
        运行PSO优化
        """
        print(f"===== Starting PSO optimization, maximum simulations: {max_iter} =====")
        print(f"===== 开始PSO优化，最大仿真次数: {max_iter} =====")

        # Parameter ranges
        # 参数范围
        lb = np.zeros(self.dim)
        ub = np.ones(self.dim)

        # PSO parameters
        # PSO参数
        w = 0.7
        c1 = 1.4
        c2 = 1.4
        jitter_std = 0.02
        reinit_prob = 0.03

        # Initialize particle swarm
        # 初始化粒子群
        particles = np.random.uniform(lb, ub, (population_size, self.dim))
        velocities = np.random.uniform(-0.5, 0.5, (population_size, self.dim))
        default_x = get_default_normalized_vector(self.parameter_space)
        if len(default_x) != self.dim:
            raise ValueError(
                f"PSOOptimizer expected {self.dim}-dim default vector, got {len(default_x)}"
            )
        particles[0, :] = np.asarray(default_x, dtype=float)

        # Initialize fitness
        # 初始化适应度
        p_best = particles.copy()
        p_best_fitness = np.ones(population_size) * 1e9
        g_best = particles[0].copy()
        g_best_fitness = 1e9

        # Counter
        # 计数器
        sim_counter = 0

        # Each particle computes one simulation, each simulation counts as one iteration
        # 每个粒子计算一次仿真，每次仿真计为一次迭代
        while sim_counter < max_iter:
            # Randomly select a particle
            # 随机选择一个粒子
            particle_idx = sim_counter % population_size

            # Update particle position and velocity
            # 更新粒子位置和速度
            if sim_counter >= population_size:
                r1 = np.random.random(self.dim)
                r2 = np.random.random(self.dim)

                velocities[particle_idx] = (w * velocities[particle_idx] +
                                            c1 * r1 * (p_best[particle_idx] - particles[particle_idx]) +
                                            c2 * r2 * (g_best - particles[particle_idx]))
                velocities[particle_idx] = velocities[particle_idx] + np.random.normal(0, jitter_std, self.dim)

                particles[particle_idx] = particles[particle_idx] + velocities[particle_idx]
                particles[particle_idx] = np.clip(particles[particle_idx], lb, ub)
                if np.random.random() < reinit_prob:
                    particles[particle_idx] = np.random.uniform(lb, ub, self.dim)
                    velocities[particle_idx] = np.random.uniform(-0.5, 0.5, self.dim)

            # Evaluate current particle
            # 评估当前粒子
            print(f"\n===== PSO simulation {sim_counter + 1}/{max_iter} =====")
            print(f"Evaluating particle {particle_idx + 1}/{population_size}")
            print(f"\n===== PSO仿真 {sim_counter + 1}/{max_iter} =====")
            print(f"评估粒子 {particle_idx + 1}/{population_size}")

            x_tensor = torch.tensor(particles[particle_idx], dtype=torch.float64)
            params = self.parameter_space.convert_params(x_tensor)

            print("Current parameters:")
            print("当前参数:")
            self.parameter_space.print_params(params)

            # Detailed evaluation, get complete results
            # 详细评估，获得完整结果
            start_time = time.time()
            eval_func = self.evaluate_backend if self.evaluate_backend is not None else evaluate_sram
            objectives, constraints, result, success = eval_func(params)
            end_time = time.time()
            print(f"Evaluation time: {end_time - start_time:.2f} seconds")
            print(f"评估用时: {end_time - start_time:.2f} 秒")

            # Fitness is the negated delay-penalized merit (minimization)
            # 适应度为带延迟约束惩罚的负Merit（最小化）
            fitness = -search_merit(success, result, constraints)
            if fitness < p_best_fitness[particle_idx]:
                p_best[particle_idx] = particles[particle_idx].copy()
                p_best_fitness[particle_idx] = fitness
                if fitness < g_best_fitness:
                    g_best = particles[particle_idx].copy()
                    g_best_fitness = fitness
                    print(f"Found new global best search merit: {-g_best_fitness:.6e}")
                    print(f"发现新的全局最优: {-g_best_fitness:.6e}")

            # Feasible-first incumbent and records
            # 可行解优先的最优解与记录
            self.tracker.offer(params, constraints, result, success, x=particles[particle_idx])
            self.all_x.append(particles[particle_idx].copy())
            self.all_objectives.append(objectives)
            self.all_constraints.append(constraints)
            self.all_results.append(result)
            self.all_success.append(success)
            if success and result:
                self.all_merit.append(result['merit'])
                print(f"Current Merit: {result['merit']:.6e}, constraints: {constraints}")
                print(f"Incumbent: {self.tracker.summary()}")
            else:
                print("Evaluation failed")
                print("评估失败")

            # Record current iteration
            # 记录当前迭代
            sim_counter += 1

        print("\n===== PSO optimization completed =====")
        print("\n===== PSO优化完成 =====")

        print(self.tracker.summary())
        return self.tracker.as_result(max_iter)


# Main function
# 主函数
def main(config_path="config_sram.yaml", problem=None, max_iter=None):  # 添加config_path参数
    """
    Main function to run PSO optimization
    运行PSO优化的主函数
    """
    print("===== SRAM optimization using PSO =====")
    print("===== 使用PSO的SRAM优化 =====")

    # Create directories
    # 创建目录
    create_directories()

    # Create parameter space - use modified parameter space class
    # 创建参数空间 - 使用修改的参数空间类
    if problem is not None and isinstance(problem, (tuple, list)) and len(problem) >= 2:
        parameter_space = problem[0]
        external_eval_fn = problem[1]
    else:
        parameter_space = CompositeSRAMParameterSpace(config_path)  # 支持配置文件
        external_eval_fn = None

    # Define initial parameters from the active parameter space's default vector
    # 定义初始参数（从当前参数空间的默认归一化向量解码，兼容 24 维和 26 维联合空间）
    default_vec = get_default_normalized_vector(parameter_space)
    if len(default_vec) != parameter_space.dim:
        raise ValueError(
            f"demo_pso.main expected {parameter_space.dim}-dim default vector, got {len(default_vec)}"
        )
    initial_params = parameter_space.convert_params(default_vec)

    print("Running initial point simulation to get baseline performance...")
    print("运行初始点仿真以获得基准性能...")

    # Evaluate initial parameters
    # 评估初始参数
    if external_eval_fn is not None:
        objectives, constraints, initial_result, success = external_eval_fn(initial_params)
    else:
        objectives, constraints, initial_result, success = evaluate_sram(initial_params)

    if success and initial_result:
        print(f"Initial point simulation successful! Merit = {initial_result['merit']:.6e}, constraints: {constraints}")
        print("初始点仿真成功！")
    else:
        print("Warning: Initial point simulation failed")
        print("警告：初始点仿真失败")

    # Create PSO optimizer, pass initial parameters and results
    # 创建PSO优化器，传递初始参数和结果
    optimizer = PSOOptimizer(parameter_space, evaluate_backend=external_eval_fn)
    optimizer.tracker.offer(initial_params, constraints, initial_result, success)

    # Run PSO optimization
    # 运行PSO优化
    _max_iter = max_iter if isinstance(max_iter, int) and max_iter > 0 else 5
    best_result = optimizer.run_optimization(max_iter=_max_iter, population_size=10)

    # Output best results
    # 输出最佳结果
    print("\n===== PSO Optimization Best Results =====")
    print("\n===== PSO优化最佳结果 =====")
    if best_result['params'] is not None:
        print(f"Best Merit: {best_result['merit']:.6e}")
        print(f"Iteration count: {best_result['iteration']}")
        print("Best parameters:")
        print("最佳参数:")
        parameter_space.print_params(best_result['params'])
        if best_result['result']:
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
