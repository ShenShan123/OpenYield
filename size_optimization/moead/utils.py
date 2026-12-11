"""
MOEAD工具函数
适配连续+离散混合变量优化问题
"""

import os
from math import sqrt
import numpy as np
import random


def Load_W(moead):
    """加载权重向量"""
    file = moead.name + '.csv'
    path = os.path.join(moead.csv_file_path, file)
    if not os.path.exists(path):
        print(f'权重文件不存在: {path}')
        from .mean_vector import Mean_vector
        mv = Mean_vector(moead.h, moead.problem.num_of_objectives, path)
        mv.generate()
        print(f'已生成权重文件: {path}')
    W = np.loadtxt(fname=path, delimiter=',')
    moead.Pop_size = W.shape[0]
    moead.W = W
    print(f'加载权重向量: {W.shape[0]}个')
    return W


def cpt_Z(moead):
    """初始化参考点Z(理想点)和Z_max(天底点) - 对于最小化问题"""
    Z = []
    Z_max = []
    for fi in range(moead.problem.num_of_objectives):
        Z.append(1e10)
        Z_max.append(-1e10)
    moead.Z = Z
    moead.Z_max = Z_max
    return Z


def update_Z(moead, individual):
    """根据新个体更新参考点Z(理想点)和Z_max(天底点)"""
    objectives = individual.objectives
    for j in range(moead.problem.num_of_objectives):
        if objectives[j] < moead.Z[j]:
            moead.Z[j] = objectives[j]
        if objectives[j] > moead.Z_max[j]:
            moead.Z_max[j] = objectives[j]


def cpt_W_Bi_T(moead):
    """计算每个权重向量的T个最近邻居"""
    if moead.T_size < 1:
        return -1
    for bi in range(moead.W.shape[0]):
        Bi = moead.W[bi]
        DIS = np.sum((moead.W - Bi) ** 2, axis=1)
        B_T = np.argsort(DIS)
        B_T = B_T[1:moead.T_size + 1]
        moead.W_Bi_T.append(B_T)
    print(f'计算邻域完成,每个个体{moead.T_size}个邻居')




def cpt_tchbycheff(moead, idx, individual):
    """计算Tchebycheff标量化函数值 - 带目标归一化"""
    max_val = -1e10
    ri = moead.W[idx]
    F_X = individual.objectives

    for i in range(moead.problem.num_of_objectives):
        # 归一化：除以各目标的动态范围 (Z_max - Z)
        scale = moead.Z_max[i] - moead.Z[i]
        if scale < 1e-20:
            scale = 1.0  # 避免除零
        fi = ri[i] * abs(F_X[i] - moead.Z[i]) / scale
        if fi > max_val:
            max_val = fi
    return max_val


def _violation(individual):
    return getattr(individual, 'violation', 0.0) or 0.0


def update_BTX(moead, P_B, new_individual):
    """Replace neighbours the new individual beats on their subproblems.

    Feasibility comes first (smaller violation wins); feasible solutions
    compare by the Tchebycheff value of the neighbour's weight vector.
    """
    new_violation = _violation(new_individual)
    for j in P_B:
        old_individual = moead.Pop[j]
        old_violation = _violation(old_individual)
        if new_violation > 0.0 or old_violation > 0.0:
            better = new_violation < old_violation
        else:
            better = cpt_tchbycheff(moead, j, new_individual) < cpt_tchbycheff(moead, j, old_individual)
        if better:
            moead.Pop[j].features = new_individual.features[:]
            moead.Pop[j].objectives = new_individual.objectives[:]
            moead.Pop[j].violation = new_violation


def is_dominate(objectives1, objectives2):
    """判断objectives1是否支配objectives2 (最小化问题)"""
    better_in_any = False
    for f1, f2 in zip(objectives1, objectives2):
        if f1 > f2:
            return False
        if f1 < f2:
            better_in_any = True
    return better_in_any


def constrained_dominates(objectives1, violation1, objectives2, violation2):
    """Deb's constrained domination: feasibility first, then Pareto dominance."""
    if violation1 > 0.0 or violation2 > 0.0:
        return violation1 < violation2
    return is_dominate(objectives1, objectives2)


def init_EP(moead):
    """Initialise the external archive from the initial population."""
    moead.EP_X_ID, moead.EP_X_FV, moead.EP_X_FEAT, moead.EP_X_CV = [], [], [], []
    for pi in range(moead.Pop_size):
        update_EP_By_Individual(moead, pi, moead.Pop[pi])
    print(f'初始Pareto前沿: {len(moead.EP_X_ID)}个解')


def update_EP_By_Individual(moead, id_new, new_individual):
    """Add a copy of the new individual to the constrained non-dominated archive.

    The archive stores copies of features, objectives and violation, because
    population slots are overwritten as the search proceeds.  ``EP_X_ID``
    keeps the index of the subproblem that produced each entry.
    """
    objectives_new = list(new_individual.objectives)
    violation_new = _violation(new_individual)
    features_new = list(new_individual.features)

    for ep_obj, ep_cv, ep_feat in zip(moead.EP_X_FV, moead.EP_X_CV, moead.EP_X_FEAT):
        if ep_feat == features_new or constrained_dominates(ep_obj, ep_cv, objectives_new, violation_new):
            return

    keep = [i for i in range(len(moead.EP_X_FV))
            if not constrained_dominates(objectives_new, violation_new, moead.EP_X_FV[i], moead.EP_X_CV[i])]
    moead.EP_X_ID = [moead.EP_X_ID[i] for i in keep] + [id_new]
    moead.EP_X_FV = [moead.EP_X_FV[i] for i in keep] + [objectives_new]
    moead.EP_X_FEAT = [moead.EP_X_FEAT[i] for i in keep] + [features_new]
    moead.EP_X_CV = [moead.EP_X_CV[i] for i in keep] + [violation_new]


def Creat_Pop(moead):
    """创建初始种群"""
    Pop = []
    print(f'生成初始种群: {moead.Pop_size}个个体...')

    for i in range(moead.Pop_size):
        individual = moead.problem.generate_individual()
        if i == 0:
            default_features = getattr(moead.problem, "default_features", None)
            if default_features:
                individual.features[: len(default_features)] = list(default_features)
            elif len(individual.features) >= 2:
                individual.features[0] = 0
                individual.features[1] = 0
        moead.problem.calculate_objectives(individual)
        Pop.append(individual)

        if (i + 1) % 100 == 0:
            print(f'  已生成 {i + 1}/{moead.Pop_size}')

    moead.Pop = Pop
    print('初始种群生成完成')
    return Pop
