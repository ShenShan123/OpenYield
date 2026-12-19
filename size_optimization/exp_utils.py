from __future__ import annotations

"""
SRAM Circuit Optimization Utilities
SRAM电路优化工具函数

This file contains common utilities for SRAM circuit optimization algorithms.
该文件包含SRAM电路优化算法的通用工具函数。
"""

import math
import numpy as np
import os
try:
    import torch
except ImportError:
    torch = None
import random
import tempfile
import time
import traceback
import yaml
import hashlib
from functools import lru_cache
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Any, Union, Tuple, Optional
from abc import ABC, abstractmethod
from config import SRAM_CONFIG

# Import SRAM simulation modules
# 导入SRAM仿真模块
from PySpice.Unit import u_V, u_ns, u_Ohm, u_pF, u_A, u_mA
from sram_compiler.equivalent_modeling import resolve_equivalent
from sram_compiler.testbenches.sram_6t_core_MC_testbench import Sram6TCoreMcTestbench
from sram_compiler.sizing import resolve_driver_sizes, resolve_timing
from sram_compiler.sizing.table import physical_context
from utils import estimate_bitcell_area, estimate_total_area, estimate_array_area, estimate_scaled_array_area
from utils.plotting import plot_merit_history, plot_pareto_frontier


# Default optimizer read-delay limit: 1.20x the untouched baseline read delay
# for the active array, corner, PVT, RC, and equivalent-modeling context
# (capped at timing_config.low_read). Callers can pass delay_limits=(r, w)
# to override and skip the cached one-time baseline read simulation.
_DEFAULT_READ_DELAY_MARGIN = 1.20

# Search fitness subtracts this many merit (log10 FoM) units per unit of summed
# relative delay violation, so a design 5% over a limit loses 0.5 decades.
CONSTRAINT_PENALTY = 10.0
# Search fitness of a failed evaluation; far below any penalized merit.
FAILED_SEARCH_MERIT = -100.0


def constraint_violation(constraints):
    """Summed positive relative violation; a missing or non-finite entry counts as infeasible."""
    if constraints is None:
        return math.inf
    total = 0.0
    for value in constraints:
        value = float(value)
        if not math.isfinite(value):
            return math.inf
        total += max(0.0, value)
    return total


def is_feasible(success, result, constraints):
    """A successful evaluation whose delay constraints are all satisfied."""
    return bool(success) and bool(result) and constraint_violation(constraints) == 0.0


def search_merit(success, result, constraints, merit_key='merit'):
    """Penalized merit that optimizers maximize; ``result[merit_key]`` stays the raw FoM."""
    if not success or not result or result.get(merit_key) is None:
        return FAILED_SEARCH_MERIT
    merit = float(result[merit_key])
    violation = constraint_violation(constraints)
    if not math.isfinite(merit) or not math.isfinite(violation):
        return FAILED_SEARCH_MERIT
    return merit - CONSTRAINT_PENALTY * violation


class BestTracker:
    """Feasible-first incumbent shared by the circuit-backed optimizers.

    A feasible design beats any infeasible one; feasible designs rank by raw
    merit, infeasible ones by smaller violation and then merit.  Failed
    evaluations are never selected.
    """

    def __init__(self, merit_key='merit'):
        self.merit_key = merit_key
        self.params = None
        self.result = None
        self.x = None
        self.merit = float('-inf')
        self.violation = math.inf
        self.feasible = False
        self.evaluations = 0
        self.feasible_evaluations = 0

    def _rank(self, merit, violation):
        return (violation == 0.0, -violation, merit)

    def offer(self, params, constraints, result, success, x=None):
        """Record one evaluation; return True when it becomes the incumbent."""
        self.evaluations += 1
        if not success or not result or result.get(self.merit_key) is None:
            return False
        merit = float(result[self.merit_key])
        violation = constraint_violation(constraints)
        if not math.isfinite(merit) or not math.isfinite(violation):
            return False
        if violation == 0.0:
            self.feasible_evaluations += 1
        if self.params is not None and self._rank(merit, violation) <= self._rank(self.merit, self.violation):
            return False
        self.params = dict(params) if isinstance(params, dict) else params
        self.result = result
        self.x = None if x is None else np.array(x, dtype=float).copy()
        self.merit = merit
        self.violation = violation
        self.feasible = violation == 0.0
        return True

    def as_result(self, iteration):
        """Return value shared by the single-objective demos."""
        if self.params is None:
            return {'params': None, 'merit': None, 'fom': None, 'result': None,
                    'iteration': -1, 'feasible': False}
        return {'params': self.params, 'merit': self.merit, 'fom': self.merit, 'result': self.result,
                'iteration': iteration, 'feasible': self.feasible,
                'constraint_violation': self.violation}

    def summary(self):
        status = 'feasible' if self.feasible else f'INFEASIBLE (violation {self.violation:.3g})'
        if self.params is None:
            return f'no successful evaluation in {self.evaluations}'
        return (f'best merit {self.merit:.6f}, {status}; '
                f'{self.feasible_evaluations}/{self.evaluations} evaluations feasible')


def seed_set(seed):
    """
    Fix the random seed for reproducibility
    固定随机种子以确保结果可重现
    """
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True


def create_directories():
    """
    Create necessary directories for simulation and results
    创建仿真和结果所需的目录
    """
    # Create directories under sim/opt/
    # 在sim/opt/下创建目录
    Path("sim/opt/plots").mkdir(exist_ok=True, parents=True)
    Path("sim/opt/results").mkdir(exist_ok=True, parents=True)
    Path("sim").mkdir(exist_ok=True, parents=True)


def get_default_initial_params():
    """
    Get default initial parameters for SRAM optimization
    获取SRAM优化的默认初始参数
    """
    length = 50e-9
    return {
        "pd_model_name": "NMOS_VTG",
        "pg_model_name": "NMOS_VTG",
        "nmos_model_name": "NMOS_VTG",  # legacy alias
        "pmos_model_name": "PMOS_VTG",
        "pd_width": 0.205e-6,
        "pu_width": 0.09e-6,
        "pg_width": 0.135e-6,
        "length": length,
        "length_nm": length * 1e9,
    }


def _load_sram_config_from_yaml():
    """
    Load full SRAM_CONFIG from YAML files.
    从 YAML 文件加载完整 SRAM_CONFIG。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)

    sram_config = SRAM_CONFIG()
    sram_config.load_all_configs(
        global_file=os.path.join(project_root, "sram_compiler/config_yaml/global.yaml"),
        circuit_configs={
            "SRAM_6T_CELL": os.path.join(project_root, "sram_compiler/config_yaml/sram_6t_cell.yaml"),
            "WORDLINEDRIVER": os.path.join(project_root, "sram_compiler/config_yaml/wordline_driver.yaml"),
            "PRECHARGE": os.path.join(project_root, "sram_compiler/config_yaml/precharge.yaml"),
            "COLUMNMUX": os.path.join(project_root, "sram_compiler/config_yaml/mux.yaml"),
            "SENSEAMP": os.path.join(project_root, "sram_compiler/config_yaml/sa.yaml"),
            "WRITEDRIVER": os.path.join(project_root, "sram_compiler/config_yaml/write_driver.yaml"),
            "DECODER": os.path.join(project_root, "sram_compiler/config_yaml/decoder.yaml"),
        },
    )
    return sram_config


def get_params_from_yaml():
    """
    Load transistor parameters from SRAM YAML config so scripts honor YAML edits
    从 SRAM 的 YAML 配置中加载晶体管参数，使脚本遵循 YAML 修改
    """
    sram_config = _load_sram_config_from_yaml()

    # Extract values from loaded config
    pu_val = float(getattr(sram_config.sram_6t_cell.pmos_width, "value", 0.0))
    nmos_vals = getattr(sram_config.sram_6t_cell.nmos_width, "value", [0.0, 0.0])
    if isinstance(nmos_vals, (list, tuple)):
        pd_val = float(nmos_vals[0])
        pg_val = float(nmos_vals[1])
    else:
        pd_val = float(nmos_vals)
        pg_val = float(nmos_vals)

    length_val = float(getattr(sram_config.sram_6t_cell.length, "value", 0.0))
    pmos_model_val = getattr(sram_config.sram_6t_cell.pmos_model, "value", "PMOS_VTG")
    nmos_model_val = getattr(sram_config.sram_6t_cell.nmos_model, "value", "NMOS_VTG")
    if isinstance(nmos_model_val, (list, tuple)):
        pd_model_name = str(nmos_model_val[0]) if nmos_model_val else "NMOS_VTG"
        pg_model_name = str(nmos_model_val[1]) if len(nmos_model_val) > 1 else pd_model_name
    else:
        pd_model_name = str(nmos_model_val)
        pg_model_name = pd_model_name

    return {
        "pd_model_name": pd_model_name,
        "pg_model_name": pg_model_name,
        "nmos_model_name": pd_model_name,  # legacy alias
        "pmos_model_name": str(pmos_model_val),
        "pd_width": pd_val,
        "pg_width": pg_val,
        "pu_width": pu_val,
        "length": length_val,
        "length_nm": length_val * 1e9,
    }


def get_peripheral_params_from_yaml():
    """
    Load peripheral circuit parameters from YAML configs.
    从 YAML 配置加载外围电路参数（column mux, sense amp, wordline driver）。
    """
    sram_config = _load_sram_config_from_yaml()
    params = {}

    # --- Column Mux ---
    mux = sram_config.column_mux
    params["mux_p_width"] = float(getattr(mux.pmos_width, "value", 0.135e-6))
    params["mux_n_width"] = float(getattr(mux.nmos_width, "value", 0.135e-6))
    params["mux_length"] = float(getattr(mux.length, "value", 50e-9))
    params["mux_p_model"] = str(getattr(mux.pmos_model, "value", "PMOS_VTG"))
    params["mux_n_model"] = str(getattr(mux.nmos_model, "value", "NMOS_VTG"))

    # --- Sense Amp ---
    sa = sram_config.senseamp
    params["sa_p_width"] = float(getattr(sa.pmos_width, "value", 0.54e-6))
    params["sa_n_width"] = float(getattr(sa.nmos_width, "value", 0.27e-6))
    params["sa_length"] = float(getattr(sa.length, "value", 50e-9))
    params["sa_p_model"] = str(getattr(sa.pmos_model, "value", "PMOS_VTG"))
    params["sa_n_model"] = str(getattr(sa.nmos_model, "value", "NMOS_VTG"))

    # --- Wordline Driver ---
    wld = sram_config.wordline_driver
    wld_pmos_vals = getattr(wld.pmos_width, "value", [0.27e-6, 0.27e-6])
    if isinstance(wld_pmos_vals, (list, tuple)):
        params["wld_nand_p_width"] = float(wld_pmos_vals[0])
        params["wld_inv_p_width"] = float(wld_pmos_vals[1])
    else:
        params["wld_nand_p_width"] = float(wld_pmos_vals)
        params["wld_inv_p_width"] = float(wld_pmos_vals)

    wld_nmos_vals = getattr(wld.nmos_width, "value", [0.18e-6, 0.09e-6])
    if isinstance(wld_nmos_vals, (list, tuple)):
        params["wld_nand_n_width"] = float(wld_nmos_vals[0])
        params["wld_inv_n_width"] = float(wld_nmos_vals[1])
    else:
        params["wld_nand_n_width"] = float(wld_nmos_vals)
        params["wld_inv_n_width"] = float(wld_nmos_vals)

    params["wld_length"] = float(getattr(wld.length, "value", 50e-9))

    wld_pmos_model_vals = getattr(wld.pmos_model, "value", ["PMOS_VTG", "PMOS_VTG"])
    if isinstance(wld_pmos_model_vals, (list, tuple)):
        params["wld_nand_p_model"] = str(wld_pmos_model_vals[0])
        params["wld_inv_p_model"] = str(wld_pmos_model_vals[1])
    else:
        params["wld_nand_p_model"] = str(wld_pmos_model_vals)
        params["wld_inv_p_model"] = str(wld_pmos_model_vals)

    wld_nmos_model_vals = getattr(wld.nmos_model, "value", ["NMOS_VTG", "NMOS_VTG"])
    if isinstance(wld_nmos_model_vals, (list, tuple)):
        params["wld_nand_n_model"] = str(wld_nmos_model_vals[0])
        params["wld_inv_n_model"] = str(wld_nmos_model_vals[1])
    else:
        params["wld_nand_n_model"] = str(wld_nmos_model_vals)
        params["wld_inv_n_model"] = str(wld_nmos_model_vals)

    return params


def get_composite_initial_params():
    """
    Get full initial parameter dict (bitcell + peripheral circuits) from YAML.
    从 YAML 获取完整初始参数字典（bitcell + 外围电路）。
    """
    bc = get_params_from_yaml()
    periph = get_peripheral_params_from_yaml()
    bc.update(periph)
    return bc


def estimate_scaled_total_area(params, num_rows=32, num_cols=1, num_arrays=1, driver_sizes=None):
    """Pitch-scaling area model: 列/行间距随 bitcell 尺寸缩放，外围电路随 SA/WLD/Precharge 宽度缩放。返回 m²。"""
    sa_max_w  = max(params.get("sa_p_width", 0.54e-6),
                    params.get("sa_n_width", 0.27e-6))
    wld_max_w = max(params.get("wld_nand_p_width", 0.27e-6),
                    params.get("wld_inv_p_width",  0.27e-6),
                    params.get("wld_nand_n_width", 0.18e-6),
                    params.get("wld_inv_n_width",  0.09e-6))
    prc_max_w = params.get("prc_p_width", 0.27e-6)
    if driver_sizes is not None:
        wld_max_w = driver_sizes.area_wordline_width
        prc_max_w = driver_sizes.area_precharge_width
        sa_max_w = driver_sizes.area_senseamp_width
    return estimate_scaled_array_area(
        num_rows, num_cols, num_arrays,
        w_access=params["pg_width"],
        w_pd=params["pd_width"],
        w_pu=params["pu_width"],
        l_transistor=params["length"],
        sa_max_width=sa_max_w,
        wld_max_width=wld_max_w,
        prc_max_width=prc_max_w,
    )


def _validate_normalized_vector(x, expected_dim: int, space_name: str) -> List[float]:
    """Validate and convert a normalized parameter vector to float64 Python floats."""
    if torch is not None and isinstance(x, torch.Tensor):
        if x.dim() > 2 or (x.dim() == 2 and x.shape[0] != 1):
            raise ValueError(
                f"{space_name}.convert_params expected 1D vector of length {expected_dim}, "
                f"got tensor shape {tuple(x.shape)}"
            )
        arr = x.detach().cpu().reshape(-1).tolist()
    elif isinstance(x, np.ndarray):
        if x.ndim > 2 or (x.ndim == 2 and x.shape[0] != 1):
            raise ValueError(
                f"{space_name}.convert_params expected 1D vector of length {expected_dim}, "
                f"got array shape {x.shape}"
            )
        arr = x.reshape(-1).tolist()
    elif isinstance(x, (list, tuple)):
        if len(x) > 0 and isinstance(x[0], (list, tuple, np.ndarray)):
            if len(x) != 1:
                raise ValueError(
                    f"{space_name}.convert_params expected 1D vector of length {expected_dim}, "
                    f"got nested sequence of outer length {len(x)}"
                )
            arr = list(x[0])
        else:
            arr = list(x)
    else:
        arr = list(x)

    if len(arr) != expected_dim:
        raise ValueError(
            f"{space_name}.convert_params expected {expected_dim} values, got {len(arr)}"
        )

    vals = [float(v) for v in arr]
    for idx, val in enumerate(vals):
        if not math.isfinite(val):
            raise ValueError(
                f"{space_name}.convert_params received non-finite value at index {idx}: {val}"
            )
    return vals


def get_default_normalized_vector(parameter_space, rows=16, cols=16):
    def _index_value(index, length):
        if length <= 1:
            return 0.0
        value = (index + 0.01) / float(length)
        if value >= 1.0:
            value = (length - 0.01) / float(length)
        if value < 0.0:
            value = 0.0
        return float(value)

    if hasattr(parameter_space, "base_space") and hasattr(parameter_space, "row_choices") and hasattr(parameter_space, "column_choices"):
        row_idx = 0
        col_idx = 0
        if rows in parameter_space.row_choices:
            row_idx = parameter_space.row_choices.index(rows)
        if cols in parameter_space.column_choices:
            col_idx = parameter_space.column_choices.index(cols)
        prefix = [_index_value(row_idx, len(parameter_space.row_choices)), _index_value(col_idx, len(parameter_space.column_choices))]
        vec = prefix + get_default_normalized_vector(parameter_space.base_space, rows=rows, cols=cols)
    elif callable(getattr(parameter_space, "get_default_normalized_vector", None)):
        vec = list(parameter_space.get_default_normalized_vector())
    elif getattr(parameter_space, "_space", None) is not None:
        vec = get_default_normalized_vector(parameter_space._space, rows=rows, cols=cols)
    elif getattr(parameter_space, "_modified_space", None) is not None:
        vec = get_default_normalized_vector(parameter_space._modified_space, rows=rows, cols=cols)
    elif hasattr(parameter_space, "param_info"):
        vec = []
        for param_name, info in parameter_space.param_info.items():
            if info["type"] == "continuous_list":
                default = info["default"]
                for i in range(info["count"]):
                    default_val = default[i] if isinstance(default, (list, tuple)) else default
                    lower = info["lower"][i] if isinstance(info["lower"], (list, tuple)) else info["lower"]
                    upper = info["upper"][i] if isinstance(info["upper"], (list, tuple)) else info["upper"]
                    if float(upper) == float(lower):
                        vec.append(0.0)
                    else:
                        vec.append(float((float(default_val) - float(lower)) / (float(upper) - float(lower))))
            elif info["type"] == "continuous_scalar":
                default_val = info["default"][0] if isinstance(info["default"], (list, tuple)) else info["default"]
                lower = info["lower"]
                upper = info["upper"]
                if float(upper) == float(lower):
                    vec.append(0.0)
                else:
                    vec.append(float((float(default_val) - float(lower)) / (float(upper) - float(lower))))
            elif info["type"] == "categorical_list":
                defaults = info["default"]
                for i in range(info["count"]):
                    default_val = defaults[i] if isinstance(defaults, (list, tuple)) else defaults
                    choices = info["choices"]
                    idx = choices.index(default_val) if default_val in choices else 0
                    vec.append(_index_value(idx, len(choices)))
    else:
        return []

    if hasattr(parameter_space, "dim"):
        expected_dim = int(parameter_space.dim)
        if len(vec) != expected_dim:
            raise ValueError(
                f"get_default_normalized_vector expected {expected_dim} values for "
                f"{type(parameter_space).__name__}, got {len(vec)}"
            )
    return vec


def get_default_transistor_features(parameter_space, split_nmos=False):
    base_space = parameter_space.base_space if hasattr(parameter_space, "base_space") else parameter_space
    default_vector = get_default_normalized_vector(base_space)
    default_vector = list(default_vector) if default_vector else []
    while len(default_vector) < 4:
        default_vector.append(0.0)

    nmos_indices = [0, 0]
    pmos_idx = 0
    dim_idx = 0
    if hasattr(base_space, "param_info"):
        for param_name, info in base_space.param_info.items():
            if info["type"] == "continuous_list":
                dim_idx += info["count"]
            elif info["type"] == "continuous_scalar":
                dim_idx += 1
            elif info["type"] == "categorical_list":
                choices = info.get("choices", [])
                if param_name == "nmos_model":
                    for i in range(min(info["count"], 2)):
                        if choices and dim_idx + i < len(default_vector):
                            idx = int(default_vector[dim_idx + i] * len(choices))
                            nmos_indices[i] = max(0, min(idx, len(choices) - 1))
                if param_name == "pmos_model":
                    if choices and dim_idx < len(default_vector):
                        idx = int(default_vector[dim_idx] * len(choices))
                        pmos_idx = max(0, min(idx, len(choices) - 1))
                dim_idx += info["count"]

    if split_nmos:
        return default_vector[:4], nmos_indices[0], nmos_indices[1], pmos_idx
    return default_vector[:4], nmos_indices[0], pmos_idx


def categorical_index_to_normalized(index: Union[int, float], choices: Union[int, List[Any], Tuple[Any, ...]]) -> float:
    """Map an integer categorical index to the normalized value expected by convert_params."""
    count = choices if isinstance(choices, int) else len(choices)
    if count <= 0:
        return 0.0
    idx = max(0, min(int(round(float(index))), count - 1))
    return (idx + 0.5) / count


def get_default_fallback_result():
    """
    Get default fallback result when initial simulation fails
    获取初始仿真失败时的默认后备结果
    """
    return {"hold_snm": {"success": True, "snm": 0.30173446708423357}, "read_snm": {"success": True, "snm": 0.12591724230394877}, "write_snm": {"success": True, "snm": 0.3732610863628419}, "read": {"success": True, "delay": 2.0883543988703797e-10, "power": 4.024476625792127e-05}, "write": {"success": True, "delay": 6.086260190977158e-11, "power": 3.975272388991992e-05}}


def run_initial_evaluation(params):
    """
    Run initial parameter evaluation
    运行初始参数评估
    """
    objectives, constraints, result, success = evaluate_sram(params)

    if success:
        formatted_result = {"hold_snm": {"success": True, "snm": result["hold_snm"]}, "read_snm": {"success": True, "snm": result["read_snm"]}, "write_snm": {"success": True, "snm": result["write_snm"]}, "read": {"success": True, "delay": result["read_delay"], "power": abs(result["read_power"])}, "write": {"success": True, "delay": result["write_delay"], "power": abs(result["write_power"])}}
        return formatted_result, params
    else:
        return get_default_fallback_result(), params


# 通用配置支持
# Universal Configuration Support
class ConfigLoader:
    """
    配置文件加载器
    Configuration file loader
    """

    def __init__(self, config_path: str = "config_sram.yaml"):
        """
        初始化配置加载器
        Initialize configuration loader
        """
        self.config_path = (
            Path(__file__).resolve().with_name(config_path)
            if config_path == "config_sram.yaml"
            else config_path
        )
        self.config = self._load_config()

    def _load_config(self) -> Dict:
        """加载YAML配置文件"""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Warning: 配置文件 {self.config_path} 不存在，使用默认配置")
            return self._get_default_config()
        except Exception as e:
            print(f"Warning: 配置文件加载失败 {e}，使用默认配置")
            return self._get_default_config()

    def _get_default_config(self) -> Dict:
        """获取默认配置"""
        return {"sim_params": {"vdd": 1.0, "temperature": 27, "num_rows": 32, "num_cols": 1, "monte_carlo_runs": 1, "timeout": 120}, "pdk": {"path": "tran_models/models_TT.spice"}, "subcircuit": {"name": "SRAM_6T_Cell", "parameter_space": {"parameters": {"pmos_width": {"type": "continuous list", "names": ["pu"], "upper": [1.08e-7], "lower": [7.2e-8], "default": [9e-8]}, "nmos_width": {"type": "continuous list", "names": ["pd", "pg"], "upper": [2.46e-7, 1.62e-7], "lower": [1.64e-7, 1.08e-7], "default": [2.05e-7, 1.35e-7]}, "length": {"type": "continuous value", "names": "l", "upper": 6.0e-8, "lower": 4.5e-8, "default": 50e-9}, "nmos_model": {"type": "categorical list", "names": ["pd", "pg"], "choices": ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"], "default": ["NMOS_VTG", "NMOS_VTG"]}, "pmos_model": {"type": "categorical list", "names": ["pu"], "choices": ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"], "default": ["PMOS_VTG"]}}}}}

    def get_subcircuit_config(self) -> Dict:
        """获取子电路配置"""
        return self.config.get("subcircuit", {})


DEFAULT_6T_CELL_YAML = (
    Path(__file__).resolve().parent.parent / "sram_compiler" / "config_yaml" / "sram_6t_cell.yaml"
)


class ModifiedSRAMParameterSpace:
    """
    SRAM Parameter Space class to handle multi-dimensional tensors
    SRAM参数空间类，支持处理多维张量和配置文件
    """

    def __init__(
        self,
        config_path: str = "config_sram.yaml",
        cell_yaml_path: Optional[Union[str, Path]] = None,
    ):
        """
        初始化参数空间
        Initialize parameter space from the authoritative 6T cell YAML.
        """
        self.config_loader = ConfigLoader(config_path)
        self.cell_yaml_path = self._resolve_cell_yaml_path(config_path, cell_yaml_path)
        with open(self.cell_yaml_path, "r", encoding="utf-8") as f:
            cell_doc = yaml.safe_load(f) or {}
        if "SRAM_6T_CELL" not in cell_doc or "parameters" not in cell_doc["SRAM_6T_CELL"]:
            raise ValueError(
                f"Expected 'SRAM_6T_CELL.parameters' in cell YAML {self.cell_yaml_path}"
            )
        self.param_config = cell_doc["SRAM_6T_CELL"]["parameters"]
        self.param_info = self._parse_parameters()
        self.bounds = self._create_bounds()

        # 为了兼容原始代码，保留原始属性
        self._setup_legacy_attributes()

    @property
    def dim(self) -> int:
        return int(self.bounds.shape[1])

    @staticmethod
    def _resolve_cell_yaml_path(
        config_path: Optional[Union[str, Path]],
        cell_yaml_path: Optional[Union[str, Path]],
    ) -> Path:
        if cell_yaml_path is not None:
            return Path(cell_yaml_path)
        if config_path:
            candidate = Path(config_path)
            if candidate.is_file():
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        loaded = yaml.safe_load(f) or {}
                    if isinstance(loaded, dict) and "SRAM_6T_CELL" in loaded:
                        return candidate
                except Exception:
                    pass
        return DEFAULT_6T_CELL_YAML

    @staticmethod
    def _normalize_names(raw_names: Any) -> List[str]:
        if isinstance(raw_names, (list, tuple)):
            return [str(n).strip().lower() for n in raw_names]
        return [str(raw_names).strip().lower()]

    @staticmethod
    def _extract_named_continuous(section: Dict[str, Any], target_name: str, label: str) -> Tuple[float, float, float]:
        names = ModifiedSRAMParameterSpace._normalize_names(section.get("names", []))
        if target_name not in names:
            raise ValueError(f"Missing '{target_name}' in {label}.names ({names})")
        idx = names.index(target_name)

        def _pick(field_name: str) -> float:
            raw = section[field_name]
            if isinstance(raw, (list, tuple)):
                if idx >= len(raw):
                    raise ValueError(f"{label}.{field_name} has length {len(raw)}, expected index {idx} for '{target_name}'")
                val = float(raw[idx])
            else:
                val = float(raw)
            return val

        lo = _pick("lower")
        hi = _pick("upper")
        default_field = "value" if "value" in section else "default"
        val = _pick(default_field)
        if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(val)):
            raise ValueError(f"{label} ({target_name}) has non-finite bound/default: lower={lo}, upper={hi}, value={val}")
        if lo <= 0.0 or lo > hi:
            raise ValueError(f"{label} ({target_name}) has invalid bounds: lower={lo}, upper={hi}")
        if val < lo or val > hi:
            raise ValueError(
                f"{label} ({target_name}) default value {val} is outside bounds [{lo}, {hi}]"
            )
        return lo, hi, val

    @staticmethod
    def _extract_named_categorical(
        section: Dict[str, Any], target_name: str, label: str
    ) -> Tuple[List[str], str]:
        names = ModifiedSRAMParameterSpace._normalize_names(section.get("names", []))
        if target_name not in names:
            raise ValueError(f"Missing '{target_name}' in {label}.names ({names})")
        idx = names.index(target_name)
        choices = [str(c) for c in section.get("choices", [])]
        if not choices:
            raise ValueError(f"{label} ({target_name}) must define non-empty choices")
        default_field = "value" if "value" in section else "default"
        raw = section[default_field]
        if isinstance(raw, (list, tuple)):
            if idx >= len(raw):
                raise ValueError(f"{label}.{default_field} has length {len(raw)}, expected index {idx} for '{target_name}'")
            val = str(raw[idx])
        else:
            val = str(raw)
        if val not in choices:
            raise ValueError(f"{label} ({target_name}) default '{val}' not in choices {choices}")
        return choices, val

    def _parse_parameters(self) -> Dict:
        """解析参数配置（严格按器件名称从 6T 单元 YAML 读取）"""
        pu_lo, pu_hi, pu_val = self._extract_named_continuous(
            self.param_config["pmos_width"], "pu", "SRAM_6T_CELL.parameters.pmos_width"
        )
        pd_lo, pd_hi, pd_val = self._extract_named_continuous(
            self.param_config["nmos_width"], "pd", "SRAM_6T_CELL.parameters.nmos_width"
        )
        pg_lo, pg_hi, pg_val = self._extract_named_continuous(
            self.param_config["nmos_width"], "pg", "SRAM_6T_CELL.parameters.nmos_width"
        )
        l_lo, l_hi, l_val = self._extract_named_continuous(
            self.param_config["length"], "l", "SRAM_6T_CELL.parameters.length"
        )
        nmos_choices, pd_mod = self._extract_named_categorical(
            self.param_config["nmos_model"], "pd", "SRAM_6T_CELL.parameters.nmos_model"
        )
        _, pg_mod = self._extract_named_categorical(
            self.param_config["nmos_model"], "pg", "SRAM_6T_CELL.parameters.nmos_model"
        )
        pmos_choices, pu_mod = self._extract_named_categorical(
            self.param_config["pmos_model"], "pu", "SRAM_6T_CELL.parameters.pmos_model"
        )

        return {
            "pmos_width": {
                "type": "continuous_list",
                "names": ["pu"],
                "lower": [pu_lo],
                "upper": [pu_hi],
                "default": [pu_val],
                "other_default": 0.0,
                "count": 1,
            },
            "nmos_width": {
                "type": "continuous_list",
                "names": ["pd", "pg"],
                "lower": [pd_lo, pg_lo],
                "upper": [pd_hi, pg_hi],
                "default": [pd_val, pg_val],
                "other_default": 0.0,
                "count": 2,
            },
            "length": {
                "type": "continuous_scalar",
                "names": "l",
                "lower": l_lo,
                "upper": l_hi,
                "default": l_val,
                "count": 1,
            },
            "nmos_model": {
                "type": "categorical_list",
                "names": ["pd", "pg"],
                "choices": nmos_choices,
                "default": [pd_mod, pg_mod],
                "count": 2,
            },
            "pmos_model": {
                "type": "categorical_list",
                "names": ["pu"],
                "choices": pmos_choices,
                "default": [pu_mod],
                "count": 1,
            },
        }

    def _create_bounds(self) -> torch.Tensor:
        """创建参数边界"""
        bounds = []

        for param_name, info in self.param_info.items():
            if info["type"] == "continuous_list":
                for i in range(info["count"]):
                    bounds.append([0.0, 1.0])  # 标准化到[0,1]
            elif info["type"] == "continuous_scalar":
                bounds.append([0.0, 1.0])  # 标准化到[0,1]
            elif info["type"] == "categorical_list":
                for i in range(info["count"]):
                    bounds.append([0.0, 1.0])  # 标准化到[0,1]，后续映射到离散选择

        return torch.tensor(bounds).T  # shape: (2, total_dims)

    def _setup_legacy_attributes(self):
        """设置兼容原始代码的属性"""
        # 为了兼容原始代码，从配置中提取基础参数
        nmos_width_config = self.param_info.get("nmos_width", {})
        pmos_width_config = self.param_info.get("pmos_width", {})
        length_config = self.param_info.get("length", {})

        # 设置默认值
        if nmos_width_config:
            nmos_defaults = nmos_width_config["default"]
            if isinstance(nmos_defaults, (list, tuple)):
                pd_default = nmos_defaults[0] if "pd" in nmos_width_config["names"] else 2.05e-7
                pg_default = nmos_defaults[1] if len(nmos_defaults) > 1 else 1.35e-7
            else:
                pd_default = pg_default = float(nmos_defaults)
        else:
            pd_default, pg_default = 2.05e-7, 1.35e-7

        if pmos_width_config:
            pmos_defaults = pmos_width_config["default"]
            if isinstance(pmos_defaults, (list, tuple)):
                pu_default = pmos_defaults[0] if pmos_defaults else 9e-8
            else:
                pu_default = float(pmos_defaults)
        else:
            pu_default = 9e-8

        if length_config:
            length_default = length_config["default"]
            if isinstance(length_default, (list, tuple)):
                length_default = length_default[0]
        else:
            length_default = 50e-9

        self.base_pd_width = pd_default
        self.base_pu_width = pu_default
        self.base_pg_width = pg_default
        self.base_length_nm = float(length_default) * 1e9

    def get_physical_bounds(self) -> List:
        nmos_width_config = self.param_info.get("nmos_width", {})
        pmos_width_config = self.param_info.get("pmos_width", {})
        length_config = self.param_info.get("length", {})
        nmos_model_config = self.param_info.get("nmos_model", {})
        pmos_model_config = self.param_info.get("pmos_model", {})

        def _range_from_config(cfg, index=0):
            if not cfg:
                return (0.0, 0.0)
            lower = cfg.get("lower", 0.0)
            upper = cfg.get("upper", 0.0)
            if isinstance(lower, (list, tuple)):
                lower = lower[index] if index < len(lower) else lower[0]
            if isinstance(upper, (list, tuple)):
                upper = upper[index] if index < len(upper) else upper[0]
            return (float(lower), float(upper))

        pu_range = _range_from_config(pmos_width_config, 0)
        pd_range = _range_from_config(nmos_width_config, 0)
        pg_range = _range_from_config(nmos_width_config, 1)
        length_range = _range_from_config(length_config, 0)

        nmos_choices = nmos_model_config.get("choices", ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"]) if nmos_model_config else ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"]
        pmos_choices = pmos_model_config.get("choices", ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"]) if pmos_model_config else ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"]

        return [pu_range, pd_range, pg_range, length_range, nmos_choices, pmos_choices]

    def get_default_normalized_vector(self) -> List[float]:
        """Return default normalized vector matching this bitcell space."""
        def _index_value(index, length):
            if length <= 1:
                return 0.0
            value = (index + 0.01) / float(length)
            if value >= 1.0:
                value = (length - 0.01) / float(length)
            return max(0.0, float(value))

        vec: List[float] = []
        for _, info in self.param_info.items():
            if info["type"] == "continuous_list":
                for i in range(info["count"]):
                    lo = float(info["lower"][i])
                    hi = float(info["upper"][i])
                    dv = float(info["default"][i])
                    vec.append(0.0 if hi == lo else (dv - lo) / (hi - lo))
            elif info["type"] == "continuous_scalar":
                lo = float(info["lower"])
                hi = float(info["upper"])
                dv = float(info["default"])
                vec.append(0.0 if hi == lo else (dv - lo) / (hi - lo))
            elif info["type"] == "categorical_list":
                choices = info["choices"]
                for i in range(info["count"]):
                    dv = info["default"][i]
                    idx = choices.index(dv) if dv in choices else 0
                    vec.append(_index_value(idx, len(choices)))
        return vec

    def convert_params(self, x, categorical_indices: bool = False):
        """
        Convert parameters based on configuration
        根据配置转换参数
        """
        vals = _validate_normalized_vector(x, self.dim, self.__class__.__name__)

        params = {}
        dim_idx = 0

        for param_name, info in self.param_info.items():
            if info["type"] == "continuous_list":
                # 连续型列表参数
                for i, name in enumerate(info["names"]):
                    # 从[0,1]映射到实际范围
                    lo = float(info["lower"][i])
                    hi = float(info["upper"][i])
                    val = lo + vals[dim_idx] * (hi - lo)

                    if param_name == "nmos_width":
                        if name == "pd":
                            params["pd_width"] = float(val)
                        elif name == "pg":
                            params["pg_width"] = float(val)
                    elif param_name == "pmos_width":
                        if name == "pu":
                            params["pu_width"] = float(val)

                    dim_idx += 1

            elif info["type"] == "continuous_scalar" or info["type"] == "continuous value":
                # 连续型标量参数
                upper = float(info["upper"])
                lower = float(info["lower"])
                val = lower + vals[dim_idx] * (upper - lower)

                if param_name == "length":
                    params["length"] = float(val)
                    params["length_nm"] = float(val * 1e9)

                dim_idx += 1

            elif info["type"] == "categorical_list":
                # 分类型列表参数
                for i, name in enumerate(info["names"]):
                    val = float(vals[dim_idx])
                    if categorical_indices:
                        val = categorical_index_to_normalized(val, info["choices"])
                    if val > 1.0:
                        choice_idx = int(val)
                    else:
                        choice_idx = int(val * len(info["choices"]))
                    if choice_idx < 0:
                        choice_idx = 0
                    if choice_idx >= len(info["choices"]):
                        choice_idx = len(info["choices"]) - 1

                    if param_name == "nmos_model":
                        model_name = info["choices"][choice_idx]
                        if name == "pd":
                            params["pd_model_name"] = model_name
                        elif name == "pg":
                            params["pg_model_name"] = model_name
                    elif param_name == "pmos_model":
                        params["pmos_model_name"] = info["choices"][choice_idx]

                    dim_idx += 1

        # Keep the old single-model field for callers that only display/log it.
        # Configuration writes prefer the independent PD/PG fields below.
        if "pd_model_name" in params:
            params["nmos_model_name"] = params["pd_model_name"]
        return params

    def print_params(self, params):
        """Print parameter information"""
        print("Parameters / 参数:")
        for key, value in params.items():
            print(f"  {key}: {value}")


# ============================================================================
# 外围电路参数定义（从YAML动态构建，自动过滤常量）
# Peripheral circuit parameter definitions (dynamically built from YAML,
# automatically filtering out constants where upper == lower)
# ============================================================================

# 硬编码的默认定义作为后备 / Hardcoded defaults as fallback
_MUX_PARAM_DEFS_FALLBACK = [
    {"key": "mux_p_width", "type": "continuous", "lower": 1.0e-7, "upper": 1.0e-6, "default": 0.135e-6},
    {"key": "mux_n_width", "type": "continuous", "lower": 1.0e-7, "upper": 1.0e-6, "default": 0.135e-6},
    {"key": "mux_length",  "type": "continuous", "lower": 5.0e-8, "upper": 1.5e-7, "default": 50e-9},
    {"key": "mux_p_model", "type": "categorical", "choices": ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"], "default": "PMOS_VTG"},
    {"key": "mux_n_model", "type": "categorical", "choices": ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"], "default": "NMOS_VTG"},
]
_SA_PARAM_DEFS_FALLBACK = [
    {"key": "sa_p_width", "type": "continuous", "lower": 9.0e-8, "upper": 1.0e-6, "default": 0.54e-6},
    {"key": "sa_n_width", "type": "continuous", "lower": 9.0e-8, "upper": 1.0e-6, "default": 0.27e-6},
    {"key": "sa_length",  "type": "continuous", "lower": 5.0e-8, "upper": 1.5e-7, "default": 50e-9},
    {"key": "sa_p_model", "type": "categorical", "choices": ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"], "default": "PMOS_VTG"},
    {"key": "sa_n_model", "type": "categorical", "choices": ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"], "default": "NMOS_VTG"},
]
_WLD_PARAM_DEFS_FALLBACK = [
    {"key": "wld_nand_p_width", "type": "continuous", "lower": 9.0e-8, "upper": 1.0e-6, "default": 0.27e-6},
    {"key": "wld_inv_p_width",  "type": "continuous", "lower": 9.0e-8, "upper": 1.0e-6, "default": 0.27e-6},
    {"key": "wld_nand_n_width", "type": "continuous", "lower": 9.0e-8, "upper": 1.0e-6, "default": 0.18e-6},
    {"key": "wld_inv_n_width",  "type": "continuous", "lower": 9.0e-8, "upper": 1.0e-6, "default": 0.09e-6},
    {"key": "wld_length",       "type": "continuous", "lower": 5.0e-8, "upper": 1.5e-7, "default": 50e-9},
    {"key": "wld_nand_p_model", "type": "categorical", "choices": ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"], "default": "PMOS_VTG"},
    {"key": "wld_inv_p_model",  "type": "categorical", "choices": ["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"], "default": "PMOS_VTG"},
    {"key": "wld_nand_n_model", "type": "categorical", "choices": ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"], "default": "NMOS_VTG"},
    {"key": "wld_inv_n_model",  "type": "categorical", "choices": ["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"], "default": "NMOS_VTG"},
]


def _build_scalar_def(param, key, ptype):
    """从 Parameter 对象构建单个 scalar 参数定义。"""
    if ptype == "continuous":
        return {"key": key, "type": "continuous",
                "lower": float(param.lower), "upper": float(param.upper),
                "default": float(param.value)}
    else:
        return {"key": key, "type": "categorical",
                "choices": list(param.choices), "default": str(param.value)}


def _build_list_def(param, index, key, ptype):
    """从 Parameter 对象的列表元素构建单个参数定义。"""
    if ptype == "continuous":
        return {"key": key, "type": "continuous",
                "lower": float(param.lower[index]), "upper": float(param.upper[index]),
                "default": float(param.value[index])}
    else:
        val = param.value[index] if isinstance(param.value, list) else param.value
        return {"key": key, "type": "categorical",
                "choices": list(param.choices), "default": str(val)}


def _is_constant_def(d):
    """判断参数定义是否为常量（上下限相同或仅1个选项）。"""
    if d["type"] == "continuous":
        return d["lower"] == d["upper"]
    elif d["type"] == "categorical":
        return len(d["choices"]) <= 1
    return False


def _build_peripheral_defs_from_yaml():
    """
    从YAML配置文件动态构建外围电路参数定义，自动过滤上下限相同的常量。
    Build peripheral param defs from YAML configs, filtering out constants
    where upper == lower (continuous) or single-choice (categorical).

    Returns:
        (variable_defs, constant_defs): 变量定义列表和常量定义列表
    """
    sram_config = _load_sram_config_from_yaml()
    all_defs = []

    # --- Column Mux (scalar params) ---
    mux = sram_config.column_mux
    for param_name, key, ptype in [
        ("pmos_width", "mux_p_width", "continuous"),
        ("nmos_width", "mux_n_width", "continuous"),
        ("length",     "mux_length",  "continuous"),
        ("pmos_model", "mux_p_model", "categorical"),
        ("nmos_model", "mux_n_model", "categorical"),
    ]:
        all_defs.append(_build_scalar_def(mux.get_parameter(param_name), key, ptype))

    # --- Sense Amp (scalar params) ---
    sa = sram_config.senseamp
    for param_name, key, ptype in [
        ("pmos_width", "sa_p_width", "continuous"),
        ("nmos_width", "sa_n_width", "continuous"),
        ("length",     "sa_length",  "continuous"),
        ("pmos_model", "sa_p_model", "categorical"),
        ("nmos_model", "sa_n_model", "categorical"),
    ]:
        all_defs.append(_build_scalar_def(sa.get_parameter(param_name), key, ptype))

    # --- Wordline Driver (list + scalar params) ---
    wld = sram_config.wordline_driver
    # pmos_width: list [nand_p, inv_p]
    pw = wld.get_parameter("pmos_width")
    for i, key in enumerate(["wld_nand_p_width", "wld_inv_p_width"]):
        all_defs.append(_build_list_def(pw, i, key, "continuous"))
    # nmos_width: list [nand_n, inv_n]
    nw = wld.get_parameter("nmos_width")
    for i, key in enumerate(["wld_nand_n_width", "wld_inv_n_width"]):
        all_defs.append(_build_list_def(nw, i, key, "continuous"))
    # length: scalar
    all_defs.append(_build_scalar_def(wld.get_parameter("length"), "wld_length", "continuous"))
    # pmos_model: list [nand_p, inv_p]
    pm = wld.get_parameter("pmos_model")
    for i, key in enumerate(["wld_nand_p_model", "wld_inv_p_model"]):
        all_defs.append(_build_list_def(pm, i, key, "categorical"))
    # nmos_model: list [nand_n, inv_n]
    nm = wld.get_parameter("nmos_model")
    for i, key in enumerate(["wld_nand_n_model", "wld_inv_n_model"]):
        all_defs.append(_build_list_def(nm, i, key, "categorical"))

    # --- Precharge (scalar params, PMOS only) ---
    prc = sram_config.precharge
    for param_name, key, ptype in [
        ("pmos_width", "prc_p_width", "continuous"),
        ("length",     "prc_length",  "continuous"),
        ("pmos_model", "prc_p_model", "categorical"),
    ]:
        all_defs.append(_build_scalar_def(prc.get_parameter(param_name), key, ptype))

    # 分离变量和常量 / Separate variables from constants
    variable_defs = [d for d in all_defs if not _is_constant_def(d)]
    constant_defs = [d for d in all_defs if _is_constant_def(d)]

    if constant_defs:
        const_keys = [d["key"] for d in constant_defs]
        print(f"[PeripheralDefs] 以下参数上下限相同，视为常量，不纳入优化: {const_keys}")

    return variable_defs, constant_defs


# 尝试从YAML动态构建；失败则使用硬编码后备
# Try to build from YAML; fall back to hardcoded defaults on failure
try:
    PERIPHERAL_PARAM_DEFS, PERIPHERAL_CONSTANT_DEFS = _build_peripheral_defs_from_yaml()
except Exception as _e:
    print(f"[PeripheralDefs] 从YAML构建失败 ({_e})，使用硬编码默认定义")
    PERIPHERAL_PARAM_DEFS = _MUX_PARAM_DEFS_FALLBACK + _SA_PARAM_DEFS_FALLBACK + _WLD_PARAM_DEFS_FALLBACK
    PERIPHERAL_CONSTANT_DEFS = []

# ---- WLD 参数已加入优化变量（不再固定为常量）----
# WLD parameters are now included in the optimization search space.

# ---- 降维：将 Column MUX 参数从优化变量移入常量（固定为 YAML 默认值）----
_MUX_PREFIX = "mux_"
_mux_vars = [d for d in PERIPHERAL_PARAM_DEFS if d["key"].startswith(_MUX_PREFIX)]
PERIPHERAL_PARAM_DEFS = [d for d in PERIPHERAL_PARAM_DEFS if not d["key"].startswith(_MUX_PREFIX)]
PERIPHERAL_CONSTANT_DEFS = PERIPHERAL_CONSTANT_DEFS + _mux_vars
if _mux_vars:
    print(f"[PeripheralDefs] MUX 降维: 将 {[d['key'] for d in _mux_vars]} 固定为默认值，不参与优化")

# 外围电路参数 flat key 列表（仅变量，用于优化维度）
PERIPHERAL_CONTINUOUS_KEYS = [d["key"] for d in PERIPHERAL_PARAM_DEFS if d["type"] == "continuous"]
PERIPHERAL_CATEGORICAL_KEYS = [d["key"] for d in PERIPHERAL_PARAM_DEFS if d["type"] == "categorical"]
# ALL_KEYS 包含变量+常量，用于 CSV 记录（确保 CSV 列完整）
PERIPHERAL_ALL_KEYS = [d["key"] for d in PERIPHERAL_PARAM_DEFS] + [d["key"] for d in PERIPHERAL_CONSTANT_DEFS]
# 常量 key 列表（仅用于注入固定值）
PERIPHERAL_CONSTANT_KEYS = [d["key"] for d in PERIPHERAL_CONSTANT_DEFS]


class CompositeSRAMParameterSpace:
    """
    Composite parameter space that includes bitcell + peripheral circuits.
    复合参数空间，包含 bitcell + 外围电路（column mux, sense amp, wordline driver）。

    Normalizes all parameters to [0,1] range. The first N dimensions are bitcell
    parameters (same as ModifiedSRAMParameterSpace), followed by peripheral dims.
    """

    def __init__(
        self,
        config_path: str = "config_sram.yaml",
        cell_yaml_path: Optional[Union[str, Path]] = None,
    ):
        # Bitcell base space
        self.bitcell_space = ModifiedSRAMParameterSpace(config_path, cell_yaml_path=cell_yaml_path)
        self.bitcell_dim = self.bitcell_space.dim

        # Build peripheral parameter info (仅变量维度参与优化)
        self.peripheral_defs = PERIPHERAL_PARAM_DEFS          # 变量参数
        self.peripheral_constant_defs = PERIPHERAL_CONSTANT_DEFS  # 常量参数
        self.peripheral_dim = len(self.peripheral_defs)

        # Total dimension (仅变量参数参与优化)
        self.total_dim = self.bitcell_dim + self.peripheral_dim

        # Build combined bounds: all [0, 1]
        lower = torch.zeros(self.total_dim)
        upper = torch.ones(self.total_dim)
        self.bounds = torch.stack([lower, upper])  # shape: (2, total_dim)

        # Expose param_info for compatibility with get_default_normalized_vector
        self.param_info = self.bitcell_space.param_info

        # Legacy attributes
        self._setup_legacy_attributes()

        if self.peripheral_constant_defs:
            print(f"[CompositeSRAMParameterSpace] 优化维度={self.total_dim} "
                  f"(bitcell={self.bitcell_dim}, peripheral变量={self.peripheral_dim}, "
                  f"peripheral常量={len(self.peripheral_constant_defs)})")

    @property
    def dim(self):
        """Number of normalised search dimensions, as JointParameterSpace reports."""
        return self.total_dim

    def _setup_legacy_attributes(self):
        """Forward legacy attributes from the bitcell space."""
        for attr in ("base_pd_width", "base_pu_width", "base_pg_width", "base_length_nm"):
            if hasattr(self.bitcell_space, attr):
                setattr(self, attr, getattr(self.bitcell_space, attr))

    def convert_params(self, x):
        """
        Convert normalized [0,1] vector to actual parameter dict.
        前 bitcell_dim 维 -> bitcell 参数，后 peripheral_dim 维 -> 外围电路变量参数。
        常量参数自动以固定值注入（不占优化维度）。
        """
        vals = _validate_normalized_vector(x, self.dim, self.__class__.__name__)

        # --- Bitcell params ---
        bc_x = vals[:self.bitcell_dim]
        params = self.bitcell_space.convert_params(bc_x)

        # --- Peripheral variable params (仅变量参数从优化向量取值) ---
        periph_x = vals[self.bitcell_dim:]
        for i, pdef in enumerate(self.peripheral_defs):
            val = float(periph_x[i])

            if pdef["type"] == "continuous":
                actual = pdef["lower"] + val * (pdef["upper"] - pdef["lower"])
                params[pdef["key"]] = float(actual)
            elif pdef["type"] == "categorical":
                choices = pdef["choices"]
                if val > 1.0:
                    idx = int(val)
                else:
                    idx = int(val * len(choices))
                idx = max(0, min(idx, len(choices) - 1))
                params[pdef["key"]] = choices[idx]

        # --- Peripheral constant params (常量参数直接注入默认值) ---
        for cdef in self.peripheral_constant_defs:
            params[cdef["key"]] = cdef["default"]

        return params

    def get_default_normalized_vector(self):
        """
        Return default normalized vector for the composite space.
        返回复合空间的默认归一化向量。
        """
        # Bitcell defaults
        bc_defaults = get_default_normalized_vector(self.bitcell_space)

        # Peripheral defaults
        periph_defaults = []
        for pdef in self.peripheral_defs:
            if pdef["type"] == "continuous":
                rng = pdef["upper"] - pdef["lower"]
                if rng > 0:
                    periph_defaults.append((pdef["default"] - pdef["lower"]) / rng)
                else:
                    periph_defaults.append(0.5)
            elif pdef["type"] == "categorical":
                choices = pdef["choices"]
                if pdef["default"] in choices:
                    idx = choices.index(pdef["default"])
                else:
                    idx = 0
                if len(choices) > 1:
                    periph_defaults.append((idx + 0.01) / float(len(choices)))
                else:
                    periph_defaults.append(0.0)

        return list(bc_defaults) + periph_defaults

    def get_physical_bounds(self):
        """Forward to bitcell space for legacy compatibility."""
        return self.bitcell_space.get_physical_bounds()

    def print_params(self, params):
        """Print all parameters."""
        print("Parameters / 参数:")
        for key, value in params.items():
            print(f"  {key}: {value}")


def apply_params_to_sram_config(sram_config, params):
    """
    Apply both bitcell and peripheral parameters to a loaded SRAM_CONFIG instance.
    将 bitcell 和外围电路参数写入已加载的 SRAM_CONFIG 实例。

    This function is the single point of truth for writing optimized parameters
    back into the SRAM configuration before simulation.
    """
    # --- Bitcell (sram_6t_cell) ---
    if "pu_width" in params:
        sram_config.sram_6t_cell.pmos_width.value = float(params["pu_width"])
    if "pd_width" in params:
        sram_config.sram_6t_cell.nmos_width.value[0] = float(params["pd_width"])
    if "pg_width" in params:
        sram_config.sram_6t_cell.nmos_width.value[1] = float(params["pg_width"])
    if "length" in params:
        sram_config.sram_6t_cell.length.value = float(params["length"])
    if params.get("pmos_model_name"):
        pmos_model = params["pmos_model_name"]
        if pmos_model in sram_config.sram_6t_cell.pmos_model.choices:
            sram_config.sram_6t_cell.pmos_model.value = pmos_model
    pd_model = params.get("pd_model_name") or params.get("pd_model")
    pg_model = params.get("pg_model_name") or params.get("pg_model")
    if not pd_model and not pg_model:
        legacy_nmos_model = params.get("nmos_model_name")
        pd_model = pg_model = legacy_nmos_model

    nmos_models = sram_config.sram_6t_cell.nmos_model.value
    if not isinstance(nmos_models, list):
        nmos_models = list(nmos_models) if isinstance(nmos_models, tuple) else [nmos_models, nmos_models]
        sram_config.sram_6t_cell.nmos_model.value = nmos_models
    while len(nmos_models) < 2:
        nmos_models.append(nmos_models[0] if nmos_models else "NMOS_VTG")
    if pd_model in sram_config.sram_6t_cell.nmos_model.choices:
        nmos_models[0] = pd_model
    if pg_model in sram_config.sram_6t_cell.nmos_model.choices:
        nmos_models[1] = pg_model

    # --- Column Mux ---
    if "mux_p_width" in params:
        sram_config.column_mux.pmos_width.value = float(params["mux_p_width"])
    if "mux_n_width" in params:
        sram_config.column_mux.nmos_width.value = float(params["mux_n_width"])
    if "mux_length" in params:
        sram_config.column_mux.length.value = float(params["mux_length"])
    if params.get("mux_p_model"):
        if params["mux_p_model"] in sram_config.column_mux.pmos_model.choices:
            sram_config.column_mux.pmos_model.value = params["mux_p_model"]
    if params.get("mux_n_model"):
        if params["mux_n_model"] in sram_config.column_mux.nmos_model.choices:
            sram_config.column_mux.nmos_model.value = params["mux_n_model"]

    # --- Sense Amplifier ---
    if "sa_p_width" in params:
        sram_config.senseamp.pmos_width.value = float(params["sa_p_width"])
    if "sa_n_width" in params:
        sram_config.senseamp.nmos_width.value = float(params["sa_n_width"])
    if "sa_length" in params:
        sram_config.senseamp.length.value = float(params["sa_length"])
    if params.get("sa_p_model"):
        if params["sa_p_model"] in sram_config.senseamp.pmos_model.choices:
            sram_config.senseamp.pmos_model.value = params["sa_p_model"]
    if params.get("sa_n_model"):
        if params["sa_n_model"] in sram_config.senseamp.nmos_model.choices:
            sram_config.senseamp.nmos_model.value = params["sa_n_model"]

    # --- Wordline Driver ---
    if "wld_nand_p_width" in params:
        wld_pvals = sram_config.wordline_driver.pmos_width.value
        if isinstance(wld_pvals, list):
            wld_pvals[0] = float(params["wld_nand_p_width"])
        else:
            sram_config.wordline_driver.pmos_width.value = float(params["wld_nand_p_width"])
    if "wld_inv_p_width" in params:
        wld_pvals = sram_config.wordline_driver.pmos_width.value
        if isinstance(wld_pvals, list) and len(wld_pvals) > 1:
            wld_pvals[1] = float(params["wld_inv_p_width"])
    if "wld_nand_n_width" in params:
        wld_nvals = sram_config.wordline_driver.nmos_width.value
        if isinstance(wld_nvals, list):
            wld_nvals[0] = float(params["wld_nand_n_width"])
        else:
            sram_config.wordline_driver.nmos_width.value = float(params["wld_nand_n_width"])
    if "wld_inv_n_width" in params:
        wld_nvals = sram_config.wordline_driver.nmos_width.value
        if isinstance(wld_nvals, list) and len(wld_nvals) > 1:
            wld_nvals[1] = float(params["wld_inv_n_width"])
    if "wld_length" in params:
        sram_config.wordline_driver.length.value = float(params["wld_length"])
    if params.get("wld_nand_p_model"):
        wld_pm = sram_config.wordline_driver.pmos_model.value
        if isinstance(wld_pm, list):
            if params["wld_nand_p_model"] in sram_config.wordline_driver.pmos_model.choices:
                wld_pm[0] = params["wld_nand_p_model"]
    if params.get("wld_inv_p_model"):
        wld_pm = sram_config.wordline_driver.pmos_model.value
        if isinstance(wld_pm, list) and len(wld_pm) > 1:
            if params["wld_inv_p_model"] in sram_config.wordline_driver.pmos_model.choices:
                wld_pm[1] = params["wld_inv_p_model"]
    if params.get("wld_nand_n_model"):
        wld_nm = sram_config.wordline_driver.nmos_model.value
        if isinstance(wld_nm, list):
            if params["wld_nand_n_model"] in sram_config.wordline_driver.nmos_model.choices:
                wld_nm[0] = params["wld_nand_n_model"]
    if params.get("wld_inv_n_model"):
        wld_nm = sram_config.wordline_driver.nmos_model.value
        if isinstance(wld_nm, list) and len(wld_nm) > 1:
            if params["wld_inv_n_model"] in sram_config.wordline_driver.nmos_model.choices:
                wld_nm[1] = params["wld_inv_n_model"]

    # --- Precharge ---
    if "prc_p_width" in params:
        sram_config.precharge.pmos_width.value = float(params["prc_p_width"])
    if "prc_length" in params:
        sram_config.precharge.length.value = float(params["prc_length"])
    if params.get("prc_p_model"):
        if params["prc_p_model"] in sram_config.precharge.pmos_model.choices:
            sram_config.precharge.pmos_model.value = params["prc_p_model"]


def _optimization_context(cfg, w_rc):
    mode = resolve_equivalent(getattr(cfg, 'equivalent', None)).mode
    return physical_context(w_rc, real_cell_mode=mode, interconnect=getattr(cfg, 'interconnect', None))


@lru_cache(maxsize=64)
def _baseline_sizes(rows, cols, mux, w_rc, configuration_stamp):
    """Cache a baseline before any candidate is applied; never run sizing SPICE here."""
    cfg = _load_sram_config_from_yaml()
    cfg.global_config.num_rows, cfg.global_config.num_cols = rows, cols
    return resolve_driver_sizes(cfg, mux=mux, physical_context=_optimization_context(cfg.global_config, w_rc))


@lru_cache(maxsize=64)
def _baseline_timing(sizes, w_rc, configuration_stamp):
    cfg = _load_sram_config_from_yaml()
    cfg.global_config.num_rows, cfg.global_config.num_cols = sizes.rows, sizes.cols
    return resolve_timing(cfg, sizes, _optimization_context(cfg.global_config, w_rc))


@lru_cache(maxsize=64)
def _baseline_read_delay(
    rows, cols, choose_mux, w_rc, corner, vdd, temperature, real_cell_mode, configuration_stamp
):
    """Measure and cache the nominal baseline read delay once per array/PVT context."""
    cfg = _load_sram_config_from_yaml()
    default_mode = resolve_equivalent(getattr(cfg.global_config, 'equivalent', None)).mode
    default_vdd = float(cfg.global_config.vdd)
    cfg.global_config.num_rows, cfg.global_config.num_cols = rows, cols
    cfg.global_config.vdd = vdd
    cfg.global_config.temperature = temperature
    cfg.global_config.equivalent = {'mode': real_cell_mode}
    ctx = _optimization_context(cfg.global_config, w_rc)
    if real_cell_mode == default_mode and vdd == default_vdd:
        sizes = _baseline_sizes(rows, cols, choose_mux, w_rc, configuration_stamp)
        timing = _baseline_timing(sizes, w_rc, configuration_stamp)
    else:
        sizes = resolve_driver_sizes(cfg, mux=choose_mux, physical_context=ctx)
        timing = resolve_timing(cfg, sizes, context=ctx)
    with tempfile.TemporaryDirectory(prefix='openyield_baseline_read_') as tmp_dir:
        mc_testbench = Sram6TCoreMcTestbench(
            cfg,
            sram_cell_type='SRAM_6T_CELL',
            w_rc=w_rc,
            pi_res=100 @ u_Ohm,
            pi_cap=0.001 @ u_pF,
            vth_std=0.05,
            custom_mc=False,
            variation_mode='nominal',
            sweep_cell=False,
            sweep_precharge=False,
            sweep_senseamp=False,
            sweep_wordlinedriver=False,
            sweep_columnmux=False,
            sweep_writedriver=False,
            sweep_decoder=False,
            corner=corner,
            choose_columnmux=choose_mux,
            driver_sizes=sizes,
            timing_config=timing,
            q_init_val=0,
            sim_path=tmp_dir,
        )
        r_delay, _, _, _ = mc_testbench.run_mc_simulation(
            operation='read',
            target_row=rows - 1,
            target_col=cols - 1,
            mc_runs=1,
            temperature=temperature,
            vars=None,
        )
    read_delay = float(r_delay[0]) if isinstance(r_delay, (np.ndarray, list, tuple)) else float(r_delay)
    if not np.isfinite(read_delay) or read_delay <= 0:
        raise ValueError('Baseline read delay calibration returned an invalid delay')
    return read_delay


class BaselineCalibrationError(ValueError):
    """The untouched YAML design of an array context could not be simulated."""


# Calibration failures by context; ``lru_cache`` does not cache exceptions,
# so without this every revisit of a broken architecture would re-simulate.
_FAILED_BASELINES = {}


def default_delay_limits(rows, cols, *, choose_mux=False, w_rc=False, corner=None,
                         temperature=None, real_cell_mode=None, read_budget=0.0):
    """Return ``(read_limit, write_limit, baseline_read)`` in seconds for one array context.

    The read limit is ``_DEFAULT_READ_DELAY_MARGIN`` times the nominal read
    delay of the untouched YAML design in the same array, mux, RC, corner,
    temperature, and equivalent mode (one cached simulation per context),
    capped at ``read_budget`` when positive.  The write limit is
    ``metrics.delay.upper[1]`` from global.yaml.  A failed baseline raises
    ``BaselineCalibrationError`` (a ``ValueError``) so an optimizer stops
    before spending its budget; the failure is cached per context.
    """
    cfg = _load_sram_config_from_yaml()
    gcfg = cfg.global_config
    corner = gcfg.corner if corner is None else corner
    temperature = float(gcfg.temperature if temperature is None else temperature)
    if real_cell_mode is None:
        real_cell_mode = resolve_equivalent(getattr(gcfg, 'equivalent', None)).mode
    _, write_limit = map(float, gcfg.metrics.delay.upper)
    context = (int(rows), int(cols), bool(choose_mux), bool(w_rc), corner, float(gcfg.vdd),
               temperature, int(real_cell_mode), _configuration_stamp())
    if context in _FAILED_BASELINES:
        raise BaselineCalibrationError(_FAILED_BASELINES[context])
    try:
        baseline_read = _baseline_read_delay(*context)
    except Exception as exc:
        message = (f'Baseline read-delay calibration failed for {rows}x{cols} (mux={bool(choose_mux)}, '
                   f'w_rc={bool(w_rc)}, corner={corner}, T={temperature}, mode={int(real_cell_mode)}): {exc}')
        _FAILED_BASELINES[context] = message
        raise BaselineCalibrationError(message) from exc
    read_limit = baseline_read * _DEFAULT_READ_DELAY_MARGIN
    if read_budget and float(read_budget) > 0:
        read_limit = min(read_limit, float(read_budget))
    return read_limit, write_limit, baseline_read


def delay_slacks(read_delay, write_delay, read_limit, write_limit):
    """Signed relative slacks ``[read, write]``; zero or negative when a delay meets its limit."""
    return [read_delay / read_limit - 1.0, write_delay / write_limit - 1.0]


def delay_constraints(read_delay, write_delay, read_limit, write_limit):
    """Relative violations ``[read, write]``; zero when a delay meets its limit."""
    return [max(0.0, slack) for slack in delay_slacks(read_delay, write_delay, read_limit, write_limit)]


def _configuration_stamp():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted((root / 'sram_compiler/config_yaml').glob('*.yaml')):
        digest.update(path.read_bytes())
    for path in sorted((root / 'tran_models').glob('*.spice')):
        digest.update(path.read_bytes())
    for path in sorted((root / 'sram_compiler/sizing').glob('*.json')):
        digest.update(path.read_bytes())
    global_config = yaml.safe_load((root / 'sram_compiler/config_yaml/global.yaml').read_text())
    for group in ('sizing', 'timing'):
        options = global_config.get(group, {})
        if isinstance(options, dict):
            for name in ('lookup', 'table'):
                if options.get(name):
                    path = Path(options[name])
                    if not path.is_absolute():
                        path = root / path
                    if path.exists():
                        digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluate_sram(params, timeout=120, driver_sizes=None, timing_config=None, delay_limits=None):
    """
    Evaluate an SRAM candidate. Optional (read, write) delay limits are in seconds.
    """
    sram_config = _load_sram_config_from_yaml()
    num_rows, num_cols = int(params.get('num_rows', 32)), int(params.get('num_cols', 1))
    choose_mux = bool(params.get('choose_columnmux', False))
    sram_config.global_config.num_rows = num_rows
    sram_config.global_config.num_cols = num_cols
    w_rc = bool(params.get('w_rc', False))
    ctx = _optimization_context(sram_config.global_config, w_rc)
    cell_type = 'SRAM_6T_CELL'
    auto_sizes = driver_sizes is None
    stamp = _configuration_stamp() if auto_sizes else None
    if auto_sizes:
        driver_sizes = _baseline_sizes(num_rows, num_cols, choose_mux, w_rc, stamp)
        # Validate the untouched baseline before a peripheral change can replace it.
        driver_sizes.validate_for(sram_config, cell_type, choose_mux, ctx)

    apply_params_to_sram_config(sram_config, params)
    if auto_sizes and not driver_sizes.matches_periphery(sram_config):
        driver_sizes = resolve_driver_sizes(sram_config, mux=choose_mux, physical_context=ctx)
    elif auto_sizes and timing_config is None:
        timing_config = _baseline_timing(driver_sizes, w_rc, stamp)

    driver_sizes.validate_for(sram_config, cell_type, choose_mux, ctx)
    if timing_config is None:
        timing_config = resolve_timing(sram_config, driver_sizes, context=ctx)
    if hasattr(timing_config, 'validate_for'):
        timing_config.validate_for(sram_config, driver_sizes)

    corner = params.get('corner', sram_config.global_config.corner)
    temperature = float(sram_config.global_config.temperature)
    real_cell_mode = resolve_equivalent(getattr(sram_config.global_config, 'equivalent', None)).mode
    baseline_read = None
    if delay_limits is None:
        read_limit, write_limit, baseline_read = default_delay_limits(
            num_rows, num_cols, choose_mux=choose_mux, w_rc=w_rc, corner=corner,
            temperature=temperature, real_cell_mode=real_cell_mode,
            read_budget=getattr(timing_config, 'low_read', 0),
        )
    else:
        read_limit, write_limit = map(float, delay_limits)
        if not all(np.isfinite(limit) and limit > 0 for limit in (read_limit, write_limit)):
            raise ValueError('Read and write delay limits must be finite positive seconds')

    try:
        print(f"Starting SRAM evaluation with parameters: {params}")
        print(f"开始使用参数进行SRAM评估: {params}")
        start_time = time.time()

        # Set simulation parameters
        # 设置仿真参数
        num_mc = 1

        area = estimate_scaled_total_area(params, num_rows=num_rows, num_cols=num_cols,
                                          num_arrays=1, driver_sizes=driver_sizes)
        print(f"Estimated 6T SRAM cell area: {area*1e12:.2f} µm²")
        print(f"估算的6T SRAM单元面积: {area*1e12:.2f} µm²")

        # 优化场景下直接使用固定参数值（不用 sweep 模式，否则需要 param_sweep_models.data 文件）
        mc_testbench = Sram6TCoreMcTestbench(
            sram_config,
            sram_cell_type=cell_type,
            w_rc=w_rc,
            pi_res=100 @ u_Ohm,
            pi_cap=0.001 @ u_pF,
            vth_std=0.05,  # Process parameter variation is a percentage of its value in model lib
            custom_mc=False,  # Use your own process params?
            # num_mc = 1: the objective must be deterministic. The MC testbench now
            # defaults to per-device mismatch, where one unseeded sample is random.
            variation_mode='nominal',
            sweep_cell=False,        # 优化时参数由 sram_config 直接设置，无需 sweep
            sweep_precharge=False,
            sweep_senseamp=False,
            sweep_wordlinedriver=False,
            sweep_columnmux=False,
            sweep_writedriver=False,
            sweep_decoder=False,
            corner=corner,
            choose_columnmux=choose_mux,
            driver_sizes=driver_sizes,
            timing_config=timing_config,
            q_init_val=0,
            sim_path="sim",
        )

        print("Starting SRAM Monte Carlo simulation...")
        print("开始SRAM蒙特卡洛仿真...")

        try:
            # Run simulation directly
            # 直接运行仿真
            hold_snm = mc_testbench.run_mc_simulation(
                operation="hold_snm",
                target_row=num_rows - 1,
                target_col=num_cols - 1,
                mc_runs=num_mc,
                temperature=temperature,
                vars=None,
            )

            read_snm = mc_testbench.run_mc_simulation(
                operation="read_snm",
                target_row=num_rows - 1,
                target_col=num_cols - 1,
                mc_runs=num_mc,
                temperature=temperature,
                vars=None,
            )

            write_snm = mc_testbench.run_mc_simulation(
                operation="write_snm",
                target_row=num_rows - 1,
                target_col=num_cols - 1,
                mc_runs=num_mc,
                temperature=temperature,
                vars=None,
            )

            w_delay, w_pavg, w_pstc, w_pdyn = mc_testbench.run_mc_simulation(
                operation="write",
                target_row=num_rows - 1,
                target_col=num_cols - 1,
                mc_runs=num_mc,
                temperature=temperature,
                vars=None,
            )

            r_delay, r_pavg, r_pstc, r_pdyn = mc_testbench.run_mc_simulation(
                operation="read",
                target_row=num_rows - 1,
                target_col=num_cols - 1,
                mc_runs=num_mc,
                temperature=temperature,
                vars=None,
            )

            # Process simulation results
            # 处理仿真结果
            hold_snm_val = float(hold_snm[0]) if isinstance(hold_snm, np.ndarray) else float(hold_snm)
            read_snm_val = float(read_snm[0]) if isinstance(read_snm, np.ndarray) else float(read_snm)
            write_snm_val = float(write_snm[0]) if isinstance(write_snm, np.ndarray) else float(write_snm)
            min_snm = min(hold_snm_val, read_snm_val, write_snm_val)

            read_power = float(r_pavg[0]) if isinstance(r_pavg, np.ndarray) else float(r_pavg)
            write_power = float(w_pavg[0]) if isinstance(w_pavg, np.ndarray) else float(w_pavg)

            # Take absolute value of power
            # 取功耗的绝对值
            read_power = abs(read_power)
            write_power = abs(write_power)
            max_power = max(read_power, write_power)

            read_delay = float(r_delay[0]) if isinstance(r_delay, np.ndarray) else float(r_delay)
            write_delay = float(w_delay[0]) if isinstance(w_delay, np.ndarray) else float(w_delay)

            if not all(np.isfinite(value) and value > 0 for value in
                       (read_delay, write_delay, read_power, write_power, area)):
                raise ValueError('Simulation returned invalid delay, power or area')
            read_delay_feasible = read_delay <= read_limit
            write_delay_feasible = write_delay <= write_limit
            max_delay = max(read_delay, write_delay)
            if min_snm > 0 and max_power > 0 and area > 0 and max_delay > 0:
                merit = np.log10(min_snm / (max_power * np.sqrt(area) * max_delay))
            else:
                merit = -10.0  # Penalty value for invalid cases

            # Construct objectives (for multi-objective optimization)
            # 构建目标函数（用于多目标优化）
            # 4目标，全部最小化: [-SNM, power, area, delay]
            objectives = [-min_snm, max_power, area, max_delay]

            constraints = delay_constraints(read_delay, write_delay, read_limit, write_limit)

            # Construct detailed results
            # 构建详细结果
            result = {"hold_snm": hold_snm_val, "read_snm": read_snm_val, "write_snm": write_snm_val, "min_snm": min_snm, "read_power": read_power, "write_power": write_power, "max_power": max_power, "read_delay": read_delay, "write_delay": write_delay, "max_delay": max_delay, "area": area, "merit": merit, "read_delay_feasible": read_delay_feasible, "write_delay_feasible": write_delay_feasible}
            result['read_delay_limit'] = read_limit
            result['write_delay_limit'] = write_limit
            result['delay_slack'] = delay_slacks(read_delay, write_delay, read_limit, write_limit)
            result['constraint_violation'] = constraint_violation(constraints)
            result['feasible'] = result['constraint_violation'] == 0.0
            if baseline_read is not None:
                result['baseline_read_delay'] = baseline_read
            result['driver_sizes'] = driver_sizes.to_dict()
            result['timing'] = mc_testbench.timing_config.to_dict() if mc_testbench.timing_config else {'source': 'fixed', 't_period': float(mc_testbench.t_period)}

            end_time = time.time()
            print(f"Simulation completed successfully! Time taken: {end_time - start_time:.2f} seconds")
            print(f"仿真成功完成！用时: {end_time - start_time:.2f} 秒")
            print(f"SNM = {min_snm:.6f}, Power = {max_power:.6e}, Area = {area*1e12:.2f} µm², Merit = {merit:.6e}")

            return objectives, constraints, result, True

        except Exception as e:
            print(f"Error occurred during simulation: {str(e)}")
            print(f"仿真过程中发生错误: {str(e)}")
            traceback.print_exc()
            # 4目标惩罚值 (all minimized): [-SNM=0, power=10W, area=1e-3m², delay=10µs]
            objectives = [0.0, 10.0, 5e-6, 5e-8]
            constraints = [1.0, 1.0]  # Constraint violation
            return objectives, constraints, None, False

    except Exception as e:
        print(f"Error occurred during overall evaluation: {str(e)}")
        print(f"整体评估过程中发生错误: {str(e)}")
        traceback.print_exc()
        # 4目标惩罚值 (all minimized): [-SNM=0, power=10W, area=1e-3m², delay=10µs]
        objectives = [0.0, 10.0, 5e-6, 5e-8]
        constraints = [1.0, 1.0]  # Constraint violation
        return objectives, constraints, None, False


class BaseOptimizer:
    """
    Base optimizer class with a feasible-first incumbent.
    基础优化器类（可行解优先的最优解跟踪）

    ``initial_result`` and ``initial_params`` are accepted for compatibility;
    pass the evaluated initial design to ``seed_initial`` so it competes with
    the searched designs under the same rules.
    """

    def __init__(self, parameter_space, algorithm_name, num_objectives=4, num_constraints=2, initial_result=None, initial_params=None):
        self.parameter_space = parameter_space
        self.algorithm_name = algorithm_name
        self.bounds = parameter_space.bounds
        self.dim = self.bounds.shape[1]
        self.num_objectives = num_objectives
        self.num_constraints = num_constraints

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

    def seed_initial(self, params, constraints, result, success):
        """Let the already-evaluated initial design compete for the incumbent."""
        self.tracker.offer(params, constraints, result, success)

    def observe(self, x, objectives, constraints, result, success, iteration, source):
        """
        Record observation results
        记录观测结果
        """
        self.all_x.append(x)
        self.all_objectives.append(objectives)
        self.all_constraints.append(constraints)
        self.all_results.append(result)
        self.all_success.append(success)

        params = self.parameter_space.convert_params(torch.tensor(x, dtype=torch.float32))
        self.tracker.offer(params, constraints, result, success, x=x)
        if success and result:
            merit = result["merit"]
            self.all_merit.append(merit)
            self.iteration_history.append({"iteration": iteration, "merit": merit, "objectives": objectives, "constraints": constraints, "success": success, "source": source})
            self.best_history.append(self.best_merit)
