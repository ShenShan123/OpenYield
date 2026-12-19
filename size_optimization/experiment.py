"""Interactive joint architecture/sizing or fixed-configuration sizing search.

The historical ``TwoStageOptimizer`` name remains for compatibility. Its
standalone architecture search stage is no longer called; the entry point
offers a joint search or transistor sizing at five fixed array configurations.
The SRAM compiler enforces at most 512 rows and 256 columns.
"""

import os
import sys
import time
import math
import numpy as np
import torch
import random
import warnings
import csv
from pathlib import Path
import traceback
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROW_CHOICES = [16, 32, 64, 128, 256, 512]
COLUMN_CHOICES = [16, 32, 64, 128, 256]
TOTAL_BITS = 262144
output_cols = 64

# Import path handling
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# Import utilities
from size_optimization.exp_utils import (
    seed_set, create_directories, ModifiedSRAMParameterSpace, get_params_from_yaml,
    CompositeSRAMParameterSpace, apply_params_to_sram_config,
    PERIPHERAL_ALL_KEYS, get_composite_initial_params,
    BaselineCalibrationError, BestTracker, constraint_violation, default_delay_limits,
    delay_slacks, search_merit, _validate_normalized_vector, get_default_normalized_vector,
)
from utils import estimate_total_area, estimate_bitcell_area, estimate_array_area, estimate_scaled_array_area

# Import SRAM simulation modules
# 导入SRAM仿真模块
from PySpice.Unit import u_V, u_ns, u_Ohm, u_pF, u_A, u_mA
from sram_compiler.testbenches.sram_6t_core_MC_testbench import Sram6TCoreMcTestbench
from config import SRAM_CONFIG


def _normalize_model_fields(values: Dict[str, Any]) -> Dict[str, Any]:
    """Preserve separate PD/PG models while accepting legacy aliases."""
    normalized = dict(values)
    legacy_model = normalized.get("nmos_model_name", "")
    pd_model = normalized.get("pd_model_name") or normalized.get("pd_model") or legacy_model
    pg_model = normalized.get("pg_model_name") or normalized.get("pg_model") or legacy_model
    normalized["pd_model_name"] = pd_model
    normalized["pg_model_name"] = pg_model
    normalized["nmos_model_name"] = pd_model or pg_model or legacy_model
    return normalized


def _prepare_model_csv(path: Path, fields: List[str], *, need_last: bool = True) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Upgrade an existing CSV header without losing legacy rows."""
    expected_fields = list(fields)
    if not path.exists() or path.stat().st_size == 0:
        return expected_fields, None

    with open(path, "r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        existing_fields = [field for field in (reader.fieldnames or []) if field]
        effective_fields = expected_fields + [field for field in existing_fields if field not in expected_fields]
        if existing_fields == effective_fields:
            if not need_last:
                return effective_fields, None
            last_row = None
            for row in reader:
                last_row = row
            if last_row is not None and ("pd_model_name" in effective_fields or "pg_model_name" in effective_fields):
                last_row = _normalize_model_fields(last_row)
            return effective_fields, last_row
        rows = list(reader)

    normalized_rows = [_normalize_model_fields(row) for row in rows]
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=effective_fields)
        writer.writeheader()
        for row in normalized_rows:
            writer.writerow({field: row.get(field, "") for field in effective_fields})

    last_row = normalized_rows[-1] if normalized_rows else None
    return effective_fields, last_row


class ArchitectureConfigurationSpace:
    """
    Architecture configuration space for 32KB (262144-bit) SRAM
    32KB（262144 位）SRAM的架构配置空间
    """

    def __init__(self):
        self.total_bits = TOTAL_BITS
        self.row_choices = ROW_CHOICES
        self.column_choices = COLUMN_CHOICES
        self.max_rows = max(self.row_choices)
        self.max_cols = max(self.column_choices)
        self.min_rows = min(self.row_choices)
        self.min_cols = min(self.column_choices)
        self.valid_configs = self._generate_valid_configurations()

    def _generate_valid_configurations(self) -> List[Dict]:
        """
        Generate all valid architecture configurations
        生成所有有效的架构配置
        行列最小值不能小于2
        """
        valid_configs = []

        for rows in self.row_choices:
            for cols in self.column_choices:
                array_capacity = rows * cols

                # Check if total capacity can be achieved with integer number of arrays
                # 检查是否可以用整数个阵列实现总容量
                if self.total_bits % array_capacity == 0:
                    num_arrays = self.total_bits // array_capacity

                    config = {"rows": rows, "cols": cols, "num_arrays": num_arrays, "array_capacity": array_capacity, "total_capacity": self.total_bits}
                    valid_configs.append(config)

        print(f"Generated {len(valid_configs)} valid configurations (rows in {self.row_choices}, cols in {self.column_choices})")
        print(f"生成了 {len(valid_configs)} 个有效配置 (行={self.row_choices}, 列={self.column_choices})")

        return valid_configs

    def get_configuration(self, index: int) -> Dict:
        """
        Get configuration by index
        根据索引获取配置
        """
        if 0 <= index < len(self.valid_configs):
            return self.valid_configs[index]
        else:
            raise IndexError(f"Configuration index {index} out of range [0, {len(self.valid_configs)-1}]")

    def get_num_configurations(self) -> int:
        """
        Get total number of valid configurations
        获取有效配置的总数
        """
        return len(self.valid_configs)


class JointParameterSpace:
    def __init__(self, arch_space: ArchitectureConfigurationSpace, base_space: ModifiedSRAMParameterSpace):
        self.arch_space = arch_space
        self.base_space = base_space
        self.row_choices = arch_space.row_choices
        self.column_choices = arch_space.column_choices
        prefix = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
        self.bounds = torch.cat([prefix, base_space.bounds], dim=1)

    def convert_params(self, x):
        vals = _validate_normalized_vector(x, self.dim, self.__class__.__name__)
        row_idx = int(vals[0] * len(self.row_choices))
        col_idx = int(vals[1] * len(self.column_choices))
        row_idx = max(0, min(row_idx, len(self.row_choices) - 1))
        col_idx = max(0, min(col_idx, len(self.column_choices) - 1))
        rows = self.row_choices[row_idx]
        cols = self.column_choices[col_idx]
        params = self.base_space.convert_params(vals[2:])
        params["rows"] = rows
        params["cols"] = cols
        return params

    def get_default_normalized_vector(self, rows=16, cols=16):
        def _index_value(index, length):
            if length <= 1:
                return 0.0
            value = (index + 0.01) / float(length)
            if value >= 1.0:
                value = (length - 0.01) / float(length)
            return max(0.0, float(value))

        row_idx = self.row_choices.index(rows) if rows in self.row_choices else 0
        col_idx = self.column_choices.index(cols) if cols in self.column_choices else 0
        prefix = [
            _index_value(row_idx, len(self.row_choices)),
            _index_value(col_idx, len(self.column_choices)),
        ]
        return prefix + get_default_normalized_vector(self.base_space, rows=rows, cols=cols)

    @property
    def dim(self):
        return int(self.bounds.shape[1])

    def print_params(self, params):
        return self.base_space.print_params(params)


def evaluate_sram_with_config(params, num_rows, num_cols, num_arrays, timeout=120, *, stage_label="stage_eval", iteration_index=None, temperature=None, corner="TT", gen_unused_cells=True, real_cell_mode=None):
    """
    Execute SRAM evaluation with given parameters and specific row-column configuration
    使用给定参数和特定行列配置执行SRAM评估

    real_cell_mode 显式指定电路模式（0=全真实, 1=等效十字, 2=仅目标行, 3=仅目标列, 4=仅目标cell）。
    若为 None，则按旧的 gen_unused_cells 布尔参数映射：True→0（全真实）, False→1（等效十字）。
    """
    # 获取项目根目录路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 项目根目录为 size_optimization/ 的父目录，动态计算无需硬编码
    project_root = os.path.dirname(current_dir)

    # 兼容旧的 gen_unused_cells 布尔参数，默认映射为：True→0, False→1
    if real_cell_mode is None:
        real_cell_mode = 0 if gen_unused_cells else 1

    # 依据阶段标签确定仿真输出目录：sim/stage1 或 sim/stage2
    sim_subdir = "stage1" if str(stage_label).startswith("stage1") else "stage2" if str(stage_label).startswith("stage2") else str(stage_label)
    if str(stage_label).startswith("joint"):
        stage_parts = str(stage_label).split("/", 1)
        if len(stage_parts) > 1 and stage_parts[1]:
            sim_subdir = str(Path(sim_subdir) / stage_parts[1])
        sim_subdir = str(Path(sim_subdir) / f"r{num_rows}_c{num_cols}_a{num_arrays}")
    # 输出到绝对路径 /OpenYield/size_optimization/sim/<stage>
    sim_dir_path = Path(project_root) / "size_optimization" / "sim" / sim_subdir
    sim_dir_path.mkdir(parents=True, exist_ok=True)

    sram_config = SRAM_CONFIG()
    sram_config.load_all_configs(global_file=os.path.join(project_root, "sram_compiler/config_yaml/global.yaml"), circuit_configs={"SRAM_6T_CELL": os.path.join(project_root, "sram_compiler/config_yaml/sram_6t_cell.yaml"), "WORDLINEDRIVER": os.path.join(project_root, "sram_compiler/config_yaml/wordline_driver.yaml"), "PRECHARGE": os.path.join(project_root, "sram_compiler/config_yaml/precharge.yaml"), "COLUMNMUX": os.path.join(project_root, "sram_compiler/config_yaml/mux.yaml"), "SENSEAMP": os.path.join(project_root, "sram_compiler/config_yaml/sa.yaml"), "WRITEDRIVER": os.path.join(project_root, "sram_compiler/config_yaml/write_driver.yaml"), "DECODER": os.path.join(project_root, "sram_compiler/config_yaml/decoder.yaml")})

    # 修复：global.yaml 中 pdk_path_* 是相对路径，从 size_optimization/ 运行时会找不到文件。
    # 加载完 config 后立即将所有 pdk_path_* 转为绝对路径。
    for corner_suffix in ("TT", "FF", "SS", "FS", "SF"):
        attr = f"pdk_path_{corner_suffix}"
        rel = getattr(sram_config.global_config, attr, None)
        if rel and not os.path.isabs(rel):
            setattr(sram_config.global_config, attr, os.path.join(project_root, rel))

    try:
        print(f"Starting SRAM evaluation with {num_rows}x{num_cols} and fixed {output_cols}-bit output config")
        print(f"开始使用{num_rows}x{num_cols}, 固定{output_cols}位输出配置进行SRAM评估")

        def _write_and_load_params_csv():
            """将当前参数写入CSV并读取最新一行返回。"""
            # 将参数追踪CSV写入阶段化目录（与网表输出一致）
            sim_dir = sim_dir_path
            sim_dir.mkdir(parents=True, exist_ok=True)

            headers = [
                "timestamp",
                "stage",
                "iteration",
                "rows",
                "cols",
                "pu_width",
                "pd_width",
                "pg_width",
                "length",
                "pd_model_name",
                "pg_model_name",
                "pmos_model_name",
                "nmos_model_name",
            ] + list(PERIPHERAL_ALL_KEYS)
            timestamp = datetime.now().isoformat(timespec="seconds")
            model_params = _normalize_model_fields(params)
            row = {
                "timestamp": timestamp,
                "stage": stage_label,
                "iteration": "" if iteration_index is None else iteration_index,
                "rows": num_rows,
                "cols": num_cols,
                "pu_width": params.get("pu_width", 0.0),
                "pd_width": params.get("pd_width", 0.0),
                "pg_width": params.get("pg_width", 0.0),
                "length": params.get("length", 0.0),
                "pd_model_name": model_params["pd_model_name"],
                "pg_model_name": model_params["pg_model_name"],
                "pmos_model_name": params.get("pmos_model_name", ""),
                "nmos_model_name": model_params["nmos_model_name"],
            }
            row.update({k: params.get(k, "") for k in PERIPHERAL_ALL_KEYS})

            history_path = sim_dir / "transistor_params_history.csv"
            write_header = not history_path.exists() or history_path.stat().st_size == 0
            history_fields, _ = _prepare_model_csv(history_path, headers, need_last=False)
            with open(history_path, "a", newline="", encoding="utf-8") as f_hist:
                writer = csv.DictWriter(f_hist, fieldnames=history_fields)
                if write_header:
                    writer.writeheader()
                writer.writerow({field: row.get(field, "") for field in history_fields})

            latest_path = sim_dir / "transistor_params_latest.csv"
            with open(latest_path, "w", newline="", encoding="utf-8") as f_latest:
                writer = csv.DictWriter(f_latest, fieldnames=headers)
                writer.writeheader()
                writer.writerow(row)

            with open(latest_path, "r", newline="", encoding="utf-8") as f_latest:
                reader = csv.DictReader(f_latest)
                latest_row = next(reader)

            def _to_float(value):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return value

            latest_row = _normalize_model_fields(latest_row)
            result_dict = {
                "pu_width": _to_float(latest_row["pu_width"]),
                "pd_width": _to_float(latest_row["pd_width"]),
                "pg_width": _to_float(latest_row["pg_width"]),
                "length": _to_float(latest_row["length"]),
                "pd_model_name": latest_row["pd_model_name"],
                "pg_model_name": latest_row["pg_model_name"],
                "pmos_model_name": latest_row["pmos_model_name"],
                "nmos_model_name": latest_row["nmos_model_name"],
            }
            # Also read peripheral params from CSV if present
            for k in PERIPHERAL_ALL_KEYS:
                if k in latest_row and latest_row[k] != "":
                    result_dict[k] = _to_float(latest_row[k])
            return result_dict

        latest_params = _write_and_load_params_csv()
        params.update({k: v for k, v in latest_params.items() if v != ""})

        # CRITICAL: Update the SRAM configuration with the specified row/column counts
        # 关键：使用指定的行列数更新SRAM配置
        sram_config.global_config.num_rows = num_rows
        sram_config.global_config.num_cols = num_cols
        if temperature is None:
            temperature = getattr(sram_config.global_config, "temperature", 27)

        # CRITICAL: Update ALL transistor parameters (bitcell + peripheral) in sram_config
        # 关键：在创建testbench之前更新sram_config中所有晶体管参数（bitcell + 外围电路）
        apply_params_to_sram_config(sram_config, params)

        print(f"Updated SRAM config with parameters: pu={float(params['pu_width'])*1e9:.2f}nm, "
              f"pd={float(params['pd_width'])*1e9:.2f}nm, pg={float(params['pg_width'])*1e9:.2f}nm, "
              f"length={float(params['length'])*1e9:.2f}nm")
        print(f"已更新SRAM配置参数: pu={float(params['pu_width'])*1e9:.2f}nm, "
              f"pd={float(params['pd_width'])*1e9:.2f}nm, pg={float(params['pg_width'])*1e9:.2f}nm, "
              f"length={float(params['length'])*1e9:.2f}nm")
        # Print peripheral params if present
        if any(k in params for k in PERIPHERAL_ALL_KEYS):
            periph_info = ", ".join(f"{k}={params[k]}" for k in PERIPHERAL_ALL_KEYS if k in params)
            print(f"Peripheral params: {periph_info}")
            print(f"外围电路参数: {periph_info}")

        start_time = time.time()

        # Set simulation parameters
        # 设置仿真参数
        vdd = 1.0
        pdk_path = os.path.join(project_root, "tran_models/models_TT.spice")
        num_mc = 1

        # ── Pitch-scaling area model ──────────────────────────────────────
        # 列间距随 bitcell 宽度缩放，行间距随 bitcell 高度缩放
        # 外围电路开销随 SA/WLD/Precharge 晶体管宽度缩放
        sa_max_w  = max(params.get("sa_p_width", 0.54e-6),
                        params.get("sa_n_width", 0.27e-6))
        wld_max_w = max(params.get("wld_nand_p_width", 0.27e-6),
                        params.get("wld_inv_p_width",  0.27e-6),
                        params.get("wld_nand_n_width", 0.18e-6),
                        params.get("wld_inv_n_width",  0.09e-6))
        prc_max_w = params.get("prc_p_width", 0.27e-6)
        area = estimate_scaled_array_area(
            num_rows, num_cols, num_arrays,
            w_access=params.get("pg_width", 0.135e-6),
            w_pd=params.get("pd_width", 0.205e-6),
            w_pu=params.get("pu_width", 0.09e-6),
            l_transistor=params.get("length", 50e-9),
            sa_max_width=sa_max_w,
            wld_max_width=wld_max_w,
            prc_max_width=prc_max_w,
        )
        single_array_area = area / num_arrays

        mc_testbench = Sram6TCoreMcTestbench(
            sram_config,
            sram_cell_type="SRAM_6T_CELL",
            w_rc=True,
            pi_res=100 @ u_Ohm,
            pi_cap=0.001 @ u_pF,
            vth_std=0.05,
            custom_mc=False,
            sweep_cell=False,
            sweep_precharge=False,
            sweep_senseamp=False,
            sweep_wordlinedriver=False,
            sweep_columnmux=False,
            sweep_writedriver=False,
            sweep_decoder=False,
            corner=corner,
            choose_columnmux=False,  # 电路无MUX，多阵列延迟/功耗由惩罚项补偿
            real_cell_mode=real_cell_mode,  # 0=全真实,1=等效十字,2=仅目标行,3=仅目标列,4=仅目标cell
            q_init_val=0,
            sim_path=str(sim_dir_path),
            enable_mc=False,
        )

        # Delay limits for this array context: 1.20x the cached nominal read of the
        # untouched YAML design (capped at low_read) and global.yaml's write limit.
        # They apply to the simulated array delays, before the chip-select and mux
        # adders below. A failed calibration raises BaselineCalibrationError.
        read_limit, write_limit, baseline_read = default_delay_limits(
            num_rows, num_cols, choose_mux=False, w_rc=True, corner=corner,
            temperature=temperature, real_cell_mode=real_cell_mode,
            read_budget=getattr(mc_testbench.timing_config, "low_read", 0),
        )

        try:
            # Run simulation directly
            # 直接运行仿真
            if stage_label == "stage1":
                print("Running stage 1 simulation...")
            else:
                print("Running stage 2 simulation...")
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
            def get_float_value(sim_result):
                return float(sim_result[0]) if isinstance(sim_result, np.ndarray) else float(sim_result)

            if stage_label == "stage1":
                hold_snm_val = None
                read_snm_val = None
                write_snm_val = None
                min_snm = None
            else:
                hold_snm_val = get_float_value(hold_snm)
                read_snm_val = get_float_value(read_snm)
                write_snm_val = get_float_value(write_snm)
                min_snm = min(hold_snm_val, read_snm_val, write_snm_val)

            # 提取原始延迟标量
            raw_read_delay = float(r_delay[0]) if isinstance(r_delay, np.ndarray) else float(r_delay)
            raw_write_delay = float(w_delay[0]) if isinstance(w_delay, np.ndarray) else float(w_delay)

            # 计算片选信号延迟（以阵列数的对数上取整为解码级数）
            num_arrays_log2 = math.ceil(math.log2(num_arrays)) if num_arrays > 1 else 0
            cs_delay_adder = 4.167213500e-11 * num_arrays_log2
            mux_delay = 1.8e-10

            read_delay = raw_read_delay + cs_delay_adder + num_arrays_log2 * mux_delay + math.log2(max(1, num_cols // output_cols)) * mux_delay
            write_delay = raw_write_delay + cs_delay_adder

            if num_cols < output_cols:
                factor = output_cols // num_cols
                write_delay *= factor
                read_delay *= factor

            mux_power = 0.1e-6
            read_power = get_float_value(r_pstc) * num_arrays + get_float_value(r_pdyn)
            write_power = get_float_value(w_pstc) * num_arrays + get_float_value(w_pdyn)

            if num_arrays > 1:
                read_power += (num_arrays - 1) * num_arrays_log2 * mux_power + math.log2(max(1, num_cols // output_cols)) * mux_power

            if num_cols < output_cols:
                factor = output_cols // num_cols
                read_power += get_float_value(r_pdyn) * (factor - 1)
                write_power += get_float_value(w_pdyn) * (factor - 1)

            max_power = max(read_power, write_power)

            # A failed or non-physical simulated delay invalidates the evaluation
            # (checked before the adders, which would hide a -1 sentinel)
            # 仿真延迟无效（如 -1）时舍弃该解
            if not (np.isfinite(raw_read_delay) and np.isfinite(raw_write_delay)) or raw_read_delay <= 0 or raw_write_delay <= 0:
                print("Invalid delay detected (read/write = -1). Discarding this solution.")
                print("检测到无效延迟（读/写为 -1）。舍弃该解。")
                # 4目标惩罚值 (all minimized): [-SNM=0, power=10W, area=1e-3m², delay=10µs]
                objectives = [0.0, 10.0, 5e-6, 5e-8]
                constraints = [1.0, 1.0]  # Constraint violation
                return objectives, constraints, None, False

            delay_slack = delay_slacks(raw_read_delay, raw_write_delay, read_limit, write_limit)
            constraints = [max(0.0, slack) for slack in delay_slack]
            read_delay_feasible = raw_read_delay <= read_limit
            write_delay_feasible = raw_write_delay <= write_limit

            # Calculate FoM (Figure of Merit)
            # 计算FoM（品质因数）
            # Stage 1: FoM = log10(1 / (max_power * sqrt(area) * max_delay))
            # 阶段1: FoM = log10(1 / (max_power * sqrt(area) * max_delay))
            # Stage 2: FoM = log10(min_snm / (max_power * max_delay))
            # 阶段2: FoM = log10(min_snm / (max_power * max_delay))
            max_delay = max(read_delay, write_delay)
            if stage_label == "stage1":
                if max_power > 0 and area > 0 and max_delay > 0:
                    fom = np.log10(1 / (max_power * np.sqrt(area) * max_delay))
                else:
                    fom = -10.0  # Penalty value for invalid cases

                # Construct objectives (for multi-objective optimization)
                # 构建目标函数（用于多目标优化）
                objectives = [-max_power, -area]  # Maximize SNM, minimize power and area

            else:
                # Stage 2 FoM no longer includes area; uses min_snm numerator
                # 阶段2 FoM 不再包含面积项；使用 min_snm 作为分子
                if min_snm > 0 and max_power > 0 and max_delay > 0:
                    fom = np.log10(min_snm / (max_power * max_delay))
                else:
                    fom = -10.0  # Penalty value for invalid cases

                # Construct objectives (for multi-objective optimization)
                # 构建目标函数（用于多目标优化）
                # Stage 2: 4目标全部最小化 [-SNM, power, area, delay]
                objectives = [-min_snm, max_power, area, max_delay]

            # Construct detailed results
            # 构建详细结果
            result = {"hold_snm": hold_snm_val, "read_snm": read_snm_val, "write_snm": write_snm_val, "min_snm": min_snm, "read_power": read_power, "write_power": write_power, "max_power": max_power, "read_delay": read_delay, "write_delay": write_delay, "max_delay": max_delay, "area": area, "single_array_area": single_array_area, "fom": fom, "read_delay_feasible": read_delay_feasible, "write_delay_feasible": write_delay_feasible}

            # 补充阵列规模信息，供外部保存
            result.update(
                {
                    "num_rows": num_rows,
                    "num_cols": num_cols,
                    "capacity": num_rows * num_cols,
                    "aspect_ratio": (num_rows / num_cols) if num_cols else None,
                    "raw_read_delay": raw_read_delay,
                    "raw_write_delay": raw_write_delay,
                    "read_delay_limit": read_limit,
                    "write_delay_limit": write_limit,
                    "baseline_read_delay": baseline_read,
                    "delay_slack": delay_slack,
                    "constraint_violation": constraint_violation(constraints),
                    "feasible": constraint_violation(constraints) == 0.0,
                    "real_cell_mode": real_cell_mode,
                }
            )

            end_time = time.time()
            print(f"Simulation completed successfully! Time taken: {end_time - start_time:.2f} seconds")
            print(f"仿真成功完成！用时: {end_time - start_time:.2f} 秒")

            return objectives, constraints, result, True

        except BaselineCalibrationError:
            raise
        except Exception as e:
            print(f"Error occurred during simulation: {str(e)}")
            print(f"仿真过程中发生错误: {str(e)}")
            traceback.print_exc()
            # 4目标惩罚值 (all minimized): [-SNM=0, power=10W, area=1e-3m², delay=10µs]
            objectives = [0.0, 10.0, 5e-6, 5e-8]
            constraints = [1.0, 1.0]  # Constraint violation
            return objectives, constraints, None, False

    except BaselineCalibrationError:
        raise
    except Exception as e:
        print(f"Error in testbench setup: {str(e)}")
        print(f"测试平台设置错误: {str(e)}")
        traceback.print_exc()
        # 4目标惩罚值 (all minimized): [-SNM=0, power=10W, area=1e-3m², delay=10µs]
        objectives = [0.0, 10.0, 5e-6, 5e-8]
        constraints = [1.0, 1.0]  # Constraint violation
        return objectives, constraints, None, False


class SAOptimizer:
    """
    Simulated Annealing Optimizer
    模拟退火优化器
    """

    def __init__(self, evaluation_function, bounds=None, maximize=True):
        """
        Initialize SA optimizer
        初始化SA优化器

        Args:
            evaluation_function: Function to evaluate solutions
            bounds: Parameter bounds (for continuous optimization)
            maximize: Whether to maximize (True) or minimize (False) the objective
        """
        self.evaluation_function = evaluation_function
        self.bounds = bounds
        self.maximize = maximize
        self.best_solution = None
        self.best_value = float("-inf") if maximize else float("inf")
        self.history = []

    def _accept_probability(self, old_value, new_value, temperature):
        """
        Calculate acceptance probability for SA
        计算SA的接受概率
        """
        if self.maximize:
            if new_value > old_value:
                return 1.0
            else:
                return np.exp((new_value - old_value) / temperature)
        else:
            if new_value < old_value:
                return 1.0
            else:
                return np.exp((old_value - new_value) / temperature)

    def optimize_discrete(self, num_solutions, max_iter=100, T_max=1000, T_min=1e-7):
        """
        Optimize discrete solution space (for Stage 1)
        优化离散解空间（用于第一阶段）
        """
        print(f"Starting SA optimization for discrete space with {num_solutions} solutions")
        print(f"开始对包含{num_solutions}个解的离散空间进行SA优化")

        # Initialize with random solution
        current_solution = random.randint(0, num_solutions - 1)
        current_value, current_result = self.evaluation_function(current_solution)

        # Track best solution
        self.best_solution = current_solution
        self.best_value = current_value
        self.best_result = current_result

        # Temperature schedule
        T = T_max
        alpha = (T_min / T_max) ** (1.0 / max_iter)

        print(f"Initial solution: {current_solution}, value: {current_value:.6f}")
        print(f"初始解: {current_solution}, 值: {current_value:.6f}")

        for iteration in range(max_iter):
            # Generate neighbor solution
            neighbor_solution = random.randint(0, num_solutions - 1)
            neighbor_value, neighbor_result = self.evaluation_function(neighbor_solution)

            # Accept or reject
            accept_prob = self._accept_probability(current_value, neighbor_value, T)
            random_val = random.random()
            accepted = random_val < accept_prob

            if accepted:
                current_solution = neighbor_solution
                current_value = neighbor_value
                current_result = neighbor_result

                # Update best solution
                if (self.maximize and current_value > self.best_value) or (not self.maximize and current_value < self.best_value):
                    self.best_solution = current_solution
                    self.best_value = current_value
                    self.best_result = current_result
                    print(f"Iteration {iteration}: New best solution {self.best_solution}, value: {self.best_value:.6f}")
                    print(f"迭代 {iteration}: 新的最佳解 {self.best_solution}, 值: {self.best_value:.6f}")

            # Record history
            self.history.append({"iteration": iteration, "current_solution": current_solution, "current_value": current_value, "best_value": self.best_value, "temperature": T, "accepted": accepted})

            # Cool down
            T *= alpha

            if iteration % 10 == 0:
                print(f"Iteration {iteration}: T={T:.2e}, current_value={current_value:.6f}, best_value={self.best_value:.6f}")
                print(f"迭代 {iteration}: T={T:.2e}, 当前值={current_value:.6f}, 最佳值={self.best_value:.6f}")

        return self.best_solution, self.best_value, self.best_result

    def optimize_continuous(self, initial_solution, max_iter=100, T_max=1000, T_min=1e-7, arch_dims=0, arch_sigma=0.35):
        """
        Optimize continuous solution space (for Stage 2)
        优化连续解空间（用于第二阶段）
        arch_dims: 前 arch_dims 维为架构维度，使用更大的扰动步长 arch_sigma 以充分探索离散架构空间
        """
        print(f"Starting SA optimization for continuous space")
        print(f"开始连续空间的SA优化")

        # Initialize
        current_solution = np.array(initial_solution)
        current_value, current_result = self.evaluation_function(current_solution)

        # Track best solution
        self.best_solution = current_solution.copy()
        self.best_value = current_value
        self.best_result = current_result

        # Temperature schedule
        T = T_max
        alpha = (T_min / T_max) ** (1.0 / max_iter)

        print(f"Initial value: {current_value:.6f}")
        print(f"初始值: {current_value:.6f}")

        for iteration in range(max_iter):
            # Generate neighbor solution
            # 架构维度（前 arch_dims 维）使用更大扰动，确保能跨越离散槽边界（1/6≈0.167）
            perturbation = np.random.normal(0, 0.1, size=current_solution.shape)
            if arch_dims > 0:
                perturbation[:arch_dims] = np.random.normal(0, arch_sigma, size=arch_dims)
            neighbor_solution = current_solution + perturbation

            # Apply bounds if specified
            if self.bounds is not None:
                neighbor_solution = np.clip(neighbor_solution, self.bounds[0], self.bounds[1])

            neighbor_value, neighbor_result = self.evaluation_function(neighbor_solution)

            # Accept or reject
            accept_prob = self._accept_probability(current_value, neighbor_value, T)
            random_val = random.random()
            accepted = random_val < accept_prob

            if accepted:
                current_solution = neighbor_solution.copy()
                current_value = neighbor_value
                current_result = neighbor_result

                # Update best solution
                if (self.maximize and current_value > self.best_value) or (not self.maximize and current_value < self.best_value):
                    self.best_solution = current_solution.copy()
                    self.best_value = current_value
                    self.best_result = current_result
                    print(f"Iteration {iteration}: New best value: {self.best_value:.6f}")
                    print(f"迭代 {iteration}: 新的最佳值: {self.best_value:.6f}")

            # Record history
            self.history.append({"iteration": iteration, "current_value": current_value, "best_value": self.best_value, "temperature": T, "accepted": accepted})

            # Cool down
            T *= alpha

            if iteration % 10 == 0:
                print(f"Iteration {iteration}: T={T:.2e}, current_value={current_value:.6f}, best_value={self.best_value:.6f}")
                print(f"迭代 {iteration}: T={T:.2e}, 当前值={current_value:.6f}, 最佳值={self.best_value:.6f}")

        return self.best_solution, self.best_value, self.best_result




class TwoStageOptimizer:
    """
    Two-stage SRAM optimization
    二阶段SRAM优化
    """

    def __init__(self, seed=42, gen_unused_cells=True):
        """
        Initialize two-stage optimizer
        初始化二阶段优化器
        """
        # Set random seed
        seed_set(seed)
        self.seed = seed

        # Create directories
        create_directories()

        self.gen_unused_cells = gen_unused_cells

        # Initialize architecture configuration space
        self.arch_space = ArchitectureConfigurationSpace()

        # Initialize transistor parameter space (includes bitcell + peripheral circuits)
        self.param_space = CompositeSRAMParameterSpace()

        # Results storage
        self.stage1_results = {}
        self.stage2_results = {}
        self.joint_results = {}

        # Iteration history storage
        # 迭代历史存储
        self.stage1_iteration_history = []  # 阶段1每次迭代的详细信息
        self.stage2_iteration_history = []  # 阶段2每次迭代的详细信息
        self.joint_iteration_history = []
        self.joint_csv_tag = None

        print("Two-stage optimizer initialized")
        print("二阶段优化器已初始化")

    def _build_iteration_record(self, iteration_num, params, result, success, objectives, constraints, rows, cols, num_arrays):
        """Build a standardized iteration record dict for CSV logging."""
        record = {
            "iteration": iteration_num,
            "fom": (result.get("fom", -1e9) if success and result else -1e9),
            "success": success,
            "rows": rows,
            "cols": cols,
            "num_arrays": num_arrays,
        }
        if params:
            model_params = _normalize_model_fields(params)
            record.update({
                "pg_width": params.get("pg_width", 0),
                "pd_width": params.get("pd_width", 0),
                "pu_width": params.get("pu_width", 0),
                "length": params.get("length", 0),
                "pd_model_name": model_params["pd_model_name"],
                "pg_model_name": model_params["pg_model_name"],
                "nmos_model_name": model_params["nmos_model_name"],
                "pmos_model_name": params.get("pmos_model_name", ""),
            })
            for pk in PERIPHERAL_ALL_KEYS:
                record[pk] = params.get(pk, "")
        if success and result:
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
                "total_power": result.get("total_power", 0),
                "single_array_area": result.get("single_array_area", 0),
                "total_area": result.get("area", 0),
            })
        if objectives:
            for i, v in enumerate(objectives[:4]):
                record[f"objective_{i}"] = v
        if constraints:
            for i, v in enumerate(constraints[:2]):
                record[f"constraint_{i}"] = v
        return record

    def _append_iteration_csv(self, stage: str, record: Dict[str, Any], label: str = None):
        algorithm_dir = getattr(self, "current_algorithm", None) or "unknown"
        base_dir = Path(current_dir) / "experiment" / algorithm_dir
        base_dir.mkdir(parents=True, exist_ok=True)
        if label == "joint" and self.joint_csv_tag:
            filename = f"{stage}_iterations_live_joint_{self.joint_csv_tag}.csv"
        else:
            filename = f"{stage}_iterations_live.csv" if not label else f"{stage}_iterations_live_{label}.csv"
        path = base_dir / filename

        stage1_fields = [
            "seed",
            "iteration",
            "config_index",
            "rows",
            "cols",
            "num_arrays",
            "array_capacity",
            "fom",
            "min_snm",
            "hold_snm",
            "read_snm",
            "write_snm",
            "read_delay",
            "write_delay",
            "max_delay",
            "read_power",
            "write_power",
            "max_power",
            "total_power",
            "single_array_area",
            "total_area",
            "success",
        ]
        stage2_fields = [
            "seed",
            "iteration",
            "fom",
            "success",
            "rows",
            "cols",
            "num_arrays",
            "pg_width",
            "pd_width",
            "pu_width",
            "length",
            "pd_model_name",
            "pg_model_name",
            "nmos_model_name",
            "pmos_model_name",
        ] + list(PERIPHERAL_ALL_KEYS) + [
            "min_snm",
            "hold_snm",
            "read_snm",
            "write_snm",
            "read_delay",
            "write_delay",
            "max_delay",
            "read_power",
            "write_power",
            "max_power",
            "total_power",
            "single_array_area",
            "total_area",
            "objective_0",
            "objective_1",
            "objective_2",
            "objective_3",
            "constraint_0",
            "constraint_1",
        ]

        fields = stage1_fields if stage == "stage1" else stage2_fields
        if not record.get("success", False):
            return
        record = _normalize_model_fields(record) if stage != "stage1" else dict(record)
        write_header = not path.exists() or path.stat().st_size == 0
        fields, last = _prepare_model_csv(path, fields)
        key_fields = ["pg_width", "pd_width", "pu_width", "length", "pd_model_name", "pg_model_name", "nmos_model_name", "pmos_model_name", "fom", "max_delay", "max_power"]
        dedupe = False
        if last is not None:
            try:
                dedupe = all(str(record.get(k, "")) == str(last.get(k, "")) for k in key_fields if k in fields)
            except Exception:
                dedupe = False
        if dedupe:
            return
        record.setdefault("seed", getattr(self, "seed", None))
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                writer.writeheader()
            row = {k: record.get(k, "") for k in fields}
            writer.writerow(row)

    def _calculate_timeout(self, rows, cols, base_timeout=120):
        """
        Calculate dynamic timeout based on configuration size
        根据配置大小计算动态超时时间

        Args:
            rows: Number of rows
            cols: Number of columns
            base_timeout: Base timeout in seconds (default 120)

        Returns:
            Calculated timeout in seconds
        """
        # Calculate array size
        # 计算阵列大小
        array_size = rows * cols

        # Timeout scales with array size
        # For small arrays (< 1000 bits): use base timeout
        # For medium arrays (1000-10000 bits): scale by 1.5x
        # For large arrays (> 10000 bits): scale by 2.0x or more
        # 超时时间随阵列大小缩放
        # 小阵列 (< 1000 bits): 使用基础超时
        # 中等阵列 (1000-10000 bits): 缩放1.5倍
        # 大阵列 (> 10000 bits): 缩放2.0倍或更多

        if array_size < 1000:
            timeout = base_timeout
        elif array_size < 10000:
            # Linear scaling: 1.0 to 1.5x
            # 线性缩放：1.0到1.5倍
            scale = 1.0 + 0.5 * (array_size - 1000) / 9000
            timeout = int(base_timeout * scale)
        else:
            # For very large arrays, use more aggressive scaling
            # 对于非常大的阵列，使用更激进的缩放
            # Scale factor: 1.5 + (size - 10000) / 20000, capped at 3.0x
            # 缩放因子：1.5 + (大小 - 10000) / 20000，上限为3.0倍
            scale = min(1.5 + (array_size - 10000) / 20000, 3.0)
            timeout = int(base_timeout * scale)

        # Ensure minimum timeout
        # 确保最小超时时间
        timeout = max(timeout, base_timeout)

        return timeout



    def _plot_power_delay_pareto_from_records(self, records: List[Dict], output_png_path: str, title: str):
        """
        从给定记录列表绘制功耗-延时散点及极小帕累托前沿，保存到指定路径。
        """
        try:
            points: List[Tuple[float, float]] = []
            for rec in records:
                try:
                    if rec.get("success") and ("total_power" in rec) and ("max_delay" in rec):
                        pwr = float(rec["total_power"])
                        dly = float(rec["max_delay"])
                        if pwr > 0 and dly > 0:
                            points.append((pwr, dly))
                except Exception:
                    continue

            if not points:
                print(f"No valid points to plot Pareto frontier for {title}.")
                return

            frontier = self._compute_pareto_frontier(points)

            plt.figure(figsize=(8, 6))
            p_all = [p for p, d in points]
            d_all = [d for p, d in points]
            plt.scatter(p_all, d_all, s=24, c="tab:blue", alpha=0.6, label="All iterations")
            if frontier:
                p_f = [p for p, d in frontier]
                d_f = [d for p, d in frontier]
                plt.plot(p_f, d_f, "-o", color="tab:red", linewidth=2, markersize=4, label="Pareto frontier")
            plt.xlabel("Total Power (W)")
            plt.ylabel("Max Delay (s)")
            plt.title(title)
            plt.grid(True, alpha=0.3)
            plt.legend(loc="best")
            plt.tight_layout()

            out_path = Path(output_png_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(str(out_path), dpi=200)
            plt.close()
            print(f"Stage 2 Pareto plot saved: {out_path}")
        except Exception as e:
            print(f"Error while plotting Stage 2 Pareto frontier for {title}: {e}")

    def run_stage2_optimization_for_config(self, fixed_config: Dict, max_iter=400, algorithm="SA", config_file=None, label: str = None) -> Dict:
        """
        在指定架构配置下运行阶段2尺寸优化，并返回结果与本次迭代历史。
        同时生成该配置的功耗-延时帕累托图。
        """
        self.current_algorithm = algorithm
        # 局部迭代历史（不污染全局 self.stage2_iteration_history）
        local_history: List[Dict] = []
        stage2_iteration_counter = {"count": 0}
        # Feasible-first best over every evaluation, whatever the algorithm returns
        stage2_tracker = BestTracker()

        if label is None:
            label = f"r{fixed_config['rows']}_c{fixed_config['cols']}_a{fixed_config['num_arrays']}"

        def stage2_eval_fn_local(x, timeout=None):
            # 参数转换
            if isinstance(x, dict):
                params = x
            else:
                xv = np.array(x, dtype=float)
                params_tensor = torch.tensor(xv, dtype=torch.float32)
                params = self.param_space.convert_params(params_tensor)

            if timeout is None:
                timeout = self._calculate_timeout(fixed_config["rows"], fixed_config["cols"])

            objectives, constraints, result, success = evaluate_sram_with_config(
                params,
                fixed_config["rows"],
                fixed_config["cols"],
                fixed_config["num_arrays"],
                timeout=timeout,
                stage_label="stage2",
                iteration_index=stage2_iteration_counter["count"],
                gen_unused_cells=self.gen_unused_cells,
            )

            fom = None
            if success and result:
                max_power = result["max_power"]
                total_area = result["area"]
                max_delay = max(result["read_delay"], result["write_delay"])
                # Stage 2 FoM: log10(min_snm / (max_power * max_delay))
                if result["min_snm"] > 0 and max_power > 0 and max_delay > 0:
                    fom = np.log10(result["min_snm"] / (max_power * max_delay))
                else:
                    fom = -10.0
                result["fom"] = fom
                result["total_power"] = max_power
                result["total_area"] = total_area
                result["max_delay"] = max_delay
                result["num_rows"] = fixed_config["rows"]
                result["num_cols"] = fixed_config["cols"]
                result["num_arrays"] = fixed_config["num_arrays"]
                result["merit"] = fom
            stage2_tracker.offer(params, constraints, result, success)

            iteration_num = stage2_iteration_counter["count"]
            stage2_iteration_counter["count"] += 1

            iteration_record = self._build_iteration_record(
                iteration_num, params, result, success, objectives, constraints,
                fixed_config["rows"], fixed_config["cols"], fixed_config["num_arrays"],
            )
            local_history.append(iteration_record)
            self._append_iteration_csv("stage2", iteration_record, label=label)
            return objectives, constraints, result, success

        # 问题接口
        param_space = CompositeSRAMParameterSpace(config_file or "config_sram.yaml")
        problem = (param_space, stage2_eval_fn_local, None)

        # 运行优化
        ret = None
        try:
            if algorithm == "SA":
                from size_optimization import demo_sa

                ret = demo_sa.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "PSO":
                from size_optimization import demo_pso

                ret = demo_pso.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "SMAC":
                from size_optimization import demo_smac

                ret = demo_smac.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "CBO":
                from size_optimization import demo_cbo

                ret = demo_cbo.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "RoSE_Opt":
                from size_optimization import demo_roseopt

                ret = demo_roseopt.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "MOEAD":
                from size_optimization import demo_moead

                circuit_mode = 1 if self.gen_unused_cells else 2
                ret = demo_moead.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter, circuit_mode=circuit_mode)
            elif algorithm == "tSS-BO":
                from size_optimization import demo_tssbo

                ret = demo_tssbo.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "CMA-ES":
                from size_optimization import demo_cmaes

                ret = demo_cmaes.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            elif algorithm == "CPN":
                from size_optimization import demo_cpn

                ret = demo_cpn.main(config_file or "config_sram.yaml", problem=problem, max_iter=max_iter)
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")
        except Exception as e:
            print(f"Error running {algorithm} for fixed config {label}: {e}")
            traceback.print_exc()
            raise

        # 解析结果：可行优先的最佳评估（与算法自身返回值无关）
        print(f"Stage 2 {algorithm} {label}: {stage2_tracker.summary()}")
        best_params = stage2_tracker.params
        if isinstance(best_params, dict):
            best_params = _normalize_model_fields(best_params)
        best_result = stage2_tracker.result
        best_fom = stage2_tracker.merit if stage2_tracker.params is not None else None

        # 绘制该架构的阶段2帕累托图
        out_dir = Path(current_dir) / "new_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        png_path = out_dir / f"power_delay_pareto_stage2_{label}.png"
        title = f"Stage 2 Pareto (rows={fixed_config['rows']}, cols={fixed_config['cols']}, arrays={fixed_config['num_arrays']})"
        self._plot_power_delay_pareto_from_records(local_history, str(png_path), title)

        # 在指定输出目录写入每次迭代的CSV（包含架构与算法信息）
        try:
            out_dir = Path(current_dir) / "experiment"
            out_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = out_dir / f"iterations_{label}_{algorithm}_{timestamp}.csv"

            # 聚合字段名
            all_fields = set(["architecture", "algorithm"])  # 额外字段
            for rec in local_history:
                all_fields.update(rec.keys())
            fieldnames = sorted(list(all_fields))

            # 写入记录
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for rec in local_history:
                    row = {k: rec.get(k, "") for k in fieldnames}
                    row["architecture"] = f"{fixed_config['rows']}x{fixed_config['cols']}"
                    row["algorithm"] = algorithm
                    writer.writerow(row)
            print(f"Stage 2 iteration CSV saved to: {csv_path}")
        except Exception as e:
            print(f"Warning: failed to save iteration CSV: {e}")

        return {"best_params": best_params, "best_result": best_result, "best_fom": best_fom, "history": local_history, "label": label, "config": fixed_config,
                "best_feasible": stage2_tracker.feasible, "best_constraint_violation": stage2_tracker.violation}

    def _build_fixed_joint_vector(self, fixed_params: dict) -> np.ndarray:
        """
        Encode a params dict (with 'rows', 'cols', transistor params) into the
        normalized joint vector [row_x, col_x, *bitcell_x, *peripheral_x] used
        by SA's optimize_continuous.
        将包含 rows/cols 的参数字典编码为 SA 连续优化所需的归一化联合向量。
        """
        fixed_params = _normalize_model_fields(fixed_params)
        row_choices = self.arch_space.row_choices
        col_choices = self.arch_space.column_choices
        rows = fixed_params.get("rows", row_choices[0])
        cols = fixed_params.get("cols", col_choices[0])
        row_idx = row_choices.index(rows) if rows in row_choices else 0
        col_idx = col_choices.index(cols) if cols in col_choices else 0
        x_row = (row_idx + 0.5) / len(row_choices)
        x_col = (col_idx + 0.5) / len(col_choices)

        # --- Bitcell dimensions ---
        bc_x = []
        for param_name, info in self.param_space.bitcell_space.param_info.items():
            if info["type"] == "continuous_list":
                key_map = {}
                if param_name == "nmos_width":
                    key_map = {"pg": "pg_width", "pd": "pd_width"}
                elif param_name == "pmos_width":
                    key_map = {"pu": "pu_width"}
                for i, name in enumerate(info["names"]):
                    key = key_map.get(name)
                    val = float(fixed_params[key]) if (key and key in fixed_params) else float(info["lower"][i])
                    x_norm = (val - info["lower"][i]) / (info["upper"][i] - info["lower"][i])
                    bc_x.append(float(np.clip(x_norm, 0.0, 1.0)))
            elif info["type"] in ("continuous_scalar", "continuous value"):
                if param_name == "length":
                    val = float(fixed_params.get("length", info["lower"]))
                    lo, hi = float(info["lower"]), float(info["upper"])
                    x_norm = (val - lo) / (hi - lo) if hi > lo else 0.5
                    bc_x.append(float(np.clip(x_norm, 0.0, 1.0)))
                else:
                    bc_x.append(0.5)
            elif info["type"] == "categorical_list":
                key_map = {}
                if param_name == "nmos_model":
                    key_map = {"pd": "pd_model_name", "pg": "pg_model_name"}
                elif param_name == "pmos_model":
                    key_map = {n: "pmos_model_name" for n in info["names"]}
                choices = info["choices"]
                for name in info["names"]:
                    key = key_map.get(name)
                    val = fixed_params.get(key, fixed_params.get("nmos_model_name", choices[0])) if key else choices[0]
                    idx = choices.index(val) if val in choices else 0
                    bc_x.append((idx + 0.01) / len(choices))

        # --- Peripheral variable dimensions ---
        periph_x = []
        for pdef in self.param_space.peripheral_defs:
            key = pdef["key"]
            if pdef["type"] == "continuous":
                val = float(fixed_params.get(key, pdef["default"]))
                rng = pdef["upper"] - pdef["lower"]
                x_norm = (val - pdef["lower"]) / rng if rng > 0 else 0.5
                periph_x.append(float(np.clip(x_norm, 0.0, 1.0)))
            elif pdef["type"] == "categorical":
                choices = pdef["choices"]
                val = fixed_params.get(key, pdef["default"])
                idx = choices.index(val) if val in choices else 0
                periph_x.append((idx + 0.01) / len(choices))

        return np.array([x_row, x_col] + bc_x + periph_x, dtype=float)

    def _decode_joint_vector(self, x):
        expected_dim = 2 + self.param_space.dim
        vals = _validate_normalized_vector(x, expected_dim, f"{self.__class__.__name__}._decode_joint_vector")
        row_count = len(self.arch_space.row_choices)
        col_count = len(self.arch_space.column_choices)
        row_idx = int(vals[0] * row_count)
        col_idx = int(vals[1] * col_count)
        row_idx = max(0, min(row_idx, row_count - 1))
        col_idx = max(0, min(col_idx, col_count - 1))
        rows = self.arch_space.row_choices[row_idx]
        cols = self.arch_space.column_choices[col_idx]
        array_capacity = rows * cols
        if self.arch_space.total_bits % array_capacity != 0:
            return None
        num_arrays = self.arch_space.total_bits // array_capacity
        params = self.param_space.convert_params(vals[2:])
        return rows, cols, num_arrays, params, array_capacity, row_idx, col_idx

    def run_joint_optimization(self, max_iter=200, algorithm="SA"):
        print("=" * 60)
        print("JOINT SRAM OPTIMIZATION")
        print("架构与晶体管尺寸联合优化")
        print("=" * 60)

        self.current_algorithm = algorithm
        seed_offsets = {"SA": 1, "PSO": 2, "SMAC": 3, "CBO": 4, "RoSE_Opt": 5, "MOEAD": 6}
        seed_set(self.seed + seed_offsets.get(algorithm, 0))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.joint_csv_tag = f"{algorithm}_{max_iter}_seed{self.seed}_{timestamp}"
        self.joint_iteration_history = []
        iteration_counter = {"count": 0}
        joint_param_space = JointParameterSpace(self.arch_space, self.param_space)
        # Feasible-first best over every evaluation; the architecture comes from the result
        joint_tracker = BestTracker()

        # 统一起始点：所有算法从相同初始配置出发，确保 FoM 可比
        # Unified starting point for all algorithms to ensure FoM comparability
        FIXED_INITIAL_PARAMS = {
            "rows": 16, "cols": 16,
            "pg_width": 1.35e-7, "pd_width": 2.05e-7, "pu_width": 9e-8, "length": 5e-8,
            "pd_model_name": "NMOS_VTG", "pg_model_name": "NMOS_VTG",
            "nmos_model_name": "NMOS_VTG", "pmos_model_name": "PMOS_VTG",
            "sa_p_width": 5.4e-7, "sa_n_width": 2.7e-7, "sa_length": 5e-8,
        }

        def _evaluate_joint(x):
            decoded = None
            params = None
            if isinstance(x, dict):
                params = dict(x)
                rows = params.get("rows", self.arch_space.row_choices[0])
                cols = params.get("cols", self.arch_space.column_choices[0])
                array_capacity = rows * cols
                if self.arch_space.total_bits % array_capacity == 0:
                    num_arrays = self.arch_space.total_bits // array_capacity
                    decoded = (rows, cols, num_arrays, params, array_capacity, None, None)
            else:
                decoded = self._decode_joint_vector(x)
            iteration_num = iteration_counter["count"]
            iteration_counter["count"] += 1
            if decoded is None:
                record = {"iteration": iteration_num, "fom": -1e9, "success": False}
                self.joint_iteration_history.append(record)
                self._append_iteration_csv("stage2", record, label="joint")
                return -1e9, None, None, None, False, None, params

            rows, cols, num_arrays, params, array_capacity, row_idx, col_idx = decoded
            timeout = self._calculate_timeout(rows, cols)
            try:
                objectives, constraints, result, success = evaluate_sram_with_config(
                    params,
                    rows,
                    cols,
                    num_arrays,
                    timeout=timeout,
                    stage_label=f"joint/{algorithm}",
                    iteration_index=iteration_num,
                    gen_unused_cells=self.gen_unused_cells,
                )
            except BaselineCalibrationError as exc:
                # An architecture whose untouched design cannot be simulated has no
                # delay limit; score it as a failed evaluation (cached, no re-simulation).
                print(f"Skipping {rows}x{cols}: {exc}")
                objectives, constraints, result, success = [0.0, 10.0, 5e-6, 5e-8], [1.0, 1.0], None, False
            fom = -1e9
            if success and result:
                total_power = result["max_power"]
                max_delay = max(result["read_delay"], result["write_delay"])
                area = result.get("area", 0)
                if result["min_snm"] > 0 and total_power > 0 and area > 0 and max_delay > 0:
                    fom = np.log10(result["min_snm"] / (total_power * np.sqrt(area) * max_delay))
                else:
                    fom = -10.0
                result["total_power"] = total_power
                result["total_area"] = area
                result["fom"] = fom
                result["merit"] = fom
                result["num_rows"] = rows
                result["num_cols"] = cols
                result["num_arrays"] = num_arrays
            joint_tracker.offer(dict(params, rows=rows, cols=cols), constraints, result, success)

            record = self._build_iteration_record(
                iteration_num, params, result, success, objectives, constraints, rows, cols, num_arrays,
            )
            self.joint_iteration_history.append(record)
            self._append_iteration_csv("stage2", record, label="joint")

            config = {"rows": rows, "cols": cols, "num_arrays": num_arrays, "array_capacity": array_capacity}
            return fom, objectives, constraints, result, success, config, params

        def joint_eval_fn(x):
            fom, objectives, constraints, result, success, config, params = _evaluate_joint(x)
            value = search_merit(success, result, constraints) if config is not None else fom
            return value, {"config": config, "params": params, "result": result, "success": success}

        def _joint_best():
            """Feasible-first best evaluation with the architecture it was simulated at."""
            print(f"Joint {algorithm}: {joint_tracker.summary()}")
            if joint_tracker.params is None:
                return {"best_config": None, "best_params": None, "best_fom": None, "best_result": None,
                        "best_feasible": False, "best_constraint_violation": None}
            result = joint_tracker.result
            rows, cols, num_arrays = result["num_rows"], result["num_cols"], result["num_arrays"]
            return {
                "best_config": {"rows": rows, "cols": cols, "num_arrays": num_arrays, "array_capacity": rows * cols},
                "best_params": _normalize_model_fields(joint_tracker.params),
                "best_fom": joint_tracker.merit,
                "best_result": result,
                "best_feasible": joint_tracker.feasible,
                "best_constraint_violation": joint_tracker.violation,
            }

        def joint_eval_backend(x):
            fom, objectives, constraints, result, success, config, params = _evaluate_joint(x)
            if objectives is None:
                objectives = [fom, 0.0, 0.0]
            if constraints is None:
                constraints = [1.0, 1.0]
            if success and result:
                if "merit" not in result:
                    result["merit"] = fom
                if "fom" not in result:
                    result["fom"] = fom
            return objectives, constraints, result, success

        if algorithm == "SA":
            param_dim = int(self.param_space.bounds.shape[1])
            total_dim = param_dim + 2
            bounds = (np.zeros(total_dim), np.ones(total_dim))
            # 将固定起始点编码为归一化向量，SA 从该点开始探索（iter 0 = 固定起始点）
            # Encode fixed starting point; SA explores from there (iter 0 = fixed point)
            initial_solution = self._build_fixed_joint_vector(FIXED_INITIAL_PARAMS)

            sa_optimizer = SAOptimizer(evaluation_function=joint_eval_fn, bounds=bounds, maximize=True)
            sa_optimizer.optimize_continuous(
                initial_solution, max_iter=max_iter, arch_dims=2, arch_sigma=0.35
            )

            self.joint_results = dict(_joint_best(), history=sa_optimizer.history, algorithm=algorithm)
            return self.joint_results

        # 非 SA 算法：预评估固定起始点为 iter 0，再由算法从 iter 1 开始自主探索
        # Non-SA algorithms: pre-evaluate fixed starting point as iter 0
        print("Pre-evaluating fixed initial point (iter 0) for FoM comparability...")
        print("预评估固定起始点为第0次迭代，确保各算法FoM可比...")
        _evaluate_joint(FIXED_INITIAL_PARAMS)

        problem = (joint_param_space, joint_eval_backend, None)
        ret = None
        if algorithm == "PSO":
            from size_optimization import demo_pso

            ret = demo_pso.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        elif algorithm == "SMAC":
            from size_optimization import demo_smac

            ret = demo_smac.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        elif algorithm == "CBO":
            from size_optimization import demo_cbo

            ret = demo_cbo.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        elif algorithm == "RoSE_Opt":
            from size_optimization import demo_roseopt

            ret = demo_roseopt.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        elif algorithm == "MOEAD":
            from size_optimization import demo_moead

            circuit_mode = 1 if self.gen_unused_cells else 2
            ret = demo_moead.main("config_sram.yaml", problem=problem, max_iter=max_iter, circuit_mode=circuit_mode)
        elif algorithm == "MOBO":
            from size_optimization import demo_mobo

            circuit_mode = 1 if self.gen_unused_cells else 2
            ret = demo_mobo.main("config_sram.yaml", problem=problem, max_iter=max_iter, circuit_mode=circuit_mode)
        elif algorithm == "NSGA-II":
            from size_optimization import demo_nsgaii

            circuit_mode = 1 if self.gen_unused_cells else 2
            ret = demo_nsgaii.main("config_sram.yaml", problem=problem, max_iter=max_iter, circuit_mode=circuit_mode)
        elif algorithm == "tSS-BO":
            from size_optimization import demo_tssbo

            ret = demo_tssbo.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        elif algorithm == "CMA-ES":
            from size_optimization import demo_cmaes

            ret = demo_cmaes.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        elif algorithm == "CPN":
            from size_optimization import demo_cpn

            ret = demo_cpn.main("config_sram.yaml", problem=problem, max_iter=max_iter)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        # The best is the feasible-first evaluation the wrapper recorded, with the
        # architecture it was simulated at; MO methods' Pareto sets and seeded
        # baselines without rows/cols cannot misreport it.
        self.joint_results = dict(_joint_best(), algorithm=algorithm)
        return self.joint_results

    def _compute_pareto_frontier(self, points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        计算二维点集（功耗-延时）的极小帕累托前沿。
        参数点为 (power, delay)，均越小越优。
        返回按 power 升序排序的前沿点集。
        """
        if not points:
            return []
        # 去重并按功耗升序、延时升序排序
        unique = list({(float(p), float(d)) for p, d in points})
        sorted_pts = sorted(unique, key=lambda x: (x[0], x[1]))
        frontier: List[Tuple[float, float]] = []
        min_delay = float("inf")
        for pwr, dly in sorted_pts:
            if dly <= min_delay:
                frontier.append((pwr, dly))
                min_delay = dly
        return frontier



def main():
    """
    Main function to run two-stage optimization
    运行二阶段优化的主函数
    """
    print("\n" + "=" * 60)
    print("Two-Stage SRAM Optimization")
    print("二阶段SRAM优化")
    print("=" * 60)

    mode_raw = input("Select mode (1=joint, 2=two-stage-fixed-configs, default=1): ").strip()
    mode = mode_raw if mode_raw in {"1", "2"} else "1"

    if mode == "2":
        print(f"Total capacity in use: total_bits={TOTAL_BITS}.")

        algorithm_raw = input("Select stage2 algorithm first (1=SA, 2=PSO, 3=RoSE_Opt, 4=CBO, 5=SMAC, default=1): ").strip()
        algorithm_map = {"1": "SA", "2": "PSO", "3": "RoSE_Opt", "4": "CBO", "5": "SMAC"}
        if algorithm_raw in algorithm_map:
            algorithm = algorithm_map[algorithm_raw]
        else:
            upper = algorithm_raw.replace("-", "_").upper()
            if upper in {"SA", "PSO", "SMAC", "CBO"}:
                algorithm = upper
            elif upper in {"ROSE_OPT", "ROSEOPT"}:
                algorithm = "RoSE_Opt"
            else:
                algorithm = "SA"
                print("Invalid algorithm input. Default to SA.")

        iter_raw = input("Enter iteration count (default=400): ").strip()
        try:
            max_iter = int(iter_raw) if iter_raw else 400
            if max_iter <= 0:
                raise ValueError
        except ValueError:
            max_iter = 400
            print("Invalid iteration input. Default to 400.")

        seed_raw = input("Enter seed (default=42): ").strip()
        try:
            seed = int(seed_raw) if seed_raw else 42
        except ValueError:
            seed = 42
            print("Invalid seed input. Default to 42.")

        fixed_configs = [
            {"rows": 128, "cols": 32, "num_arrays": TOTAL_BITS // (128 * 32), "array_capacity": 128 * 32},
            {"rows": 64, "cols": 32, "num_arrays": TOTAL_BITS // (64 * 32), "array_capacity": 64 * 32},
            {"rows": 32, "cols": 32, "num_arrays": TOTAL_BITS // (32 * 32), "array_capacity": 32 * 32},
            {"rows": 32, "cols": 16, "num_arrays": TOTAL_BITS // (32 * 16), "array_capacity": 32 * 16},
            {"rows": 16, "cols": 16, "num_arrays": TOTAL_BITS // (16 * 16), "array_capacity": 16 * 16},
        ]
        selected_raw = input("Select fixed config index (1-5) or 0 for all (default=0): ").strip()
        try:
            selected_index = int(selected_raw) if selected_raw else 0
        except ValueError:
            selected_index = 0
        if selected_index < 0 or selected_index > len(fixed_configs):
            selected_index = 0
        if selected_index == 0:
            run_configs = fixed_configs
        else:
            run_configs = [fixed_configs[selected_index - 1]]

        print("Using real 6T cell + peripheral circuits.")
        print(f"Stage2 algorithm: {algorithm}")
        print(f"Stage2 iterations: {max_iter}")
        optimizer = TwoStageOptimizer(seed=seed, gen_unused_cells=True)
        summaries = []
        for idx, cfg in enumerate(run_configs, 1):
            label = f"fixed{idx}_r{cfg['rows']}_c{cfg['cols']}_a{cfg['num_arrays']}"
            print(f"\nRunning Stage 2 for {cfg['rows']}x{cfg['cols']} x{cfg['num_arrays']} arrays")
            summary = optimizer.run_stage2_optimization_for_config(fixed_config=cfg, max_iter=max_iter, algorithm=algorithm, config_file="config_sram.yaml", label=label)
            summaries.append(summary)
        return summaries

    circuit_mode_raw = input("Select circuit mode (1=real, 2=equivalent, default=1): ").strip()
    try:
        circuit_mode = int(circuit_mode_raw) if circuit_mode_raw else 1
        if circuit_mode not in (1, 2):
            raise ValueError
    except Exception:
        circuit_mode = 1
        print("Invalid input. Default to 1.")
    gen_unused_cells = circuit_mode == 1
    if gen_unused_cells:
        print("Using real 6T cell + peripheral circuits.")
    else:
        print("Using equivalent 6T cell + peripheral circuits.")

    base_seed_input = input("Enter base seed (default=42): ").strip()
    try:
        base_seed = int(base_seed_input) if base_seed_input else 42
    except ValueError:
        base_seed = 42
        print("Invalid input. Default to 42.")

    num_seeds_input = input("Enter number of seeds (default=1): ").strip()
    try:
        num_seeds = int(num_seeds_input) if num_seeds_input else 1
        if num_seeds < 1:
            raise ValueError
    except ValueError:
        num_seeds = 1
        print("Invalid input. Default to 1.")

    max_iter_input = input("Enter the maximum number of iterations for joint optimization (default=40): ").strip()
    try:
        max_iter = int(max_iter_input) if max_iter_input else 40
    except ValueError:
        max_iter = 40
        print("Invalid input. Default to 40.")

    print(f"Maximum number of iterations for joint optimization: {max_iter}")

    algorithm_raw = input("Select algorithm for joint optimization (1=SA, 2=PSO, 3=SMAC, 4=CBO, 5=RoSE_Opt, 6=MOEAD, 7=MOBO, 8=NSGA-II, 9=tSS-BO, 10=CMA-ES, 11=CPN, default=1): ").strip()
    algorithm_norm = algorithm_raw.replace("-", "_").strip()
    algorithm_map = {"1": "SA", "2": "PSO", "3": "SMAC", "4": "CBO", "5": "RoSE_Opt", "6": "MOEAD", "7": "MOBO", "8": "NSGA-II", "9": "tSS-BO", "10": "CMA-ES", "11": "CPN"}
    if not algorithm_norm:
        algorithm = "SA"
    elif algorithm_norm in algorithm_map:
        algorithm = algorithm_map[algorithm_norm]
    else:
        upper = algorithm_norm.upper()
        if upper in {"SA", "PSO", "SMAC", "CBO"}:
            algorithm = upper
        elif upper in {"ROSE_OPT", "ROSEOPT"}:
            algorithm = "RoSE_Opt"
        elif upper in {"MOEAD"}:
            algorithm = "MOEAD"
        elif upper in {"MOBO"}:
            algorithm = "MOBO"
        elif upper in {"NSGA_II", "NSGAII", "NSGA-II"}:
            algorithm = "NSGA-II"
        elif upper in {"TSS_BO", "TSSBO", "TSS-BO"}:
            algorithm = "tSS-BO"
        elif upper in {"CMA_ES", "CMAES", "CMA-ES"}:
            algorithm = "CMA-ES"
        elif upper in {"CPN", "TABPFN"}:
            algorithm = "CPN"
        else:
            algorithm = "SA"
            print("Invalid algorithm input. Default to SA.")

    print(f"Joint optimization algorithm: {algorithm}")

    results = []
    for seed_offset in range(num_seeds):
        seed_value = base_seed + seed_offset
        print(f"\nRunning joint optimization with seed={seed_value} ({seed_offset + 1}/{num_seeds})")
        optimizer = TwoStageOptimizer(seed=seed_value, gen_unused_cells=gen_unused_cells)
        run_result = optimizer.run_joint_optimization(max_iter=max_iter, algorithm=algorithm)
        results.append(run_result)

    return results[0] if len(results) == 1 else results


if __name__ == "__main__":
    main()
