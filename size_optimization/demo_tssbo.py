"""
SRAM Circuit Optimization using tSS-BO (truncated Subspace Sampling Bayesian Optimization)
使用tSS-BO的SRAM电路优化

Reference: Gu et al., "tSS-BO: Scalable Bayesian Optimization for Analog Circuit
Sizing via Truncated Subspace Sampling", DATE 2024.
"""

import os
import sys
import time
import math
import numpy as np
import torch
import pickle
import warnings

# ---------------------------------------------------------------------------
# Path setup – make tSS-BO source importable
# ---------------------------------------------------------------------------
_TSS_BO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tSS-BO")
if not os.path.isdir(_TSS_BO_ROOT):
    # Fallback: look for tSS-BO in user home or alongside project root
    _TSS_BO_ROOT = os.path.expanduser("~/tSS-BO")
if _TSS_BO_ROOT not in sys.path:
    sys.path.insert(0, _TSS_BO_ROOT)

# tSS-BO core components
from src.tSS_BO import tSubspace
from src.util import select_training_set, select_candidate_EI_unconstrained

# Project utilities
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from size_optimization.exp_utils import (
    seed_set,
    create_directories,
    evaluate_sram,
    CompositeSRAMParameterSpace,
    get_default_normalized_vector,
    get_composite_initial_params,
    BestTracker,
    search_merit,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Parameter space wrapper (matches CBO / other demo conventions)
# ---------------------------------------------------------------------------
class SRAMParameterSpace:
    def __init__(self, config_path="config_sram.yaml"):
        self._space = CompositeSRAMParameterSpace(config_path)
        self.bounds = self._space.bounds

    @property
    def dim(self):
        return self._space.dim

    def get_default_normalized_vector(self):
        return self._space.get_default_normalized_vector()

    def convert_params(self, x):
        return self._space.convert_params(x)

    def print_params(self, params):
        return self._space.print_params(params)


# ---------------------------------------------------------------------------
# tSS-BO optimizer adapted for SRAM multi-objective constrained optimisation
# ---------------------------------------------------------------------------
class TSSBOOptimizer:
    """Wraps the tSS-BO algorithm for SRAM circuit optimisation.

    tSS-BO works natively in a normalised space [-0.5, 0.5]^d.  Our framework
    uses [0, 1]^d.  We map between the two internally:
        tss_x = framework_x - 0.5
    """

    def __init__(
        self,
        parameter_space,
        sigma=0.2,
        mu=0.5,
        k=None,
        batch_size=1,
        n_candidates=200,
        n_resample=10,
        n_training=None,
    ):
        self.parameter_space = parameter_space
        self.dim = parameter_space.dim
        # tSS-BO bounds are [-0.5, 0.5]^d
        self.tss_bounds = torch.tensor([[-0.5, 0.5]] * self.dim)

        if k is None:
            k = max(100, 3 * self.dim)
        if n_training is None:
            n_training = min(self.dim * 2, 500)

        self.sigma = sigma
        self.mu = mu
        self.k = k
        self.min_update_batch = max(2, math.ceil(1.0 / mu)) if mu > 0 else 1
        if batch_size < self.min_update_batch:
            raise ValueError(
                f"tSS-BO batch_size={batch_size} is too small for mu={mu}; "
                f"need at least {self.min_update_batch} so floor(batch_size * mu) >= 1."
            )
        self.batch_size = batch_size
        self.n_candidates = n_candidates
        self.n_resample = n_resample
        self.n_training = n_training

        # tSS-BO core subspace
        self.subspace = tSubspace(
            self.dim,
            self.tss_bounds,
            sigma=sigma,
            mu=mu,
            k=k,
        )

        # History (framework [0,1] space)
        self.eval_x = torch.empty(0, self.dim)
        self.eval_y = torch.empty(0)            # negated delay-penalized merit (minimised)

        # Feasible-first incumbent
        self.tracker = BestTracker()

    @property
    def best_merit(self):
        return self.tracker.merit

    # ---- coordinate transforms ----
    @staticmethod
    def _to_tss(x_01):
        """[0,1] → [-0.5, 0.5]"""
        return x_01 - 0.5

    @staticmethod
    def _to_framework(x_tss):
        """[-0.5, 0.5] → [0,1]"""
        return x_tss + 0.5

    # ---- main loop helpers ----
    def _eval_batch(self, x_01_batch, eval_fn):
        """Evaluate a batch of [0,1] normalised vectors.

        Returns list of (objectives, constraints, result, success, score, x_01),
        where ``score`` is the delay-penalized search merit.
        """
        results = []
        for idx in range(x_01_batch.shape[0]):
            x_01 = x_01_batch[idx]
            params = self.parameter_space.convert_params(x_01)
            objectives, constraints, result, success = eval_fn(params)
            # Keep NumPy scalars from promoting the Torch GP targets to float64.
            score = float(search_merit(success, result, constraints))
            results.append((objectives, constraints, result, success, score, x_01))
            self.tracker.offer(params, constraints, result, success, x=x_01.detach().cpu().numpy())
        return results

    def run(self, eval_fn, max_iter, initial_params=None):
        """Run the tSS-BO optimisation loop."""
        iteration = 0
        g = 0  # generation counter

        # ---- optional initial point ----
        if initial_params is not None and max_iter > 0:
            default_vec = get_default_normalized_vector(self.parameter_space)
            if len(default_vec) != self.dim:
                raise ValueError(
                    f"TSSBOOptimizer expected {self.dim}-dim default vector, got {len(default_vec)}"
                )
            x_01 = torch.tensor(default_vec, dtype=torch.float32)
            batch_results = self._eval_batch(x_01.unsqueeze(0), eval_fn)
            _, _, _, success, score, _ = batch_results[0]
            if success:
                x_tss = self._to_tss(x_01)
                y_scalar = -score  # tSS-BO minimises
                self.subspace.set_new_mean(x_tss, y_scalar)
                self.subspace.mean_f = torch.tensor(y_scalar, dtype=torch.float32)
                self.eval_x = torch.cat([self.eval_x, x_01.unsqueeze(0)])
                self.eval_y = torch.cat([self.eval_y, torch.tensor([y_scalar], dtype=torch.float32)])
            iteration += 1

        # ---- main iterations ----
        while iteration < max_iter:
            g += 1
            print(f"\n===== tSS-BO generation {g}, evals so far {iteration}/{max_iter} =====")
            t0 = time.time()

            # 1. Sample candidates in tSS space
            X_candidates_tss = self.subspace.sample_candidates(
                self.n_candidates, self.n_resample
            ).t()  # shape (n_candidates, dim)

            # 2. Select best candidates via EI (or raw if not enough data)
            model_list = None
            m_n_s = None
            remaining = max_iter - iteration
            target_batch = min(self.batch_size, remaining)
            if self.eval_x.shape[0] >= 2:
                X_train_tss = self._to_tss(self.eval_x)
                Y_train = self.eval_y  # already negated merit
                X_center = self.subspace.mean.ravel()

                if X_train_tss.shape[0] >= self.n_training:
                    D, B = self.subspace._eigen_decomposition()
                    X_train_tss, Y_train = select_training_set(
                        X_center, X_train_tss, Y_train, B, D, n_training=self.n_training
                    )

                try:
                    X_cand_tss, model_list, m_n_s = select_candidate_EI_unconstrained(
                        X_train_tss,
                        Y_train,
                        X_candidates_tss,
                        batch_size=target_batch,
                    )
                except Exception as e:
                    print(f"EI selection failed ({e}), using top candidates from sampling")
                    X_cand_tss = X_candidates_tss[:target_batch]
            else:
                X_cand_tss = X_candidates_tss[:target_batch]

            # 3. Evaluate selected candidates
            X_cand_01 = self._to_framework(X_cand_tss).clamp(0, 1)
            batch_results = self._eval_batch(X_cand_01, eval_fn)

            # Collect y values for subspace update
            y_vals = []
            for objectives, constraints, result, success, score, x_01 in batch_results:
                y_scalar = -score
                y_vals.append(y_scalar)
                self.eval_x = torch.cat([self.eval_x, x_01.unsqueeze(0)])
                self.eval_y = torch.cat([self.eval_y, torch.tensor([y_scalar])])
                iteration += 1

                if success and result:
                    print(f"  iter {iteration}: merit={result.get('merit', float('nan')):.4f}, "
                          f"search={score:.4f}, min_snm={result.get('min_snm', 0):.4f}")
                else:
                    print(f"  iter {iteration}: FAILED")

            Y_cand = torch.tensor(y_vals, dtype=torch.float32)

            # 4. Update subspace (skip partial tail batches and degenerate zero-gradient batches)
            if X_cand_tss.shape[0] >= self.min_update_batch:
                if self.subspace.mean_f is None:
                    ref_y = float(self.eval_y.min()) if self.eval_y.numel() > 0 else float(Y_cand.mean())
                    self.subspace.set_mean_f(ref_y)
                zero_contrast = torch.allclose(
                    Y_cand, torch.full_like(Y_cand, float(self.subspace.mean_f))
                )
                zero_prior = float(self.subspace.prior.norm()) == 0.0
                if zero_contrast and zero_prior:
                    print("  skipping subspace update: zero gradient / zero contrast batch")
                else:
                    prev_state = (
                        self.subspace.mean.clone(),
                        float(self.subspace.sigma),
                        self.subspace._W.clone(),
                        self.subspace.prior.clone(),
                        self.subspace.mean_f,
                    )
                    self.subspace.update_subspace(
                        X_cand_tss.t(), Y_cand,
                        GP_model_list=None, mean_and_std=None,
                    )
                    valid = (
                        torch.isfinite(self.subspace.mean).all()
                        and math.isfinite(float(self.subspace.sigma))
                        and float(self.subspace.sigma) > 0.0
                        and torch.isfinite(self.subspace._W).all()
                    )
                    if not valid:
                        print("  warning: non-finite subspace state after update; restoring previous state")
                        (
                            self.subspace.mean,
                            self.subspace.sigma,
                            self.subspace._W,
                            self.subspace.prior,
                            self.subspace.mean_f,
                        ) = prev_state
                        self.subspace.value_sqrt = None
                        self.subspace.Q = None
            else:
                print(
                    f"  skipping subspace update for partial batch "
                    f"({X_cand_tss.shape[0]} < {self.min_update_batch})"
                )

            t1 = time.time()
            print(f"  generation time: {t1 - t0:.1f}s, best merit so far: {self.best_merit:.4f}")

        print(f"  tSS-BO: {self.tracker.summary()}")
        return self.tracker.as_result(iteration)


# ---------------------------------------------------------------------------
# Main entry point (unified interface)
# ---------------------------------------------------------------------------
def main(config_path="config_sram.yaml", problem=None, max_iter=400, **kwargs):
    """Run tSS-BO optimisation for SRAM sizing.

    Follows the same interface as demo_cbo.main / demo_pso.main etc.
    """
    print("===== SRAM optimization using tSS-BO =====")
    create_directories()

    # Resolve parameter space and eval backend
    if problem is not None and isinstance(problem, (tuple, list)) and len(problem) >= 2:
        parameter_space, eval_fn = problem[0], problem[1]
    else:
        parameter_space = SRAMParameterSpace(config_path)
        eval_fn = evaluate_sram

    dim = parameter_space.dim

    # Initial params derived from the active parameter space's default vector
    default_vec = get_default_normalized_vector(parameter_space)
    if len(default_vec) != dim:
        raise ValueError(
            f"demo_tssbo.main expected {dim}-dim default vector, got {len(default_vec)}"
        )
    initial_params = parameter_space.convert_params(torch.tensor(default_vec, dtype=torch.float32))

    # Pre-evaluate initial point for baseline
    print("Pre-evaluating initial point for baseline...")
    objectives, constraints, initial_result, success = eval_fn(initial_params)
    if success and initial_result:
        print(f"Initial merit: {initial_result.get('merit', 'N/A')}")
    else:
        print("Warning: initial point evaluation failed")

    # Construct optimizer
    optimizer = TSSBOOptimizer(
        parameter_space,
        sigma=0.2,
        mu=0.5,
        k=max(100, 3 * dim),
        batch_size=2,          # >= ceil(1/mu)=2 so floor(batch_size*mu) >= 1
        n_candidates=200,
        n_resample=10,
        n_training=min(dim * 2, 500),
    )

    optimizer.tracker.offer(initial_params, constraints, initial_result, success)

    # Run
    ret = optimizer.run(eval_fn, max_iter=max_iter, initial_params=initial_params)

    # Output
    print("\n===== tSS-BO Optimization Best Results =====")
    if ret["merit"] is not None and ret["merit"] != float("-inf"):
        print(f"Best Merit: {ret['merit']:.6e}")
        if ret["result"]:
            print(f"Min SNM: {ret['result'].get('min_snm', 'N/A')}")
            r = ret["result"]
            area = r.get("area", 0)
            print(f"Max power: {r.get('max_power', 'N/A'):.6e}")
            print(f"Area: {area * 1e12:.2f} µm²")
    else:
        print("No valid solution found")

    return ret


if __name__ == "__main__":
    SEED = 42
    seed_set(seed=SEED)
    main()
