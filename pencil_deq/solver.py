from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class AndersonResult:
    """Output of the finite-budget Anderson fixed-point solver."""

    result: torch.Tensor
    result_last: torch.Tensor
    best_step: int
    actual_step: int
    num_func_evals: int
    best_abs_residual: float
    best_rel_residual: float
    converged: bool


def _solve_coefficients(
    h_matrix: torch.Tensor,
    rhs: torch.Tensor,
    history: int,
    ridge: float,
) -> torch.Tensor:
    """Solve Anderson's small KKT system with a stable per-batch fallback."""

    sub_rhs = rhs[:, : history + 1]
    sub_matrix = h_matrix[:, : history + 1, : history + 1]

    def solve(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            if hasattr(torch.linalg, "solve_ex"):
                solution, info = torch.linalg.solve_ex(matrix, sub_rhs)
                ok = (info == 0) & torch.isfinite(solution).flatten(1).all(dim=1)
            else:
                solution = torch.linalg.solve(matrix, sub_rhs)
                ok = torch.isfinite(solution).flatten(1).all(dim=1)
            return solution, ok
        except RuntimeError:
            solution = torch.zeros_like(sub_rhs)
            ok = torch.zeros(sub_rhs.shape[0], dtype=torch.bool, device=sub_rhs.device)
            return solution, ok

    solution, ok = solve(sub_matrix)
    if not bool(ok.all().item()):
        eye = torch.eye(history, dtype=h_matrix.dtype, device=h_matrix.device)[None]
        base_ridge = float(ridge) if float(ridge) > 0.0 else 1.0e-8
        for scale in (10.0, 100.0, 1000.0, 10000.0):
            retry_matrix = sub_matrix.clone()
            retry_matrix[:, 1 : history + 1, 1 : history + 1] += base_ridge * scale * eye
            retry_solution, retry_ok = solve(retry_matrix)
            use_retry = (~ok) & retry_ok
            if bool(use_retry.any().item()):
                solution[use_retry] = retry_solution[use_retry]
                ok = ok | retry_ok
            if bool(ok.all().item()):
                break

    if not bool(ok.all().item()):
        # No Anderson mixing for the failed batch elements.
        fallback = torch.zeros_like(sub_rhs)
        fallback[:, history, 0] = 1.0
        solution[~ok] = fallback[~ok]

    return solution[:, 1 : history + 1, 0]


@torch.no_grad()
def anderson(
    function: Callable[[torch.Tensor], torch.Tensor],
    initial_state: torch.Tensor,
    *,
    max_steps: int = 16,
    tolerance: float = 1.0e-3,
    history_size: int = 5,
    ridge: float = 1.0e-4,
    mixing: float = 1.0,
    stop_mode: str = "abs",
) -> AndersonResult:
    """Anderson acceleration used by the implicit-model experiments.

    The returned state is the visited iterate with the lowest monitored
    residual, matching the paper implementation.
    """

    if initial_state.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(initial_state.shape)}")
    if max_steps < 3:
        raise ValueError("max_steps must be at least 3 for Anderson acceleration")
    if stop_mode not in {"abs", "rel"}:
        raise ValueError("stop_mode must be 'abs' or 'rel'")

    batch_size = initial_state.shape[0]
    flat_size = initial_state[0].numel()
    x_hist = torch.zeros(
        batch_size,
        history_size,
        flat_size,
        dtype=initial_state.dtype,
        device=initial_state.device,
    )
    f_hist = torch.zeros_like(x_hist)

    x_hist[:, 0] = initial_state.reshape(batch_size, -1)
    f_hist[:, 0] = function(initial_state).reshape(batch_size, -1)
    x_hist[:, 1] = f_hist[:, 0]
    f_hist[:, 1] = function(f_hist[:, 0].reshape_as(initial_state)).reshape(batch_size, -1)
    num_func_evals = 2

    h_matrix = torch.zeros(
        batch_size,
        history_size + 1,
        history_size + 1,
        dtype=initial_state.dtype,
        device=initial_state.device,
    )
    h_matrix[:, 0, 1:] = 1
    h_matrix[:, 1:, 0] = 1
    rhs = torch.zeros(
        batch_size,
        history_size + 1,
        1,
        dtype=initial_state.dtype,
        device=initial_state.device,
    )
    rhs[:, 0] = 1

    best_state = initial_state.detach().clone()
    best_abs = float("inf")
    best_rel = float("inf")
    best_metric = float("inf")
    best_step = 0
    actual_step = 1
    converged = False

    for step in range(2, max_steps):
        history = min(step, history_size)
        residual_history = f_hist[:, :history] - x_hist[:, :history]
        h_matrix[:, 1 : history + 1, 1 : history + 1] = (
            torch.bmm(residual_history, residual_history.transpose(1, 2))
            + ridge
            * torch.eye(history, dtype=initial_state.dtype, device=initial_state.device)[None]
        )
        alpha = _solve_coefficients(h_matrix, rhs, history, ridge)

        slot = step % history_size
        x_hist[:, slot] = (
            mixing * (alpha[:, None] @ f_hist[:, :history])[:, 0]
            + (1.0 - mixing) * (alpha[:, None] @ x_hist[:, :history])[:, 0]
        )
        f_hist[:, slot] = function(x_hist[:, slot].reshape_as(initial_state)).reshape(batch_size, -1)
        num_func_evals += 1
        actual_step = step

        residual = f_hist[:, slot] - x_hist[:, slot]
        abs_residual = float(residual.norm().item())
        rel_residual = abs_residual / (1.0e-5 + float(f_hist[:, slot].norm().item()))
        metric = abs_residual if stop_mode == "abs" else rel_residual
        if metric < best_metric:
            best_metric = metric
            best_abs = abs_residual
            best_rel = rel_residual
            best_step = step
            best_state = x_hist[:, slot].reshape_as(initial_state).detach().clone()

        if metric < tolerance:
            converged = True
            break

    last_state = x_hist[:, actual_step % history_size].reshape_as(initial_state).detach().clone()
    return AndersonResult(
        result=best_state,
        result_last=last_state,
        best_step=best_step,
        actual_step=actual_step,
        num_func_evals=num_func_evals,
        best_abs_residual=best_abs,
        best_rel_residual=best_rel,
        converged=converged,
    )
