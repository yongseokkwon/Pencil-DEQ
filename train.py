from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from pencil_deq import PencilDEQ, count_parameters, make_loaders
from pencil_deq.adam import Adam

METRIC_EPSILON = 1.0e-12


@dataclass(frozen=True)
class NS01DirectProtocol:
    """Configuration for the NS nu=0.01 experiment."""

    dataset: str = "steady-state Navier-Stokes nu=0.01"
    realization: str = "Direct"
    viscosity: float = 0.01
    epochs: int = 500
    batch_size: int = 32
    learning_rate: float = 5.0e-3
    weight_decay: float = 1.0e-4
    modes: int = 12
    width: int = 32
    solver_steps: int = 16
    solver_tolerance: float = 1.0e-3
    pretrain_steps: int = 300
    pretrain_unroll_steps: int = 12
    phantom_damping: float = 0.8
    phantom_steps: int = 3
    forward_relaxation: float = 1.0
    shuffle_seed: int = 0
    padding: int = 9
    anderson_history: int = 5
    anderson_ridge: float = 1.0e-4
    anderson_mixing: float = 1.0
    frame_index: int = 3
    spatial_stride: int = 2


_DEFAULT_PROTOCOL = NS01DirectProtocol()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate Pencil-DEQ with the NS ν=0.01 Direct protocol."
    )
    parser.add_argument("--data-root", required=True, help="Directory containing grid.npy and example_XXXXX.npy.")
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2), help="Model/training seed (paper: 0, 1, or 2).")
    parser.add_argument("--output-dir", default="outputs/pencil_deq", help="Checkpoint and metric directory.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate an existing best checkpoint.")
    parser.add_argument("--checkpoint", default="", help="Checkpoint for --evaluate; defaults to output-dir/seed_X/checkpoint_best.pt.")

    # Optional overrides.
    parser.add_argument("--epochs", type=int, default=_DEFAULT_PROTOCOL.epochs)
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_PROTOCOL.batch_size)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--validation-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    return parser.parse_args()


def _validate_cli(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative.")
    for name in ("train_limit", "validation_limit", "test_limit"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"--{name.replace('_','-')} must be positive when provided.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def relative_l2_sum(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    batch_size = prediction.shape[0]
    prediction_flat = prediction.reshape(batch_size, -1)
    target_flat = target.reshape(batch_size, -1)
    numerator = torch.linalg.vector_norm(prediction_flat - target_flat, dim=1)
    denominator = torch.linalg.vector_norm(target_flat, dim=1) + METRIC_EPSILON
    return (numerator / denominator).sum()


def move_batch(batch, device: torch.device):
    inputs, target, grid = batch
    return inputs.to(device), target.to(device), grid.to(device)


def evaluate(model: PencilDEQ, loader, device: torch.device) -> dict:
    model.eval()
    loss_sum = 0.0
    samples = 0
    elapsed = 0.0
    solver_abs = []
    solver_rel = []
    with torch.no_grad():
        for inputs, target, grid in loader:
            inputs, target, grid = inputs.to(device), target.to(device), grid.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            prediction = model(inputs, grid=grid, train_step=-1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - start
            batch_size = inputs.shape[0]
            loss_sum += float(relative_l2_sum(prediction, target).item())
            samples += batch_size
            result = model.last_solver_result
            if result is not None:
                solver_abs.append(result.best_abs_residual)
                solver_rel.append(result.best_rel_residual)
    return {
        "relative_l2": loss_sum / max(samples, 1),
        "samples": int(samples),
        "rough_eval_ms_per_sample": 1000.0 * elapsed / max(samples, 1),
        "batch_solver_best_abs_mean": float(np.mean(solver_abs)) if solver_abs else float("nan"),
        "batch_solver_best_rel_mean": float(np.mean(solver_rel)) if solver_rel else float("nan"),
    }


def _build_effective_config(protocol: NS01DirectProtocol, args: argparse.Namespace) -> dict:
    cfg = asdict(protocol)
    cfg.update(
        {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "num_workers": int(args.num_workers),
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "test_limit": args.test_limit,
        }
    )
    return cfg


def save_checkpoint(
    path: Path,
    model: PencilDEQ,
    optimizer,
    epoch: int,
    train_step: int,
    val_l2: float,
    *,
    reference_protocol: dict,
    effective_config: dict,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": int(epoch),
            "train_step": int(train_step),
            "validation_relative_l2": float(val_l2),
            "seed": int(seed),
            "reference_protocol": reference_protocol,
            "effective_config": effective_config,
            "realization": reference_protocol.get("realization", "Direct"),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    _validate_cli(args)
    protocol = _DEFAULT_PROTOCOL
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but CUDA is unavailable.")

    train_loader, validation_loader, test_loader = make_loaders(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle_seed=protocol.shuffle_seed,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
        test_limit=args.test_limit,
    )
    model = PencilDEQ(
        modes=protocol.modes,
        width=protocol.width,
        solver_steps=protocol.solver_steps,
        solver_tolerance=protocol.solver_tolerance,
        pretrain_steps=protocol.pretrain_steps,
        pretrain_unroll_steps=protocol.pretrain_unroll_steps,
        phantom_damping=protocol.phantom_damping,
        phantom_steps=protocol.phantom_steps,
        forward_relaxation=protocol.forward_relaxation,
        padding=protocol.padding,
        anderson_history=protocol.anderson_history,
        anderson_ridge=protocol.anderson_ridge,
        anderson_mixing=protocol.anderson_mixing,
    ).to(device)

    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Parameter count: {count_parameters(model):,}")

    run_dir = Path(args.output_dir) / f"seed_{args.seed}"
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else run_dir / "checkpoint_best.pt"

    reference_protocol = asdict(protocol)
    effective_config = _build_effective_config(protocol, args)

    if not args.evaluate:
        optimizer = Adam(
            model.parameters(),
            lr=protocol.learning_rate,
            betas=(0.9, 0.999),
            eps=1.0e-8,
            weight_decay=protocol.weight_decay,
        )
        train_step = 0
        best_validation = float("inf")
        run_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(args.epochs):
            model.train()
            train_loss_sum = 0.0
            train_samples = 0
            epoch_start = time.perf_counter()
            for batch in train_loader:
                inputs, target, grid = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(inputs, grid=grid, train_step=train_step)
                loss = relative_l2_sum(prediction, target)
                loss.backward()
                optimizer.step()
                train_step += 1
                train_loss_sum += float(loss.item())
                train_samples += inputs.shape[0]

            validation = evaluate(model, validation_loader, device)
            train_l2 = train_loss_sum / max(train_samples, 1)
            print(
                f"epoch={epoch:03d} train_l2={train_l2:.8f} "
                f"val_l2={validation['relative_l2']:.8f} "
                f"time={time.perf_counter() - epoch_start:.1f}s"
            )
            if validation["relative_l2"] < best_validation:
                best_validation = validation["relative_l2"]
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    epoch,
                    train_step,
                    best_validation,
                    reference_protocol=reference_protocol,
                    effective_config=effective_config,
                    seed=args.seed,
                )
                print(f"  saved validation-best checkpoint: {checkpoint_path}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    checkpoint_seed = int(checkpoint.get("seed", args.seed))
    if checkpoint_seed != args.seed:
        raise ValueError(
            f"Checkpoint seed {checkpoint_seed} does not match --seed {args.seed}."
        )

    if checkpoint.get("realization", protocol.realization) != protocol.realization:
        raise ValueError("This archive supports only the Direct realization.")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    test_metrics = evaluate(model, test_loader, device)
    test_metrics.update(
        {
            "seed": checkpoint_seed,
            "checkpoint": str(checkpoint_path),
            "validation_relative_l2": float(checkpoint.get("validation_relative_l2", float("nan"))),
            "method": "Pencil-DEQ",
            "realization": protocol.realization,
            "dataset": protocol.dataset,
            "solver_steps": protocol.solver_steps,
        }
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(test_metrics, indent=2, sort_keys=True))
    print(f"Saved test metrics: {metrics_path}")


if __name__ == "__main__":
    main()
