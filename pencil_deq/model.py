from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .solver import AndersonResult, anderson


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weights1 = nn.Parameter(
            scale
            * torch.rand(
                self.in_channels,
                self.out_channels,
                self.modes1,
                self.modes2,
                dtype=torch.cfloat,
            )
        )
        self.weights2 = nn.Parameter(
            scale
            * torch.rand(
                self.in_channels,
                self.out_channels,
                self.modes1,
                self.modes2,
                dtype=torch.cfloat,
            )
        )

    @staticmethod
    def complex_multiply(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size = inputs.shape[0]
        inputs_ft = torch.fft.rfft2(inputs)
        modes1 = min(self.modes1, inputs.size(-2) // 2)
        modes2 = min(self.modes2, inputs.size(-1) // 2 + 1)
        outputs_ft = torch.zeros(
            batch_size,
            self.out_channels,
            inputs.size(-2),
            inputs.size(-1) // 2 + 1,
            dtype=inputs_ft.dtype,
            device=inputs.device,
        )
        if modes1 > 0 and modes2 > 0:
            outputs_ft[:, :, :modes1, :modes2] = self.complex_multiply(
                inputs_ft[:, :, :modes1, :modes2],
                self.weights1[:, :, :modes1, :modes2],
            )
            outputs_ft[:, :, -modes1:, :modes2] = self.complex_multiply(
                inputs_ft[:, :, -modes1:, :modes2],
                self.weights2[:, :, :modes1, :modes2],
            )
        return torch.fft.irfft2(outputs_ft, s=(inputs.size(-2), inputs.size(-1)))


class MLP2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int):
        super().__init__()
        self.layer1 = nn.Conv2d(in_channels, hidden_channels, 1)
        self.layer2 = nn.Conv2d(hidden_channels, out_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.gelu(self.layer1(inputs)))


class FNOTransition(nn.Module):
    """Input-injected FNO transition G_θ used inside the DEQ."""

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes, modes) for _ in range(3)]
        )
        self.pointwise_layers = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(3)])

    def forward(self, state: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        for spectral, pointwise in zip(self.spectral_layers, self.pointwise_layers):
            state = F.gelu(spectral(state) + pointwise(state) + injection)
        return state


class ChannelMatrix2d(nn.Module):
    """Dense C×C channel map shared across spatial locations (1×1 convolution)."""

    def __init__(self, channels: int, *, identity: bool):
        super().__init__()
        self.channels = int(channels)
        self.weight = nn.Parameter(torch.zeros(self.channels, self.channels))
        if identity:
            with torch.no_grad():
                self.weight.copy_(torch.eye(self.channels))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.channels:
            raise ValueError(
                f"Expected [B,{self.channels},H,W], got {tuple(inputs.shape)}"
            )
        batch_size, _, height, width = inputs.shape
        tokens = inputs.permute(0, 2, 3, 1).reshape(batch_size, height * width, self.channels)
        outputs = F.linear(tokens, self.weight, bias=None)
        return outputs.reshape(batch_size, height, width, self.channels).permute(0, 3, 1, 2).contiguous()


class PencilDEQ(nn.Module):
    """Pencil-DEQ (Direct realization).

    Residual (Eq. 3): R_P(z; x) = M z - S G_θ(z; h(x)) - B h(x)
    Fixed-point map (Eq. 4): T(z) = z - τ_f R_P(z; x)
    """

    def __init__(
        self,
        *,
        modes: int = 12,
        width: int = 32,
        in_channels: int = 2,
        out_channels: int = 1,
        padding: int = 9,
        solver_steps: int = 16,
        solver_tolerance: float = 1.0e-3,
        pretrain_steps: int = 300,
        pretrain_unroll_steps: int = 12,
        phantom_damping: float = 0.8,
        phantom_steps: int = 3,
        forward_relaxation: float = 1.0,
        anderson_history: int = 5,
        anderson_ridge: float = 1.0e-4,
        anderson_mixing: float = 1.0,
    ):
        super().__init__()
        self.width = int(width)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.padding = int(padding)
        self.solver_steps = int(solver_steps)
        self.solver_tolerance = float(solver_tolerance)
        self.pretrain_steps = int(pretrain_steps)
        self.pretrain_unroll_steps = int(pretrain_unroll_steps)
        self.phantom_damping = float(phantom_damping)
        self.phantom_steps = int(phantom_steps)
        self.forward_relaxation = float(forward_relaxation)
        self.anderson_history = int(anderson_history)
        self.anderson_ridge = float(anderson_ridge)
        self.anderson_mixing = float(anderson_mixing)
        self.realization = "Direct"

        # Backbone (same order as FNO-DEQ)
        self.lift = nn.Linear(self.in_channels + 2, self.width)
        self.decode_spectral = SpectralConv2d(self.width, self.width, int(modes), int(modes))
        self.decode_pointwise = nn.Conv2d(self.width, self.width, 1)
        self.transition = FNOTransition(self.width, int(modes))
        self.project = MLP2d(self.width, self.out_channels, self.width * 4)

        # Learned outer equation operators
        self.M = ChannelMatrix2d(self.width, identity=True)
        self.S = ChannelMatrix2d(self.width, identity=True)
        self.B = ChannelMatrix2d(self.width, identity=False)

        self.last_solver_result: AndersonResult | None = None

    @staticmethod
    def make_grid(batch_size: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        grid_x = torch.tensor(np.linspace(0, 1, height), dtype=torch.float32, device=device)
        grid_y = torch.tensor(np.linspace(0, 1, width), dtype=torch.float32, device=device)
        grid_x = grid_x.reshape(1, height, 1, 1).repeat(batch_size, 1, width, 1)
        grid_y = grid_y.reshape(1, 1, width, 1).repeat(batch_size, height, 1, 1)
        return torch.cat((grid_x, grid_y), dim=-1)

    def encode(self, inputs: torch.Tensor, grid: torch.Tensor | None) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"Expected inputs [B,H,W,C], got {tuple(inputs.shape)}")
        if grid is None:
            grid = self.make_grid(inputs.shape[0], inputs.shape[1], inputs.shape[2], inputs.device)
        elif grid.ndim == 3:
            grid = grid.unsqueeze(0).expand(inputs.shape[0], -1, -1, -1)
        if inputs.shape[:3] != grid.shape[:3]:
            raise ValueError(f"Input/grid mismatch: {tuple(inputs.shape)} vs {tuple(grid.shape)}")
        lifted = self.lift(torch.cat((inputs, grid), dim=-1)).permute(0, 3, 1, 2)
        return F.pad(lifted, [0, self.padding, 0, self.padding])

    def core(self, state: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        return self.transition(state, injection)

    def residual(self, state: torch.Tensor, injection: torch.Tensor, forcing: torch.Tensor | None = None) -> torch.Tensor:
        core_state = self.core(state, injection)
        forcing = self.B(injection) if forcing is None else forcing
        return self.M(state) - self.S(core_state) - forcing

    def fixed_point_map(self, injection: torch.Tensor):
        forcing = self.B(injection)

        def mapping(state: torch.Tensor) -> torch.Tensor:
            return state - self.forward_relaxation * self.residual(state, injection, forcing)

        return mapping

    def solve_state(self, injection: torch.Tensor, *, train_step: int) -> torch.Tensor:
        mapping = self.fixed_point_map(injection)
        state = torch.zeros_like(injection)

        # Initial unrolling (no Anderson) for early training
        if 0 <= train_step < self.pretrain_steps:
            for _ in range(self.pretrain_unroll_steps):
                state = mapping(state)
            self.last_solver_result = None
            return state

        result = anderson(
            mapping,
            state,
            max_steps=self.solver_steps,
            tolerance=self.solver_tolerance,
            history_size=self.anderson_history,
            ridge=self.anderson_ridge,
            mixing=self.anderson_mixing,
            stop_mode="abs",
        )
        self.last_solver_result = result
        state = result.result

        if self.training:
            state = state.requires_grad_()
            for _ in range(self.phantom_steps):
                state = (1.0 - self.phantom_damping) * state + self.phantom_damping * mapping(state)
        return state

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        grid: torch.Tensor | None = None,
        train_step: int = -1,
    ) -> torch.Tensor:
        injection = self.encode(inputs, grid)
        state = self.solve_state(injection, train_step=train_step)
        decoded = self.decode_spectral(state) + self.decode_pointwise(state)
        if self.padding > 0:
            decoded = decoded[..., : -self.padding, : -self.padding]
        return self.project(decoded).permute(0, 2, 3, 1)


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
