"""Advanced geometry-aware PINN architectures, adaptive loss, RAR, and training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from physics.materials_library import DimensionlessScale, MaterialProperty
from physics.transient_heat import (
    BoundaryConditionSpec,
    boundary_operator_residual,
    transient_heat_residual,
)


def _get_activation(name: str) -> nn.Module:
    mapping = {
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {list(mapping)}")
    return mapping[key]()


class FourierFeatureEmbedding(nn.Module):
    """Deterministic Random Fourier Feature mapping for (x, y, z, t)."""

    def __init__(self, in_dim: int = 4, mapping_size: int = 32, scale: float = 2.0, seed: int = 42):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        B = torch.randn(in_dim, mapping_size, generator=gen) * scale
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class ResidualBlock(nn.Module):
    """Two-layer residual block with skip connection."""

    def __init__(self, width: int, activation: str = "tanh"):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act1 = _get_activation(activation)
        self.act2 = _get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.fc1(x))
        h = self.fc2(h)
        return self.act2(x + h)


class AdvancedThermalPINN(nn.Module):
    """Configurable PINN supporting MLP, ResNet, Fourier features, and hard IC."""

    def __init__(
        self,
        in_dim: int = 4,
        width: int = 64,
        depth: int = 4,
        arch: str = "resnet",
        activation: str = "tanh",
        fourier_features: int = 32,
        fourier_scale: float = 1.5,
        hard_ic_theta: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.arch = arch.lower()
        self.hard_ic_theta = hard_ic_theta

        if self.arch == "fourier_resnet":
            self.embed: Optional[nn.Module] = FourierFeatureEmbedding(
                in_dim=in_dim, mapping_size=fourier_features, scale=fourier_scale, seed=seed
            )
            feat_dim = fourier_features * 2
        else:
            self.embed = None
            feat_dim = in_dim

        self.in_proj = nn.Sequential(nn.Linear(feat_dim, width), _get_activation(activation))

        if self.arch in {"resnet", "fourier_resnet"}:
            n_blocks = max(1, (depth - 1) // 2)
            self.blocks = nn.ModuleList(
                [ResidualBlock(width, activation=activation) for _ in range(n_blocks)]
            )
        elif self.arch == "mlp":
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(width, width), _get_activation(activation))
                    for _ in range(max(1, depth - 1))
                ]
            )
        else:
            raise ValueError(f"Unsupported arch '{arch}'. Use 'mlp', 'resnet', or 'fourier_resnet'.")

        self.out_proj = nn.Linear(width, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords expected in [-1, 1]^3 x [0, 1]
        h = self.embed(coords) if self.embed is not None else coords
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(h)
        if self.hard_ic_theta is not None:
            # Exact initial condition at t* = 0: theta(x, 0) = hard_ic_theta
            t_star = coords[:, -1:]
            return self.hard_ic_theta + t_star * raw
        return raw


@dataclass
class TrainingConfig:
    epochs: int = 200
    lr: float = 1e-3
    lbfgs_steps: int = 0
    grad_clip: Optional[float] = 1.0
    early_stop_patience: int = 40
    early_stop_tol: float = 1e-6
    adaptive_weights: bool = True
    rar_interval: int = 0
    rar_points: int = 128
    seed: int = 42
    w_pde: float = 1.0
    w_ic: float = 1.0
    w_bc: float = 1.0
    w_sensor: float = 1.0


class PINNTrainer:
    """Trainer with adaptive loss weighting, LR scheduling, RAR, L-BFGS, and checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        material: MaterialProperty,
        scale: DimensionlessScale,
        config: TrainingConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.material = material
        self.scale = scale
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.loss_ema: Dict[str, float] = {}

    def _balance_weight(self, name: str, loss_val: torch.Tensor, base_w: float) -> float:
        if not self.config.adaptive_weights:
            return base_w
        val = float(loss_val.detach().item())
        prev = self.loss_ema.get(name, val)
        ema = 0.9 * prev + 0.1 * val
        self.loss_ema[name] = max(ema, 1e-8)
        # Soft inverse-magnitude balancing capped to [0.2, 5.0]
        mean_ema = sum(self.loss_ema.values()) / max(len(self.loss_ema), 1)
        ratio = mean_ema / self.loss_ema[name]
        return base_w * float(min(max(ratio, 0.2), 5.0))

    def compute_losses(
        self,
        x_pde: torch.Tensor,
        x_ic: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        bc_batches: Optional[List[Tuple[torch.Tensor, torch.Tensor, BoundaryConditionSpec]]] = None,
        sensor_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        res_pde = transient_heat_residual(self.model, x_pde, self.material, self.scale)
        loss_pde = torch.mean(res_pde**2)
        total = self._balance_weight("pde", loss_pde, self.config.w_pde) * loss_pde
        breakdown = {"pde": float(loss_pde.detach().item())}

        if x_ic is not None:
            pts_ic, target_theta = x_ic
            pred_ic = self.model(pts_ic)
            loss_ic = torch.mean((pred_ic - target_theta) ** 2)
            total = total + self._balance_weight("ic", loss_ic, self.config.w_ic) * loss_ic
            breakdown["ic"] = float(loss_ic.detach().item())

        if bc_batches:
            loss_bc = torch.tensor(0.0, device=self.device)
            for pts_bc, normals_bc, spec in bc_batches:
                res_bc = boundary_operator_residual(
                    self.model, pts_bc, normals_bc, spec, self.material, self.scale
                )
                loss_bc = loss_bc + torch.mean(res_bc**2)
            loss_bc = loss_bc / len(bc_batches)
            total = total + self._balance_weight("bc", loss_bc, self.config.w_bc) * loss_bc
            breakdown["bc"] = float(loss_bc.detach().item())

        if sensor_batch is not None:
            pts_s, target_s = sensor_batch
            pred_s = self.model(pts_s)
            loss_s = torch.mean((pred_s - target_s) ** 2)
            total = total + self._balance_weight("sensor", loss_s, self.config.w_sensor) * loss_s
            breakdown["sensor"] = float(loss_s.detach().item())

        breakdown["total"] = float(total.detach().item())
        return total, breakdown

    def fit(
        self,
        x_pde: torch.Tensor,
        x_ic: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        bc_batches: Optional[List[Tuple[torch.Tensor, torch.Tensor, BoundaryConditionSpec]]] = None,
        sensor_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rar_sampler: Optional[Callable[[int], torch.Tensor]] = None,
        progress_cb: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ) -> List[Dict[str, float]]:
        torch.manual_seed(self.config.seed)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(self.config.epochs, 1), eta_min=self.config.lr * 0.05
        )

        history: List[Dict[str, float]] = []
        best_loss = float("inf")
        stale_epochs = 0

        for epoch in range(1, self.config.epochs + 1):
            optimizer.zero_grad()
            total, breakdown = self.compute_losses(x_pde, x_ic, bc_batches, sensor_batch)
            total.backward()
            if self.config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            optimizer.step()
            scheduler.step()

            breakdown["epoch"] = epoch
            history.append(breakdown)
            if progress_cb is not None:
                progress_cb(epoch, breakdown)

            # Residual-based Adaptive Refinement (RAR)
            if (
                rar_sampler is not None
                and self.config.rar_interval > 0
                and epoch % self.config.rar_interval == 0
            ):
                cand = rar_sampler(self.config.rar_points * 3).to(self.device)
                res_cand = transient_heat_residual(self.model, cand, self.material, self.scale)
                top_idx = torch.topk(torch.abs(res_cand.squeeze(-1)), k=self.config.rar_points).indices
                x_pde = torch.cat([x_pde, cand[top_idx].detach()], dim=0)

            if breakdown["total"] < best_loss - self.config.early_stop_tol:
                best_loss = breakdown["total"]
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.early_stop_patience:
                    break

        if self.config.lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS(
                self.model.parameters(), max_iter=self.config.lbfgs_steps, line_search_fn="strong_wolfe"
            )

            def closure() -> torch.Tensor:
                lbfgs.zero_grad()
                loss, _ = self.compute_losses(x_pde, x_ic, bc_batches, sensor_batch)
                loss.backward()
                return loss

            lbfgs.step(closure)

        return history

    def save_checkpoint(self, path: str | Path, extra: Optional[Dict] = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "config": asdict(self.config),
            "material": self.material.to_dict(),
            "scale": self.scale.to_dict(),
            "extra": extra or {},
        }
        torch.save(payload, out)
        return out

    def load_checkpoint(self, path: str | Path) -> Dict:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        return ckpt
