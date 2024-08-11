from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import custom_patterns_cfg


# self-define
def circle_pattern(cfg: custom_patterns_cfg.CirclePatternCfg, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a circular pattern with rays originating from a single circle and shooting outward.

    Args:
        cfg: The configuration instance containing the `radius` and `num_rays` parameters.
        device: The device to create the pattern on.

    Returns:
        The starting positions and outward directions of the rays.
    """
    if cfg.radius <= 0:
        raise ValueError(f"Radius must be greater than 0. Received: '{cfg.radius}'.")

    if cfg.num_rays <= 0:
        raise ValueError(f"Number of rays must be greater than 0. Received: '{cfg.num_rays}'.")

    # Generate angles from 0 to 2 * PI for the given number of rays
    angles = torch.linspace(0, 3 * 2 * torch.pi, 3 * cfg.num_rays, device=device)

    # Calculate ray start positions on the circle
    x = cfg.radius * torch.cos(angles)
    y = cfg.radius * torch.sin(angles)
    z = torch.tensor([-0.15] * cfg.num_rays + [0] * cfg.num_rays + [0.15] * cfg.num_rays, device=device)

    ray_starts = torch.stack([x, y, z], dim=-1)
    # ray_starts = torch.tensor([[0,0,0.1]],device=device)

    # Ray directions are outward from the center along the circle's radius
    ray_directions = torch.zeros_like(ray_starts)
    ray_directions[:, 0] = x
    ray_directions[:, 1] = y
    # ray_directions[:,2] = 1

    # Normalize the directions to ensure unit vectors
    ray_directions = torch.nn.functional.normalize(ray_directions, dim=-1)

    return ray_starts, ray_directions
