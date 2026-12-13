import math

import torch
from einops import repeat, rearrange
from torch import nn


def convert_wind_components_to_velocity_and_direction(wind_u: torch.Tensor,
                                                      wind_v: torch.Tensor) -> dict[str, torch.Tensor]:
    """Convert `[H, W]` wind components `(u, v)` (m/s, moving-towards) to speed and direction.

    Returns:
        Dict with `wind_velocity` (m/s, `[H, W]`) and `wind_towards_direction`
        (degrees CCW from +x / East, `[H, W]`). `NaN` entries are zeroed.
    """
    assert wind_u.shape == wind_v.shape

    wind_u = wind_u.clone()
    wind_v = wind_v.clone()
    wind_u[torch.isnan(wind_u)] = 0
    wind_v[torch.isnan(wind_v)] = 0

    wind_velocity = torch.sqrt(wind_u ** 2 + wind_v ** 2)
    wind_towards_direction = (torch.rad2deg(
        torch.arctan2(wind_v, wind_u)) + 360) % 360

    return {
        'wind_velocity': wind_velocity,
        'wind_towards_direction': wind_towards_direction,
    }


def calculate_slope(altitude: torch.Tensor, cell_size: torch.Tensor) -> torch.Tensor:
    """Compute directional terrain slope (degrees, `[H, W, 3, 3]`) from `[H, W]` elevation (m) and scalar `cell_size` (m)."""
    assert cell_size.shape == ()

    altitude = repeat(altitude, 'h w -> 1 1 h w')
    altitude = nn.functional.pad(altitude, (1, 1, 1, 1), mode='replicate')
    kernels = repeat(torch.tensor([
        [[1., 0., 0.],
         [0., -1., 0.],
         [0., 0., 0.]],  # top-left
        [[0., 1., 0.],
         [0., -1., 0.],
         [0., 0., 0.]],  # top
        [[0., 0., 1.],
         [0., -1., 0.],
         [0., 0., 0.]],  # top-right
        [[0., 0., 0.],
         [1., -1., 0.],
         [0., 0., 0.]],  # left
        [[0., 0., 0.],
         [0., 0., 0.],
         [0., 0., 0.]],  # self
        [[0., 0., 0.],
         [0., -1., 1.],
         [0., 0., 0.]],  # right
        [[0., 0., 0.],
         [0., -1., 0.],
         [1., 0., 0.]],  # bottom-left
        [[0., 0., 0.],
         [0., -1., 0.],
         [0., 1., 0.]],  # bottom
        [[0., 0., 0.],
         [0., -1., 0.],
         [0., 0., 1.]],  # bottom-right
    ], dtype=altitude.dtype, device=altitude.device), 'c h w -> c 1 h w')

    diffs = rearrange(nn.functional.conv2d(altitude, kernels), '1 c h w -> c h w')

    diffs[[1, 3, 5, 7]] /= cell_size
    diffs[[0, 2, 6, 8]] /= (cell_size * math.sqrt(2.0))

    slope = rearrange(torch.rad2deg(torch.arctan(diffs)), '(a b) h w -> h w a b', a=3, b=3)

    return slope


def jaccard_index(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Return Intersection-over-Union (Jaccard index) between two boolean masks."""
    assert y_true.dtype == y_pred.dtype == torch.bool

    intersection = torch.sum(y_true & y_pred).float()
    union = torch.sum(y_true | y_pred).float()
    if union == 0:
        return 1.0
    jaccard = intersection / union

    return jaccard.item()


def manhattan_distance(tensor1: torch.Tensor, tensor2: torch.Tensor):
    """Return L1 (Manhattan) distance between two same-shape tensors."""
    assert tensor1.shape == tensor2.shape

    abs_diff = torch.abs(tensor1 - tensor2)
    manhattan_dist = torch.sum(abs_diff)

    return manhattan_dist.item()
