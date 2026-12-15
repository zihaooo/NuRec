# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""road_top's coplanar term (lambdas.coplanar, 2026-12-02): the slope map and the spread along the road's normal."""

import math

import numpy as np
import torch

from nurec.libs.losses.models.render_losses import road_slope_map, sigma_along


CELL = 0.2


def _plane(a: float, b: float, nx: int = 60, ny: int = 50) -> np.ndarray:
    x = (np.arange(nx) + 0.5) * CELL
    y = (np.arange(ny) + 0.5) * CELL
    return (a * x[None, :] + b * y[:, None]).astype(np.float32)


def test_slope_map_recovers_a_plane_inside_the_road():
    z = _plane(0.024, -0.011)
    z[:, :5] = np.nan  # off the road
    gx, gy = road_slope_map(z, CELL, 3.0)
    inner = (slice(15, -15), slice(25, -15))  # at least half a window from any edge or hole
    np.testing.assert_allclose(gx[inner], 0.024, atol=1e-6)
    np.testing.assert_allclose(gy[inner], -0.011, atol=1e-6)
    assert np.isfinite(gx).all() and np.isfinite(gy).all()


def test_slope_map_window_rounds_to_odd_squares():
    z = _plane(0.01, 0.0)
    for w in (0.2, 1.0, 3.0, 5.0):  # 1 -> 3 squares (minimum), 5, 15, 25
        gx, _ = road_slope_map(z, CELL, w)
        np.testing.assert_allclose(gx[20:30, 20:40], 0.01, atol=1e-6)


def _normal(slope_x: float) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.tensor([[-slope_x, 0.0, 1.0]], dtype=torch.float64), dim=-1)


def test_level_sheet_on_a_slope_spreads_across_the_road():
    scales = torch.tensor([[2.0, 0.5, 1e-4]], dtype=torch.float64)
    level = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)  # wxyz identity: the sheet lies level
    s = float(sigma_along(level, scales, _normal(0.024)))
    assert abs(s - 2.0 * 0.024 / math.hypot(1, 0.024)) < 1e-6  # ~4.8 cm: length x slope mismatch


def test_sheet_tilted_into_the_road_plane_is_thin_across_it():
    t = math.atan(0.024)  # rotate about y by -t: the long x axis rises with the road
    q = torch.tensor([[math.cos(-t / 2), 0.0, math.sin(-t / 2), 0.0]], dtype=torch.float64)
    scales = torch.tensor([[2.0, 0.5, 1e-4]], dtype=torch.float64)
    assert float(sigma_along(q, scales, _normal(0.024))) < 2e-4
    assert float(sigma_along(q, scales, _normal(0.0))) > 0.04  # the same sheet is no longer level


def test_gradients_reach_rotations_and_scales():
    q = torch.tensor([[0.99, 0.05, -0.08, 0.03]], dtype=torch.float32, requires_grad=True)
    scales = torch.tensor([[1.5, 0.3, 0.001]], dtype=torch.float32, requires_grad=True)
    qn = torch.nn.functional.normalize(q, dim=-1)
    sigma_along(qn, scales, _normal(0.03).float()).sum().backward()
    assert q.grad is not None and q.grad.abs().sum() > 0
    assert scales.grad is not None and scales.grad[0, 0] > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
