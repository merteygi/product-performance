"""Retail price ladder snapping (from notebook)."""

from __future__ import annotations

import numpy as np


LADDER_UNDER_10 = np.array(
    [
        0.99,
        1.50,
        1.99,
        2.50,
        2.99,
        3.50,
        3.99,
        4.50,
        4.99,
        5.50,
        5.99,
        6.50,
        6.99,
        7.50,
        7.99,
        8.50,
        8.99,
        9.50,
        9.99,
    ],
    dtype=float,
)


def map_custom_price(price: float, direction: str = "up") -> float:
    """Snap a price to the shop ladder. direction: 'up' or 'down'."""
    price = float(price)
    direction = direction.lower().strip()
    if direction not in {"up", "down"}:
        raise ValueError("direction must be 'up' or 'down'")

    if price < 10:
        if direction == "up":
            idx = np.searchsorted(LADDER_UNDER_10, price, side="right")
            idx = min(idx, len(LADDER_UNDER_10) - 1)
            return round(float(LADDER_UNDER_10[idx]), 2)
        idx = np.searchsorted(LADDER_UNDER_10, price, side="left") - 1
        idx = max(idx, 0)
        return round(float(LADDER_UNDER_10[idx]), 2)

    base = np.floor(price)
    candidates = np.array([base - 0.01, base + 0.50, base + 0.99, base + 1.50])
    candidates = candidates[candidates > 0]

    if direction == "up":
        above = candidates[candidates > price + 1e-9]
        result = above.min() if len(above) else candidates.max()
    else:
        below = candidates[candidates < price - 1e-9]
        result = below.max() if len(below) else candidates.min()
    return round(float(result), 2)
