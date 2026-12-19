"""Compiled batch operations for LP valuation and deployment."""

import numpy as np
from numba import njit

from SAiFE_gym.gym.helpers.AMM_utils import get_position_value
from SAiFE_gym.gym.helpers.lp_fees import deposit, tracked_ranges, withdraw


_position_value = njit(cache=True)(get_position_value)


@njit(cache=True)
def _fraction(root, lower, upper):
    if root >= upper:
        return 0.0
    if root <= lower:
        return 1.0
    token0 = root**2 * (1.0 / root - 1.0 / upper)
    total = token0 + (root - lower)
    return token0 / total if total > 0 else 0.5


@njit(cache=True, boundscheck=True)
def position_sizes(paths, liquidity, initial, deployed, price, roots, lower, upper,
                    new_lower, new_upper, fee0, fee1, gas, swap_fee_rate):
    """Size each new position from principal, claimable fees and trading costs."""
    result = np.empty(len(paths))
    for i, path in enumerate(paths):
        p, root = price[path], roots[path]
        wealth = 0.0 if deployed[path] else initial[path]
        if liquidity[i] > 0:
            principal = _position_value(liquidity[i], p, root, lower[i], upper[i])
            wealth = principal + (fee0[i] * p + fee1[i])
            cost = gas[path]
            if swap_fee_rate and wealth > 0:
                old_alpha = _fraction(root, lower[i], upper[i])
                token0_share = (old_alpha * principal + fee0[i] * p) / wealth
                new_alpha = _fraction(root, new_lower[i], new_upper[i])
                cost += swap_fee_rate * abs(new_alpha - token0_share) * wealth
            wealth = max(wealth - cost, 0.0)
        unit = _position_value(1.0, p, root, new_lower[i], new_upper[i])
        result[i] = wealth / unit if unit > 0 else 0.0
    return result


@njit(cache=True, boundscheck=True)
def rebalance_batch(paths, anchor, position, grids, prices, costs, new_ticks, old_bounds, new_bounds):
    """Withdraw, resize and deploy on the selected rows of the native state."""
    liquidity, lower, upper, deployed, snap0, snap1, pending0, pending1 = position
    pool, fees0, fees1 = grids
    initial, price, roots = prices
    gas, rate = costs
    start, width = tracked_ranges(lower[paths], upper[paths], anchor, pool.shape[1])
    fee0, fee1 = withdraw(start, width, paths, liquidity, pool, fees0, fees1, snap0, snap1)
    sizes = position_sizes(paths, liquidity[paths], initial, deployed, price, roots,
                            *old_bounds, *new_bounds, fee0, fee1, gas, rate)
    lower[paths], upper[paths] = new_ticks
    liquidity[paths] = sizes
    for i, path in enumerate(paths):
        deployed[path] |= sizes[i] > 0
        pending0[path] = pending1[path] = 0.0
    start, width = tracked_ranges(new_ticks[0], new_ticks[1], anchor, pool.shape[1])
    snap0[paths], snap1[paths] = deposit(start, width, paths, liquidity, pool, fees0, fees1)


@njit(cache=True, boundscheck=True)
def validate_offsets(action, tau):
    offsets = action.copy()
    for i in range(len(action)):
        lower = min(max(np.rint(action[i, 0]), -tau), tau - 1)
        offsets[i, 0] = lower
        offsets[i, 1] = min(max(np.rint(action[i, 1]), lower + 1), tau)
    return offsets


@njit(cache=True, boundscheck=True)
def lp_metrics(liquidity, price, roots, lower, upper, initial, deployed, fee0, fee1):
    """Mark the deployed position, its token0 fraction and its token0 balance together."""
    value = np.empty(len(liquidity))
    alpha = np.zeros(len(liquidity))
    amount = np.zeros(len(liquidity))
    for i, size in enumerate(liquidity):
        if size <= 0:
            value[i] = 0.0 if deployed[i] else initial[i]
            continue
        p, root, lo, hi = price[i], roots[i], lower[i], upper[i]
        principal = _position_value(size, p, root, lo, hi)
        value[i] = principal + (fee0[i] * p + fee1[i])
        alpha[i] = _fraction(root, lo, hi)
        if root < hi:
            amount[i] = size * (1.0 / max(root, lo) - 1.0 / hi)
    return value, alpha, amount


@njit(cache=True, boundscheck=True)
def token0_fractions(roots, lower, upper):
    result = np.empty(len(roots))
    for i in range(len(roots)):
        result[i] = _fraction(roots[i], lower[i], upper[i])
    return result
