"""Batched LP accounting over the tracked portion of each position."""

from typing import NamedTuple

import numpy as np
from numba import njit

from SAiFE_gym._numeric import padded_sum


@njit(cache=True, boundscheck=True)
def tracked_ranges(lower, upper, anchor, size):
    start = np.empty(len(lower), dtype=np.int64)
    width = np.empty_like(start)
    for i in range(len(lower)):
        start[i] = min(max(int(lower[i]) - anchor, 0), size)
        stop = min(int(upper[i]) - anchor, size)
        width[i] = max(stop - start[i], 0)
    return start, width


@njit(cache=True, error_model="numpy")
def _gross_fees(start_ticks, widths, paths, liquidity, pool_grid, fees0, fees1):
    """Reuse one pair of work rows for the entire batch."""
    gross0 = np.empty(len(paths))
    gross1 = np.empty(len(paths))
    lanes = np.empty(8)
    weighted0 = np.empty(widths.max() if len(paths) else 0)
    weighted1 = np.empty_like(weighted0)
    for i, path in enumerate(paths):
        start, width = start_ticks[i], widths[i]
        if not 0 <= path < len(liquidity) or start < 0 or start + width > pool_grid.shape[1]:
            raise IndexError("invalid path or tracked tick range")
        for j in range(width):
            tick = start + j
            pool = pool_grid[path, tick]
            share = liquidity[path] / pool if pool > 0 else 0.0
            weighted0[j] = fees0[path, tick] * share
            weighted1[j] = fees1[path, tick] * share
        gross0[i] = padded_sum(weighted0[:width], start, pool_grid.shape[1], lanes)
        gross1[i] = padded_sum(weighted1[:width], start, pool_grid.shape[1], lanes)
    return gross0, gross1


@njit(cache=True, boundscheck=True)
def withdraw(start_ticks, widths, paths, liquidity, pool_grid, fees0, fees1, snapshot0, snapshot1):
    """Collect only post-entry fees before removing the LP's liquidity."""
    fee0, fee1 = _gross_fees(start_ticks, widths, paths, liquidity, pool_grid, fees0, fees1)
    for i, path in enumerate(paths):
        size = liquidity[path]
        if size <= 0:
            continue
        gross0, gross1 = fee0[i], fee1[i]
        fee0[i] = max(gross0 - snapshot0[path], 0.0)
        fee1[i] = max(gross1 - snapshot1[path], 0.0)
        ratio0 = fee0[i] / gross0 if gross0 > 0 else 0.0
        ratio1 = fee1[i] / gross1 if gross1 > 0 else 0.0
        for tick in range(start_ticks[i], start_ticks[i] + widths[i]):
            pool = pool_grid[path, tick]
            share = size / pool if pool > 0 else 0.0
            fees0[path, tick] -= fees0[path, tick] * share * ratio0
            fees1[path, tick] -= fees1[path, tick] * share * ratio1
            pool_grid[path, tick] -= size
    return fee0, fee1


@njit(cache=True, boundscheck=True)
def deposit(start_ticks, widths, paths, liquidity, pool_grid, fees0, fees1):
    """Take entry snapshots after the new liquidity is in the pool."""
    for i, path in enumerate(paths):
        for tick in range(start_ticks[i], start_ticks[i] + widths[i]):
            pool_grid[path, tick] += liquidity[path]
    return _gross_fees(start_ticks, widths, paths, liquidity, pool_grid, fees0, fees1)


class FeeCache(NamedTuple):
    """Cache the actual summands, independent of how liquidity or fees changed."""

    start: np.ndarray
    width: np.ndarray
    weighted0: np.ndarray
    weighted1: np.ndarray
    gross0: np.ndarray
    gross1: np.ndarray
    num_ticks: int

    @classmethod
    def create(cls, n, width, size):
        return cls(np.full(n, -1), np.zeros(n, dtype=np.int64),
                   np.zeros((n, width)), np.zeros((n, width)),
                   np.zeros(n), np.zeros(n), size)


class _PositionFeeInputs(NamedTuple):
    """Rows whose weighted fees or position bounds changed since the last step."""

    start: np.ndarray
    width: np.ndarray
    paths: np.ndarray

    def gross_fees(self, cache):
        _sum_changed(self.start, self.width, self.paths, cache.weighted0, cache.weighted1,
                     cache.gross0, cache.gross1, cache.num_ticks)
        return cache.gross0, cache.gross1


@njit(cache=True)
def _sum_changed(starts, widths, paths, weighted0, weighted1, gross0, gross1, num_ticks):
    lanes = np.empty(8)
    for i, path in enumerate(paths):
        start, width = starts[i], widths[i]
        gross0[path] = padded_sum(weighted0[path, :width], start, num_ticks, lanes)
        gross1[path] = padded_sum(weighted1[path, :width], start, num_ticks, lanes)


@njit(cache=True, error_model="numpy")
def changed_positions(cache, lower, upper, anchor, liquidity, pool, fees0, fees1):
    """Read live grid values once, including edits made through raw state references."""
    n, size = pool.shape
    if len(lower) != n or len(upper) != n:
        raise ValueError("expected one LP range per trajectory")
    starts, widths = tracked_ranges(lower, upper, anchor, size)
    paths = np.empty(n, dtype=np.int64)
    if n and widths.max() > cache.weighted0.shape[1]:
        return starts, widths, paths, True

    # Compact changed ranges in place. The write index never passes the read index.
    count = 0
    for path in range(n):
        start, width = starts[path], widths[path]
        dirty = cache.start[path] != start or cache.width[path] != width
        for j in range(width):
            tick = start + j
            total = pool[path, tick]
            share = liquidity[path] / total if total > 0 else 0.0
            weighted0 = fees0[path, tick] * share
            weighted1 = fees1[path, tick] * share
            dirty |= (cache.weighted0[path, j] != weighted0) | (cache.weighted1[path, j] != weighted1)
            cache.weighted0[path, j] = weighted0
            cache.weighted1[path, j] = weighted1
        if dirty:
            cache.start[path] = starts[count] = start
            cache.width[path] = widths[count] = width
            paths[count] = path
            count += 1
    return starts[:count], widths[:count], paths[:count], False


@njit(cache=True, boundscheck=True)
def accrue(gross0, gross1, snapshot0, snapshot1, pending0, pending1, collected0, collected1):
    """Snapshots remain live even on cache hits. Only positive deltas are income."""
    net0 = np.empty(len(gross0))
    net1 = np.empty(len(gross1))
    for i in range(len(gross0)):
        net0[i] = max(gross0[i] - snapshot0[i], 0.0)
        net1[i] = max(gross1[i] - snapshot1[i], 0.0)
        collected0[i] += max(net0[i] - pending0[i], 0.0)
        collected1[i] += max(net1[i] - pending1[i], 0.0)
    return net0, net1
