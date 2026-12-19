import abc
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numba import njit

from SAiFE_gym._numeric import padded_sum
from SAiFE_gym.gym.index_names import (
    ASSET_PRICE_KEY,
    FEES0_KEY,
    FEES1_KEY,
    POOL_CURRENT_TICK_KEY,
    POOL_LIQUIDITY_ARRAY_KEY,
    POOL_SQRT_PRICE_KEY,
)
from SAiFE_gym.stochastic_processes.StochasticProcessModel import StochasticProcessModel


@dataclass
class SwapResult:
    """Vectorized metadata for one swap side.

    ``amounts`` is the curve/net input amount used as the fee basis by fee
    accounting. For some impact models this equals crossed-tick capacity; for
    sampled gross-input arrivals it is the post-fee input that reaches the AMM
    curve.
    """

    trajectories: np.ndarray
    fee_key: str
    fee_indices: np.ndarray
    amounts: np.ndarray
    direction: int


@dataclass
class OrderExecutionResult:
    """Vectorized metadata for explicit liquidity-taker order execution."""

    order_input: np.ndarray
    executed_input: np.ndarray
    unfilled_input: np.ndarray
    curve_input: np.ndarray
    tick_movement: np.ndarray
    direction: np.ndarray
    token0_delta: np.ndarray
    token1_delta: np.ndarray
    fee_input: np.ndarray
    swap_results: tuple[SwapResult, ...]


class PriceImpactModel(StochasticProcessModel):
    """Base class for AMM price-impact rules.

    SAiFE price impact is an AMM pool-state transition, not a scalar execution
    price adjustment. Stateless models can use the default empty process state.
    """

    def __init__(self, num_trajectories: int = 1, seed: int = None):
        empty_state = np.empty((1, 0))
        super().__init__(
            min_value=empty_state,
            max_value=empty_state,
            step_size=None,
            terminal_time=0.0,
            initial_state=empty_state,
            num_trajectories=num_trajectories,
            seed=seed,
        )

    def update(self, arrivals: np.ndarray, fills: np.ndarray, action: np.ndarray, state: dict = None):
        return self.current_state

    @abc.abstractmethod
    def process_swap(
        self,
        state: dict,
        active: np.ndarray,
        direction: int,
        *,
        tick_lower_global: int,
        sqrt_grid: np.ndarray,
        num_ticks: int,
        fee_multiplier: float = 0.0,
    ) -> Optional[SwapResult]:
        pass

    def process_order_sizes(
        self,
        state: dict,
        order_sizes: np.ndarray,
        *,
        tick_lower_global: int,
        sqrt_grid: np.ndarray,
        num_ticks: int,
        fee_multiplier: float = 0.0,
    ) -> OrderExecutionResult:
        """
        Execute signed explicit liquidity-taker sizes using full tick intervals.

        Positive orders are gross token1 input used to buy token0 from the
        pool. Negative orders are gross token0 input sold to the pool. Fees
        are paid from this gross input budget. Any amount that cannot cross a
        complete tick interval remains unfilled.
        """
        if sqrt_grid is None or tick_lower_global is None:
            raise ValueError("sqrt_grid is not initialized. Build/reset the environment first.")

        orders = np.asarray(order_sizes, dtype=np.float64).reshape(
            self.num_trajectories, -1
        )
        if orders.shape[1] != 1:
            raise ValueError(
                "order_sizes must have shape (num_trajectories, 1) or "
                "(num_trajectories,)"
            )
        orders = orders[:, 0]

        tick_before = state[POOL_CURRENT_TICK_KEY].astype(np.int64).copy()
        curve_abs = np.zeros(self.num_trajectories, dtype=np.float64)
        output_abs = np.zeros(self.num_trajectories, dtype=np.float64)
        tick_movement = np.zeros(self.num_trajectories, dtype=np.int64)
        direction = np.sign(orders).astype(np.int64)
        swap_results = []
        gross_multiplier = 1.0 + float(fee_multiplier)

        (
            buy_exec,
            buy_output,
            buy_move,
            buy_traj,
            buy_fee_idx,
            buy_amounts,
        ) = self._execute_full_tick_orders(
            state,
            np.abs(orders),
            orders > 0.0,
            direction=1,
            tick_lower_global=tick_lower_global,
            sqrt_grid=sqrt_grid,
            num_ticks=num_ticks,
            gross_multiplier=gross_multiplier,
        )
        (
            sell_exec,
            sell_output,
            sell_move,
            sell_traj,
            sell_fee_idx,
            sell_amounts,
        ) = self._execute_full_tick_orders(
            state,
            np.abs(orders),
            orders < 0.0,
            direction=-1,
            tick_lower_global=tick_lower_global,
            sqrt_grid=sqrt_grid,
            num_ticks=num_ticks,
            gross_multiplier=gross_multiplier,
        )

        curve_abs += buy_exec + sell_exec
        output_abs += buy_output + sell_output
        tick_movement += buy_move - sell_move

        if buy_amounts.size:
            swap_results.append(
                SwapResult(
                    trajectories=buy_traj,
                    fee_key=FEES1_KEY,
                    fee_indices=buy_fee_idx,
                    amounts=buy_amounts,
                    direction=1,
                )
            )
        if sell_amounts.size:
            swap_results.append(
                SwapResult(
                    trajectories=sell_traj,
                    fee_key=FEES0_KEY,
                    fee_indices=sell_fee_idx,
                    amounts=sell_amounts,
                    direction=-1,
                )
            )

        new_tick = tick_before + tick_movement
        state[POOL_CURRENT_TICK_KEY] = new_tick
        state[POOL_SQRT_PRICE_KEY] = sqrt_grid[new_tick - tick_lower_global]

        executed_abs = curve_abs * gross_multiplier
        executed_input = direction * executed_abs
        curve_input = direction * curve_abs
        fee_input = curve_abs * float(fee_multiplier)
        token0_delta = np.zeros(self.num_trajectories, dtype=np.float64)
        token1_delta = np.zeros(self.num_trajectories, dtype=np.float64)
        buy_mask = orders > 0.0
        sell_mask = orders < 0.0
        token0_delta[buy_mask] = output_abs[buy_mask]
        token1_delta[buy_mask] = -executed_abs[buy_mask]
        token0_delta[sell_mask] = -executed_abs[sell_mask]
        token1_delta[sell_mask] = output_abs[sell_mask]
        return OrderExecutionResult(
            order_input=orders.copy(),
            executed_input=executed_input,
            unfilled_input=orders - executed_input,
            curve_input=curve_input,
            tick_movement=tick_movement.copy(),
            direction=direction.copy(),
            token0_delta=token0_delta,
            token1_delta=token1_delta,
            fee_input=fee_input,
            swap_results=tuple(swap_results),
        )

    def _execute_full_tick_orders(
        self,
        state: dict,
        abs_orders: np.ndarray,
        active: np.ndarray,
        direction: int,
        *,
        tick_lower_global: int,
        sqrt_grid: np.ndarray,
        num_ticks: int,
        gross_multiplier: float,
    ):
        """Return executable full tick intervals for one explicit order side."""
        executed = np.zeros(self.num_trajectories, dtype=np.float64)
        output = np.zeros(self.num_trajectories, dtype=np.float64)
        tick_move = np.zeros(self.num_trajectories, dtype=np.int64)
        if not np.any(active):
            empty_int = np.array([], dtype=np.int64)
            empty_float = np.array([], dtype=np.float64)
            return executed, output, tick_move, empty_int, empty_int, empty_float

        current_tick = state[POOL_CURRENT_TICK_KEY].astype(np.int64)
        idx_all = current_tick - tick_lower_global
        traj = np.flatnonzero(active)
        idx = idx_all[traj]
        requested = abs_orders[traj]

        if direction == 1:
            max_tick_move = np.maximum(num_ticks - idx, 0)
        elif direction == -1:
            max_tick_move = np.maximum(idx, 0)
        else:
            raise ValueError("direction must be -1 for sell or 1 for buy")

        max_crossed = int(max_tick_move.max()) if max_tick_move.size else 0
        if max_crossed == 0:
            empty_int = np.array([], dtype=np.int64)
            empty_float = np.array([], dtype=np.float64)
            return executed, output, tick_move, empty_int, empty_int, empty_float

        offsets = np.arange(max_crossed, dtype=np.int64)
        if direction == 1:
            interval_indices = idx[:, None] + offsets[None, :]
        else:
            interval_indices = idx[:, None] - 1 - offsets[None, :]

        valid = offsets[None, :] < max_tick_move[:, None]
        interval_indices_safe = np.clip(interval_indices, 0, num_ticks - 1)
        liquidity = (
            state[POOL_LIQUIDITY_ARRAY_KEY][traj[:, None], interval_indices_safe]
            * valid
        )
        capacities = self._interval_input_capacity(
            liquidity,
            interval_indices_safe,
            sqrt_grid,
            direction,
        ) * valid
        outputs = self._interval_output_amount(
            liquidity,
            interval_indices_safe,
            sqrt_grid,
            direction,
        ) * valid

        gross_costs = capacities * gross_multiplier
        cumulative = np.cumsum(gross_costs, axis=1)
        crossed = valid & (cumulative <= requested[:, None] + 1e-12)
        tick_move[traj] = crossed.sum(axis=1)
        executed[traj] = np.sum(capacities * crossed, axis=1)
        output[traj] = np.sum(outputs * crossed, axis=1)

        if not np.any(crossed):
            empty_int = np.array([], dtype=np.int64)
            empty_float = np.array([], dtype=np.float64)
            return executed, output, tick_move, empty_int, empty_int, empty_float

        fee_indices = interval_indices_safe[crossed]
        fee_traj = np.broadcast_to(traj[:, None], interval_indices_safe.shape)[crossed]
        amounts = capacities[crossed]
        return executed, output, tick_move, fee_traj, fee_indices, amounts

    @staticmethod
    def _interval_input_capacity(
        liquidity: np.ndarray,
        interval_indices: np.ndarray,
        sqrt_grid: np.ndarray,
        direction: int,
    ) -> np.ndarray:
        if direction == -1:
            return liquidity * (
                1.0 / sqrt_grid[interval_indices]
                - 1.0 / sqrt_grid[interval_indices + 1]
            )
        return liquidity * (
            sqrt_grid[interval_indices + 1]
            - sqrt_grid[interval_indices]
        )

    @staticmethod
    def _interval_output_amount(
        liquidity: np.ndarray,
        interval_indices: np.ndarray,
        sqrt_grid: np.ndarray,
        direction: int,
    ) -> np.ndarray:
        if direction == -1:
            return liquidity * (
                sqrt_grid[interval_indices + 1]
                - sqrt_grid[interval_indices]
            )
        return liquidity * (
            1.0 / sqrt_grid[interval_indices]
            - 1.0 / sqrt_grid[interval_indices + 1]
        )


class OneTickUniswapV3PriceImpact(PriceImpactModel):
    """One-tick Uniswap V3 lattice impact model.

    Each active sell token0 arrival moves the pool down one tick. Each active
    buy token0 arrival moves the pool up one tick. Trade size and fees are
    computed from active liquidity at the crossed interval and returned for
    separate fee accounting.
    """

    def process_swap(
        self,
        state: dict,
        active: np.ndarray,
        direction: int,
        *,
        tick_lower_global: int,
        sqrt_grid: np.ndarray,
        num_ticks: int,
        fee_multiplier: float = 0.0,
    ) -> Optional[SwapResult]:
        current = state[POOL_CURRENT_TICK_KEY]
        pool = state[POOL_LIQUIDITY_ARRAY_KEY]
        if pool.ndim == 1 or (pool.shape[0] == 1 and len(current) > 1):
            pool = np.broadcast_to(pool, (len(current), num_ticks))
        result = _one_tick_swaps(pool, sqrt_grid, np.asarray(active), current,
                                 direction, tick_lower_global, num_ticks)
        if result is None:
            return None
        new_tick, roots, paths, fee_ticks, amounts = result
        state[POOL_CURRENT_TICK_KEY] = new_tick
        state[POOL_SQRT_PRICE_KEY] = roots
        fee_key = FEES0_KEY if direction == -1 else FEES1_KEY
        return SwapResult(paths, fee_key, fee_ticks, amounts, direction)


@njit(cache=True, inline="always")
def _capacity(liquidity, grid, tick, direction):
    if direction == 1:
        return liquidity * (grid[tick + 1] - grid[tick])
    return liquidity * (1.0 / grid[tick] - 1.0 / grid[tick + 1])


@njit(cache=True, boundscheck=True)
def _one_tick_swaps(pool, grid, active, current, direction, anchor, num_ticks):
    """Build the next price arrays and the compact fee entries in one pass."""
    count = np.count_nonzero(active)
    if count == 0:
        return None
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 for sell or 1 for buy")
    if len(active) != len(current):
        raise ValueError("expected one swap indicator per trajectory")
    new_tick = np.empty(len(current), dtype=np.int64)
    roots = np.empty(len(current), dtype=grid.dtype)
    paths = np.empty(count, dtype=np.int64)
    ticks = np.empty(count, dtype=np.int64)
    amounts = np.empty(count)
    i = 0
    for path, value in enumerate(current):
        boundary = int(value) - anchor
        if active[path]:
            tick = boundary - int(direction == -1)
            assert 0 <= tick < num_ticks, "tick out of array window. Increase num_ticks."
            paths[i] = path
            ticks[i] = tick
            amounts[i] = _capacity(pool[path, tick], grid, tick, direction)
            i += 1
            boundary += direction
        new_tick[path] = anchor + boundary
        roots[path] = grid[boundary]
    return new_tick, roots, paths, ticks, amounts


@njit(cache=True)
def _tick_move(pool, grid, first, direction, available, budget, draw, window, min_depth):
    """Keep the original summation order within each depth window."""
    crossed = 0
    while crossed < available and budget > 0.0:
        spent = 0.0
        for _ in range(min(window, available - crossed)):
            tick = first + direction * crossed
            depth = max(_capacity(pool[tick], grid, tick, direction), min_depth)
            if spent + depth > budget:
                return crossed + int(draw < (budget - spent) / depth)
            spent += depth
            crossed += 1
        budget -= spent
    return crossed


@njit(cache=True, boundscheck=True)
def _depth_swaps(pool, grid, paths, current, anchor, direction, sampled, midprice,
                 gross_multiplier, draws, window, min_depth):
    """Price the active batch, then allocate exactly the realized fee entries."""
    updated = current.copy()
    budgets = np.empty(len(paths))
    counts = np.zeros(len(paths), dtype=np.int64)
    moved = False
    for i, path in enumerate(paths):
        gross = sampled[i]
        if midprice is not None:
            gross /= midprice[path]
        budgets[i] = gross / gross_multiplier
        first = current[path] - anchor - int(direction == -1)
        if gross <= 0 or not 0 <= first < pool.shape[1]:
            continue
        available = pool.shape[1] - first if direction == 1 else first + 1
        steps = _tick_move(pool[path], grid, first, direction, available,
                           budgets[i], draws[i], window, min_depth)
        updated[path] += direction * steps
        moved |= steps > 0
        counts[i] = max(steps, 1)

    total = counts.sum()
    fee_paths = np.empty(total, dtype=np.int64)
    ticks = np.empty(total, dtype=np.int64)
    amounts = np.empty(total)
    lanes = np.empty(8)
    width = counts.max()
    offset = 0
    for i, path in enumerate(paths):
        count = counts[i]
        if count == 0:
            continue
        first = current[path] - anchor - int(direction == -1)
        for j in range(count):
            tick = first + direction * j
            fee_paths[offset + j] = path
            ticks[offset + j] = tick
            amounts[offset + j] = _capacity(pool[path, tick], grid, tick, direction)

        # An arrival crossing no ticks pays the first executable interval.
        if count == 1:
            amounts[offset] = budgets[i]
        else:
            capacities = amounts[offset:offset + count]
            depth = padded_sum(capacities, 0, width, lanes)
            for j in range(count):
                weight = capacities[j] / depth if depth > 0 else 1.0 / count
                capacities[j] = budgets[i] * weight
        offset += count
    roots = grid[updated - anchor] if moved else None
    return updated, roots, fee_paths, ticks, amounts


class LiquidityDepthUniswapV3PriceImpact(PriceImpactModel):
    """Reduced-form liquidity-depth Uniswap V3 impact model.

    The model samples an active gross trade size, converts it to the swap input
    token's units, deducts fees to get the curve input, and accumulates interval
    capacities in execution order. The remaining input divided by the next
    interval's capacity gives the probability of crossing one additional tick.
    Prices stay on the tick lattice. Zero-tick fees
    are allocated to the first executable interval; multi-tick fees are
    allocated across realized crossed intervals by directional capacity.

    ``depth_window`` is the number of intervals inspected per batch. Additional
    windows are inspected only for trades that exhaust the current window.
    ``min_depth`` floors each interval's capacity for the impact calculation,
    keeping empty or very thin intervals numerically well-defined.

    ``trade_size_unit="input_token"`` keeps the sampled size in token0 units
    for sells and token1 units for buys. ``trade_size_unit="token1_notional"``
    treats the sampled size as token1 value on both sides, converting sell sizes
    to token0 by dividing by the external midprice.
    """

    def __init__(
        self,
        trade_size_sampler: Callable[[np.random.Generator, int], np.ndarray],
        depth_window: int = 15,
        min_depth: float = 1e-12,
        trade_size_unit: str = "input_token",
        num_trajectories: int = 1,
        seed: int = None,
    ):
        assert callable(trade_size_sampler), "trade_size_sampler must be callable"
        assert depth_window >= 1, f"depth_window must be >= 1, got {depth_window}"
        assert min_depth > 0, f"min_depth must be positive, got {min_depth}"
        assert trade_size_unit in {"input_token", "token1_notional"}, (
            "trade_size_unit must be either 'input_token' or 'token1_notional', "
            f"got {trade_size_unit!r}"
        )
        self.trade_size_sampler = trade_size_sampler
        self.depth_window = depth_window
        self.min_depth = min_depth
        self.trade_size_unit = trade_size_unit
        super().__init__(num_trajectories=num_trajectories, seed=seed)

    def process_swap(
        self,
        state: dict,
        active: np.ndarray,
        direction: int,
        *,
        tick_lower_global: int,
        sqrt_grid: np.ndarray,
        num_ticks: int,
        fee_multiplier: float = 0.0,
    ) -> Optional[SwapResult]:
        traj = np.asarray(active).nonzero()[0]
        if not len(traj):
            return None
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 for sell or 1 for buy")

        gross_multiplier = 1.0 + float(fee_multiplier)
        assert gross_multiplier > 0.0, "fee_multiplier must be greater than -1"
        sampled = np.asarray(self.trade_size_sampler(self.rng, len(traj)), dtype=np.float64).reshape(-1)
        assert sampled.shape == (len(traj),), (
            "trade_size_sampler must return one non-negative trade size per "
            f"active trajectory, got shape {sampled.shape}"
        )
        midprice = None
        if self.trade_size_unit == "token1_notional" and direction == -1:
            midprice = state[ASSET_PRICE_KEY]
        _validate_trade_sizes(sampled, midprice, traj)
        current = state[POOL_CURRENT_TICK_KEY].astype(np.int64, copy=False)
        pool = state[POOL_LIQUIDITY_ARRAY_KEY]
        if pool.shape[1] != num_ticks or len(sqrt_grid) != num_ticks + 1:
            raise ValueError("pool and sqrt_grid must match num_ticks")

        updated, roots, paths, ticks, amounts = _depth_swaps(
            pool, sqrt_grid, traj, current, tick_lower_global, direction, sampled, midprice,
            gross_multiplier, self.rng.random(len(traj)), self.depth_window, self.min_depth,
        )
        if roots is not None:
            state[POOL_CURRENT_TICK_KEY] = updated
            state[POOL_SQRT_PRICE_KEY] = roots

        if not len(paths):
            return None
        fee_key = FEES0_KEY if direction == -1 else FEES1_KEY
        return SwapResult(paths, fee_key, ticks, amounts, direction)


@njit(cache=True, boundscheck=True)
def _validate_trade_sizes(sampled, midprice, paths):
    """Reject invalid inputs before consuming the stochastic rounding draws."""
    for i, path in enumerate(paths):
        assert sampled[i] >= 0.0, "trade_size_sampler must return non-negative trade sizes"
        if midprice is not None:
            assert midprice[path] > 0.0, "external midprice must be positive"
