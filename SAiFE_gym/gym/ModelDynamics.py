import abc

import gymnasium
import numpy as np
from numba import njit
from numpy.random import default_rng

from SAiFE_gym.gym.index_names import (
    POOL_SQRT_PRICE_KEY, POOL_CURRENT_TICK_KEY, POOL_LIQUIDITY_ARRAY_KEY,
    FEES0_KEY, FEES1_KEY, ASSET_PRICE_KEY,
    LP_LIQUIDITY_KEY, LP_TICK_LOWER_KEY, LP_TICK_UPPER_KEY,
    LP_COLLECTED_FEES0_KEY, LP_COLLECTED_FEES1_KEY,
    LP_UNCLAIMED_FEES0_KEY, LP_UNCLAIMED_FEES1_KEY,
    LP_FEE_SNAPSHOT0_KEY, LP_FEE_SNAPSHOT1_KEY,
    LP_EVER_DEPLOYED_KEY, INITIAL_WEALTH_KEY, GAS_COST_KEY,
)
from SAiFE_gym.gym.helpers.lp_fees import (
    FeeCache, _PositionFeeInputs, accrue, changed_positions, tracked_ranges,
)
from SAiFE_gym.gym.helpers.positions import (
    lp_metrics, position_sizes, rebalance_batch, token0_fractions, validate_offsets,
)
from SAiFE_gym.stochastic_processes.arrival_models import ArrivalModel
from SAiFE_gym.stochastic_processes.fee_accounting_models import FeeAccountingModel, UniswapV3FeeAccounting
from SAiFE_gym.stochastic_processes.gas_cost_models import GasCostModel
from SAiFE_gym.stochastic_processes.midprice_models import MidpriceModel
from SAiFE_gym.stochastic_processes.price_impact_models import (
    PriceImpactModel,
    OneTickUniswapV3PriceImpact,
)


@njit(cache=True)
def _simultaneous(sells, buys):
    for i in range(len(sells)):
        if sells[i] and buys[i]:
            return True
    return False


class ModelDynamics(metaclass=abc.ABCMeta):
    def __init__(
        self,
        midprice_model: MidpriceModel = None,
        arrival_model: ArrivalModel = None,
        price_impact_model: PriceImpactModel = None,
        fee_accounting_model: FeeAccountingModel = None,
        num_trajectories: int = 1,
        seed: int = None,
        gas_cost_model: GasCostModel = None,
    ):
        self.midprice_model = midprice_model
        self.arrival_model = arrival_model
        self.price_impact_model = price_impact_model
        self.fee_accounting_model = fee_accounting_model
        self.gas_cost_model = gas_cost_model
        self.num_trajectories = num_trajectories
        self.rng = default_rng(seed)
        self.seed = seed

        self.state = None

    def update_state(self, arrivals: np.ndarray, action: np.ndarray):
        pass

    def get_arrivals(self, action: np.ndarray):
        return None, None

    def get_action_space(self) -> gymnasium.spaces.Space:
        pass

    def get_required_stochastic_processes(self):
        pass

    @property
    def midprice(self):
        return self.midprice_model.current_state[:, 0].reshape(-1, 1)

    @property
    def initial_price(self):
        if self.midprice_model is not None:
            return self.midprice_model.initial_state[0, 0]
        raise AttributeError("initial_price requires a midprice_model")


class UniswapV3ModelDynamics(ModelDynamics):
    """Uniswap V3 pool dynamics with concentrated liquidity."""

    _standard_rebalance_fees = True

    def __init__(
        self,
        midprice_model: MidpriceModel = None,
        arrival_model: ArrivalModel = None,
        price_impact_model: PriceImpactModel = None,
        fee_accounting_model: FeeAccountingModel = None,
        num_trajectories: int = 1,
        fee_tier: float = 0.003,
        tau: int = 5,
        num_ticks: int = 2000,
        exponential_value: float = 1.0001,
        gas_cost: float = 20,
        swap_fee_rate: float = 0.0,
        seed: int = None,
        gas_cost_model: GasCostModel = None,
        *,
        cache_lp_fees: bool = True,
    ):
        super().__init__(
            midprice_model=midprice_model,
            arrival_model=arrival_model,
            price_impact_model=price_impact_model,
            fee_accounting_model=fee_accounting_model,
            num_trajectories=num_trajectories,
            seed=seed,
            gas_cost_model=gas_cost_model,
        )

        self.price_impact_model = self.price_impact_model or OneTickUniswapV3PriceImpact(
            num_trajectories=num_trajectories,
            seed=seed,
        )
        self.fee_accounting_model = self.fee_accounting_model or UniswapV3FeeAccounting()
        self.fee_tier = fee_tier
        self.fee_multiplier = fee_tier / (1.0 - fee_tier)
        self.tau = tau
        self.num_ticks = num_ticks
        self.exponential_value = exponential_value
        self.gas_cost = gas_cost
        self.swap_fee_rate = swap_fee_rate
        self.cache_lp_fees = cache_lp_fees
        self._fee_cache = None

        self.tick_lower_global = None
        self.sqrt_grid = None
        self.last_arrivals = np.zeros((num_trajectories, 2), dtype=bool)

    def _build_sqrt_grid(self):
        """Precompute the lattice `AMM[i] = sqrt(r^i)` for every reachable absolute tick.

        Called after `tick_lower_global` is assigned by
        `simulation_core.create_uniswap_v3_initial_state`, which is shared by
        `AMMEnvironment._initial_v3_state` and `ArbitrageurEnvironment`.
        """
        absolute_ticks = self.tick_lower_global + np.arange(
            self.num_ticks + 1, dtype=np.float64
        )
        self.sqrt_grid = np.sqrt(self.exponential_value ** absolute_ticks)

    def get_action_space(self):
        """
        Return the low-level command action space for the model dynamics.

        This raw Box is the simulator execution format, not the canonical
        discrete LP decision space. For agents that should choose one unique
        no-op plus finite rebalance ranges, wrap the environment with
        SAiFE_gym.wrappers.DiscreteActionWrapper or DiscreteActionVecEnv.

        Action format: [lower_offset, upper_offset, hold_flag]
        - lower_offset: Tick offset from current tick (range: -tau to tau-1)
        - upper_offset: Tick offset from current tick (range: -tau+1 to tau)
        - hold_flag: <= 0 triggers rebalance, > 0 holds current position

        Constraint: lower_offset < upper_offset (enforced by validate_action)
        The LP always deploys all available wealth into the specified range.
        """
        return gymnasium.spaces.Box(
            low=np.array([-self.tau, -self.tau + 1, -1.0], dtype=np.float32),
            high=np.array([self.tau - 1, self.tau, 1.0], dtype=np.float32),
            shape=(3,),
            dtype=np.float32
        )

    def validate_action(self, action: np.ndarray) -> np.ndarray:
        """
        Validate and clip action to ensure constraints.

        Args:
            action: (num_trajectories, 2) array of [lower_offset, upper_offset]

        Returns:
            Validated action with same shape, rounded to integers.
        """
        offsets = validate_offsets(np.asarray(action, dtype=np.float64), self.tau)
        return offsets.astype(action.dtype, copy=False)

    def _process_swap(self, active: np.ndarray, direction: int) -> None:
        """Process one swap side through price impact and fee accounting."""
        swap_result = self.price_impact_model.process_swap(
            self.state,
            active,
            direction,
            tick_lower_global=self.tick_lower_global,
            sqrt_grid=self.sqrt_grid,
            num_ticks=self.num_ticks,
            fee_multiplier=self.fee_multiplier,
        )
        self.fee_accounting_model.apply_fees(
            self.state,
            swap_result,
            self.fee_multiplier,
        )

    def execute_liquidity_taker_orders(self, order_sizes: np.ndarray) -> dict:
        """
        Execute signed liquidity-taker order sizes against the current v3 pool.

        Positive orders are gross token1 input used to buy token0 from the pool,
        moving the pool price up. Negative orders are gross token0 input sold to
        the pool, moving the pool price down. Fees are paid from the gross input
        budget. This first version executes only complete tick intervals; any
        remainder that cannot cross the next full interval is reported as
        unfilled.
        """
        if self.state is None:
            raise ValueError("State not initialized. Call reset() first.")
        if self.sqrt_grid is None or self.tick_lower_global is None:
            raise ValueError("sqrt_grid is not initialized. Build/reset the environment first.")

        price_before = (self.state[POOL_SQRT_PRICE_KEY] ** 2).copy()
        execution = self.price_impact_model.process_order_sizes(
            self.state,
            order_sizes,
            tick_lower_global=self.tick_lower_global,
            sqrt_grid=self.sqrt_grid,
            num_ticks=self.num_ticks,
            fee_multiplier=self.fee_multiplier,
        )

        for swap_result in execution.swap_results:
            self.fee_accounting_model.apply_fees(
                self.state,
                swap_result,
                self.fee_multiplier,
            )

        if LP_LIQUIDITY_KEY in self.state:
            self._accrue_lp_fees()

        return {
            "order_input": execution.order_input.copy(),
            "executed_input": execution.executed_input.copy(),
            "unfilled_input": execution.unfilled_input.copy(),
            "curve_input": execution.curve_input.copy(),
            "tick_movement": execution.tick_movement.copy(),
            "direction": execution.direction.copy(),
            "token0_delta": execution.token0_delta.copy(),
            "token1_delta": execution.token1_delta.copy(),
            "fee_input": execution.fee_input.copy(),
            "pool_price_before": price_before,
            "pool_price_after": (self.state[POOL_SQRT_PRICE_KEY] ** 2).copy(),
        }

    def execute_liquidity_taker_speeds(
        self,
        trading_speeds: np.ndarray,
        step_size: float = None,
    ) -> dict:
        """
        Execute signed liquidity-taker trading speeds over one time step.

        Speeds are gross input-token amount per unit simulation time. Positive
        speeds are token1 input used to buy token0; negative speeds are token0
        input sold to the pool. Fees are paid from the gross input budget. The
        executed order request is ``speed * step_size``.
        """
        if step_size is None:
            if self.midprice_model is None or self.midprice_model.step_size is None:
                raise ValueError(
                    "step_size must be provided when midprice_model.step_size is unavailable"
                )
            step_size = self.midprice_model.step_size
        step_size = float(step_size)
        if step_size <= 0.0:
            raise ValueError("step_size must be positive")

        speeds = np.asarray(trading_speeds, dtype=np.float64).reshape(
            self.num_trajectories, -1
        )
        if speeds.shape[1] != 1:
            raise ValueError(
                "trading_speeds must have shape (num_trajectories, 1) or "
                "(num_trajectories,)"
            )
        speeds = speeds[:, 0]
        diagnostics = self.execute_liquidity_taker_orders(
            (speeds * step_size).reshape(self.num_trajectories, 1)
        )
        diagnostics["trading_speed"] = speeds.copy()
        diagnostics["step_size"] = step_size
        return diagnostics

    def _state_or_current(self, state: dict = None) -> dict:
        return self.state if state is None else state

    def get_pool_sqrt_price(self, state: dict = None) -> np.ndarray:
        """Return the pool sqrt price implied by the current tick lattice."""
        state = self._state_or_current(state)
        current_tick = state[POOL_CURRENT_TICK_KEY].astype(np.int64, copy=False)

        if self.sqrt_grid is not None and self.tick_lower_global is not None:
            idx = current_tick - self.tick_lower_global
            if idx.min() >= 0 and idx.max() < len(self.sqrt_grid):
                return self.sqrt_grid[idx]

        return state[POOL_SQRT_PRICE_KEY]

    def _position_sqrt_bounds(self, state: dict = None):
        state = self._state_or_current(state)
        return self._sqrt_bounds(state[LP_TICK_LOWER_KEY], state[LP_TICK_UPPER_KEY])

    def _sqrt_bounds(self, lower, upper):
        return (np.sqrt(self.exponential_value ** lower.astype(np.float64)),
                np.sqrt(self.exponential_value ** upper.astype(np.float64)))

    def _position_totals(self, state, cached=False):
        lower, upper = state[LP_TICK_LOWER_KEY], state[LP_TICK_UPPER_KEY]
        n = len(lower)
        cache = self._fee_cache if cached else None
        values = (lower, upper, self.tick_lower_global, state[LP_LIQUIDITY_KEY],
                  state[POOL_LIQUIDITY_ARRAY_KEY], state[FEES0_KEY], state[FEES1_KEY])
        if cache is None or cache.num_ticks != self.num_ticks or len(cache.start) != n:
            cache = FeeCache.create(n, min(2 * self.tau, self.num_ticks), self.num_ticks)
        starts, widths, paths, resize = changed_positions(cache, *values)
        if resize:
            cache = FeeCache.create(n, widths.max(), self.num_ticks)
            starts, widths, paths, _ = changed_positions(cache, *values)
        if cached:
            self._fee_cache = cache
        if len(paths):
            return _PositionFeeInputs(starts, widths, paths).gross_fees(cache)
        return cache.gross0, cache.gross1

    def _standard_fee_grids(self, state):
        """Keep broadcasting, unusual layouts and array subclass hooks in NumPy."""
        liquidity = state[LP_LIQUIDITY_KEY]
        if liquidity.ndim != 1 or liquidity.dtype != np.float64:
            return False
        shape = (len(liquidity), self.num_ticks)
        for key in (POOL_LIQUIDITY_ARRAY_KEY, FEES0_KEY, FEES1_KEY):
            grid = state[key]
            if (type(grid) is not np.ndarray or grid.shape != shape
                    or grid.dtype != np.float64 or not grid.flags.c_contiguous):
                return False
        return True

    def _compute_gross_lp_fees(self, state: dict = None):
        """Return gross fees and the per-tick share matrix for collection."""
        state = self._state_or_current(state)
        pool = state[POOL_LIQUIDITY_ARRAY_KEY]
        ticks = self.tick_lower_global + np.arange(self.num_ticks)
        in_range = ((ticks >= state[LP_TICK_LOWER_KEY].astype(np.int64)[:, None])
                    & (ticks < state[LP_TICK_UPPER_KEY].astype(np.int64)[:, None]))
        shares = np.divide(state[LP_LIQUIDITY_KEY][:, None], pool,
                           out=np.zeros(in_range.shape), where=(pool > 0) & in_range)
        return (np.sum(state[FEES0_KEY] * shares, axis=1),
                np.sum(state[FEES1_KEY] * shares, axis=1), shares)

    def _gross_lp_fee_totals(self, state):
        if type(self) is UniswapV3ModelDynamics and self._standard_fee_grids(state):
            return self._position_totals(state)
        return self._compute_gross_lp_fees(state)[:2]

    def _claimable_lp_fees(self, state: dict = None, include_gross: bool = False):
        state = self._state_or_current(state)
        if include_gross:
            gross0, gross1, lp_share_in_range = self._compute_gross_lp_fees(state)
        else:
            gross0, gross1 = self._gross_lp_fee_totals(state)
        claimable0 = np.maximum(gross0 - state[LP_FEE_SNAPSHOT0_KEY], 0.0)
        claimable1 = np.maximum(gross1 - state[LP_FEE_SNAPSHOT1_KEY], 0.0)
        if include_gross:
            return claimable0, claimable1, gross0, gross1, lp_share_in_range
        return claimable0, claimable1

    def compute_unclaimed_fees(self, state: dict = None):
        """Return LP claimable fees since entry snapshots without mutating state."""
        return self._claimable_lp_fees(state)

    def _position_metrics(self, state, roots, unclaimed_fees):
        return lp_metrics(
            state[LP_LIQUIDITY_KEY], state[ASSET_PRICE_KEY], roots,
            *self._position_sqrt_bounds(state), state[INITIAL_WEALTH_KEY],
            state[LP_EVER_DEPLOYED_KEY], *unclaimed_fees,
        )

    def compute_lp_alpha(self, state: dict = None) -> np.ndarray:
        """Return the LP's token0 value fraction."""
        state = self._state_or_current(state)
        alpha = self._compute_token0_fraction_vec(self.get_pool_sqrt_price(state),
                                                  *self._position_sqrt_bounds(state))
        return np.where(state[LP_LIQUIDITY_KEY] > 0, alpha, 0.0)

    def compute_lp_token0_amount(self, state: dict = None) -> np.ndarray:
        """Return absolute token0 holdings represented by the active LP position."""
        state = self._state_or_current(state)
        lower, upper = self._position_sqrt_bounds(state)
        root = np.clip(self.get_pool_sqrt_price(state), lower, upper)
        return np.maximum(state[LP_LIQUIDITY_KEY], 0.0) * (1.0 / root - 1.0 / upper)

    def compute_portfolio_value(self, state: dict = None, *, unclaimed_fees=None) -> np.ndarray:
        """Return LP mark-to-market wealth including currently unclaimed fees."""
        state = self._state_or_current(state)
        if unclaimed_fees is None:
            unclaimed_fees = self.compute_unclaimed_fees(state)
        else:
            shape = state[LP_LIQUIDITY_KEY].shape
            unclaimed_fees = tuple(np.broadcast_to(fees, shape) for fees in unclaimed_fees)
        return self._position_metrics(state, self.get_pool_sqrt_price(state), unclaimed_fees)[0]

    def _collect_lp_fees(self):
        """
        Collect LP's share of pool fees, excluding pre-entry fees via snapshots.

        net = max(gross - snapshot, 0)
        Only the net portion is subtracted from pool fee arrays.

        Returns:
            (net_fee0, net_fee1): Arrays of shape (num_trajectories,)
        """
        net_fee0, net_fee1, gross_fee0, gross_fee1, lp_share_in_range = (
            self._claimable_lp_fees(include_gross=True)
        )

        for key, snapshot, net, gross in (
            (FEES0_KEY, LP_FEE_SNAPSHOT0_KEY, net_fee0, gross_fee0),
            (FEES1_KEY, LP_FEE_SNAPSHOT1_KEY, net_fee1, gross_fee1),
        ):
            ratio = np.divide(net, gross, out=np.zeros_like(net), where=gross > 0)
            self.state[key] -= self.state[key] * lp_share_in_range * ratio[:, None]
            self.state[snapshot] = np.zeros(self.num_trajectories)

        return net_fee0, net_fee1

    def _accrue_lp_fees(self):
        """Refresh pending fees and count positive deltas without collecting from the pool."""
        state = self.state
        if type(self) is UniswapV3ModelDynamics and self._standard_fee_grids(state):
            if not self.cache_lp_fees:
                self._fee_cache = None
            gross0, gross1 = self._position_totals(state, cached=self.cache_lp_fees)
            state[LP_UNCLAIMED_FEES0_KEY], state[LP_UNCLAIMED_FEES1_KEY] = accrue(
                gross0, gross1, state[LP_FEE_SNAPSHOT0_KEY], state[LP_FEE_SNAPSHOT1_KEY],
                state[LP_UNCLAIMED_FEES0_KEY], state[LP_UNCLAIMED_FEES1_KEY],
                state[LP_COLLECTED_FEES0_KEY], state[LP_COLLECTED_FEES1_KEY],
            )
            return

        self._fee_cache = None
        net0, net1 = self._claimable_lp_fees()
        state[LP_COLLECTED_FEES0_KEY] += np.maximum(net0 - state[LP_UNCLAIMED_FEES0_KEY], 0.0)
        state[LP_COLLECTED_FEES1_KEY] += np.maximum(net1 - state[LP_UNCLAIMED_FEES1_KEY], 0.0)
        state[LP_UNCLAIMED_FEES0_KEY] = net0
        state[LP_UNCLAIMED_FEES1_KEY] = net1

    def _compute_token0_fraction_vec(self, sqrt_p, sqrt_p_lower, sqrt_p_upper):
        """
        Compute fraction of position value held in token0 (vectorized).

        Returns α ∈ [0, 1]:
        - price >= upper: 0.0 (all token1)
        - price <= lower: 1.0 (all token0)
        - in range: P*(1/√P - 1/√P_U) / (P*(1/√P - 1/√P_U) + (√P - √P_L))
          where P = sqrt_p**2 (pool price)
        """
        return token0_fractions(sqrt_p, sqrt_p_lower, sqrt_p_upper)

    def _rebalance(self, action: np.ndarray, rebalance_mask: np.ndarray = None):
        """
        Rebalance LP position: withdraw old position + fees, deploy into new range.

        Called at the start of update_state() before swaps.

        Args:
            action: (num_trajectories, 2) validated action [lower_offset, upper_offset]
            rebalance_mask: Optional boolean mask (num_trajectories,). If provided,
                only trajectories where mask is True are rebalanced; others are held.
        """
        paths = (np.arange(self.num_trajectories) if rebalance_mask is None
                 else rebalance_mask.nonzero()[0])
        if not len(paths):
            return

        range_fees = vars(type(self)).get("_standard_rebalance_fees", False)
        if range_fees or len(paths) == self.num_trajectories:
            self._rebalance_positions(action[paths], paths, range_fees)
        else:
            # A custom collection hook sees the entire batch. Restore held rows afterwards.
            hold_mask = ~rebalance_mask
            _SAVE_KEYS = [
                LP_LIQUIDITY_KEY, LP_TICK_LOWER_KEY, LP_TICK_UPPER_KEY,
                LP_EVER_DEPLOYED_KEY, LP_COLLECTED_FEES0_KEY, LP_COLLECTED_FEES1_KEY,
                LP_UNCLAIMED_FEES0_KEY, LP_UNCLAIMED_FEES1_KEY,
                LP_FEE_SNAPSHOT0_KEY, LP_FEE_SNAPSHOT1_KEY,
                POOL_LIQUIDITY_ARRAY_KEY, FEES0_KEY, FEES1_KEY,
            ]
            saved = {k: self.state[k][hold_mask] for k in _SAVE_KEYS}
            self._rebalance_positions(action, np.arange(self.num_trajectories), range_fees)
            for key, value in saved.items():
                self.state[key][hold_mask] = value

    def _edit_position_grid(self, paths, adding, range_fees):
        """Use NumPy indexing for array subclasses and custom collection methods."""
        state = self.state
        start, width = tracked_ranges(state[LP_TICK_LOWER_KEY][paths], state[LP_TICK_UPPER_KEY][paths],
                                      self.tick_lower_global, self.num_ticks)
        liquidity = state[LP_LIQUIDITY_KEY]
        pool = state[POOL_LIQUIDITY_ARRAY_KEY]
        if not adding:
            width = np.where(liquidity[paths] > 0, width, 0)
        rows, offsets = np.nonzero(np.arange(width.max(initial=0)) < width[:, None])
        cells = paths[rows], start[rows] + offsets
        if adding:
            pool[cells] += liquidity[cells[0]]
        if range_fees:
            fees = self._indexed_fees(paths, rows, cells, adding)
        else:
            fees = self._gross_lp_fee_totals(state) if adding else self._collect_lp_fees()
        if not adding:
            state[POOL_LIQUIDITY_ARRAY_KEY][cells] -= liquidity[cells[0]]
        return fees

    def _indexed_fees(self, paths, rows, cells, adding):
        state = self.state
        if all(state[k].dtype == np.float64 and state[k].flags.c_contiguous
               for k in (POOL_LIQUIDITY_ARRAY_KEY, FEES0_KEY, FEES1_KEY)):
            # Read only selected cells through the subclass's indexing methods.
            pool = state[POOL_LIQUIDITY_ARRAY_KEY][cells]
            shares = np.divide(state[LP_LIQUIDITY_KEY][cells[0]], pool,
                               out=np.zeros_like(pool), where=pool > 0)
            weighted = np.zeros((len(paths), self.num_ticks))
            weighted[rows, cells[1]] = state[FEES0_KEY][cells] * shares
            gross0 = weighted.sum(axis=1)
            weighted[rows, cells[1]] = state[FEES1_KEY][cells] * shares
            gross1 = weighted.sum(axis=1)
        else:
            gross0, gross1, shared = self._compute_gross_lp_fees(state)
            gross0, gross1, shares = gross0[paths], gross1[paths], shared[cells]
        if adding:
            return gross0, gross1
        net0 = np.maximum(gross0 - state[LP_FEE_SNAPSHOT0_KEY][paths], 0.0)
        net1 = np.maximum(gross1 - state[LP_FEE_SNAPSHOT1_KEY][paths], 0.0)
        for key, net, gross in ((FEES0_KEY, net0, gross0), (FEES1_KEY, net1, gross1)):
            amounts = state[key][cells]
            ratio = np.divide(net, gross, out=np.zeros_like(net), where=gross > 0)
            state[key][cells] = amounts - amounts * shares * ratio[rows]
        return net0, net1

    def _set_position_values(self, key, selection, values):
        if isinstance(selection, slice):
            self.state[key] = np.full(self.num_trajectories, values) if np.isscalar(values) else values
            return
        target = self.state[key]
        dtype = np.asarray(values).dtype
        if target.dtype != dtype or not target.flags.writeable:
            target = self.state[key] = target.astype(dtype)
        target[selection] = values

    def _rebalance_positions(self, action, paths, range_fees):
        state = self.state
        current = state[POOL_CURRENT_TICK_KEY][paths].astype(np.int64, copy=False)
        new_lower = current + action[:, 0].astype(np.int64)
        new_upper = current + action[:, 1].astype(np.int64)
        old_bounds = self._sqrt_bounds(state[LP_TICK_LOWER_KEY][paths], state[LP_TICK_UPPER_KEY][paths])
        new_bounds = self._sqrt_bounds(new_lower, new_upper)
        gas = state.get(GAS_COST_KEY, self.gas_cost)
        if not isinstance(gas, np.ndarray) or gas.shape != (self.num_trajectories,):
            gas = np.broadcast_to(np.asarray(gas, dtype=np.float64), (self.num_trajectories,))

        position = (state[LP_LIQUIDITY_KEY], state[LP_TICK_LOWER_KEY], state[LP_TICK_UPPER_KEY],
                    state[LP_EVER_DEPLOYED_KEY], state[LP_FEE_SNAPSHOT0_KEY], state[LP_FEE_SNAPSHOT1_KEY],
                    state[LP_UNCLAIMED_FEES0_KEY], state[LP_UNCLAIMED_FEES1_KEY])
        if (range_fees and self._standard_fee_grids(state)
                and state[LP_TICK_LOWER_KEY].dtype == state[LP_TICK_UPPER_KEY].dtype == np.int64
                and all(a.dtype == np.float64 for a in position[4:])
                and all(a.flags.writeable for a in position)):
            rebalance_batch(
                paths, self.tick_lower_global, position,
                (state[POOL_LIQUIDITY_ARRAY_KEY], state[FEES0_KEY], state[FEES1_KEY]),
                (state[INITIAL_WEALTH_KEY], state[ASSET_PRICE_KEY], state[POOL_SQRT_PRICE_KEY]),
                (gas, self.swap_fee_rate), (new_lower, new_upper), old_bounds, new_bounds,
            )
            return

        # Nonstandard arrays and fee hooks need normal NumPy indexing.
        selection = paths if range_fees else slice(None)
        old_liquidity = state[LP_LIQUIDITY_KEY][paths]
        if (old_liquidity > 0).any():
            fee0, fee1 = self._edit_position_grid(paths, False, range_fees)
        else:
            fee0 = fee1 = np.zeros(len(paths))
        new_L = position_sizes(
            paths, old_liquidity, state[INITIAL_WEALTH_KEY], state[LP_EVER_DEPLOYED_KEY],
            state[ASSET_PRICE_KEY], state[POOL_SQRT_PRICE_KEY],
            *old_bounds, *new_bounds, fee0, fee1, gas, self.swap_fee_rate,
        )

        self._set_position_values(LP_LIQUIDITY_KEY, selection, new_L)
        self._set_position_values(LP_TICK_LOWER_KEY, selection, new_lower)
        self._set_position_values(LP_TICK_UPPER_KEY, selection, new_upper)
        self.state[LP_EVER_DEPLOYED_KEY][paths] |= new_L > 0

        snapshot0, snapshot1 = self._edit_position_grid(paths, True, range_fees)
        self._set_position_values(LP_FEE_SNAPSHOT0_KEY, selection, snapshot0)
        self._set_position_values(LP_FEE_SNAPSHOT1_KEY, selection, snapshot1)

        self._set_position_values(LP_UNCLAIMED_FEES0_KEY, selection, 0.0)
        self._set_position_values(LP_UNCLAIMED_FEES1_KEY, selection, 0.0)

    def update_state(self, arrivals: np.ndarray, action: np.ndarray):
        """
        Rebalance the LP, execute swaps and accrue the resulting fees.

        Arrivals are Bernoulli trials: at most one sell and one buy per step.
        When both arrive simultaneously, execution order is randomized.

        Args:
            arrivals: Boolean array of shape (num_trajectories, 2)
                      Column 0: sell_token0 arrival (token0 into pool, price decreases)
                      Column 1: buy_token0 arrival (token0 out of pool, price increases)
            action: Agent action array (for LP positioning, not used in swap)
        """
        if self.state is None:
            raise ValueError("State not initialized. Call reset() first.")

        if action is not None:
            mask = action[:, 2] <= 0 if action.shape[1] >= 3 else None
            if mask is None or mask.any():
                self._rebalance(self.validate_action(action[:, :2]), mask)

        # Impact models may filter their masks in place. Keep observed arrivals intact.
        sell_active = arrivals[:, 0].astype(bool)
        buy_active = arrivals[:, 1].astype(bool)
        sell_first = not _simultaneous(sell_active, buy_active) or self.rng.integers(0, 2)

        if sell_first:
            self._process_swap(sell_active, -1)
            self._process_swap(buy_active, 1)
        else:
            self._process_swap(buy_active, 1)
            self._process_swap(sell_active, -1)

        self._accrue_lp_fees()

    def get_arrivals(self) -> np.ndarray:
        """
        Get arrivals from arrival model (uses model's internal state).

        Returns:
            np.ndarray: Boolean arrivals array, shape (num_trajectories, 2)
                        Column 0: sell_token0 arrivals
                        Column 1: buy_token0 arrivals
        """
        if self.arrival_model is None:
            arrivals = np.zeros((self.num_trajectories, 2), dtype=bool)
        else:
            arrivals = self.arrival_model.get_arrivals()
        self.last_arrivals = arrivals
        return arrivals
