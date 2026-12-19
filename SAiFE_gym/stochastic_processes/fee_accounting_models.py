import abc

import numpy as np
from numba import njit

from SAiFE_gym.stochastic_processes.price_impact_models import SwapResult


class FeeAccountingModel(metaclass=abc.ABCMeta):
    """Base class for swap fee accounting rules."""

    @abc.abstractmethod
    def apply_fees(self, state: dict, swap_result: SwapResult, fee_multiplier: float) -> None:
        pass


class UniswapV3FeeAccounting(FeeAccountingModel):
    """Apply Uniswap V3 swap fees to the pool fee arrays."""

    def apply_fees(self, state: dict, swap_result: SwapResult, fee_multiplier: float) -> None:
        if swap_result is None:
            return

        fees = state[swap_result.fee_key]
        paths = swap_result.trajectories
        ticks = swap_result.fee_indices
        amounts = swap_result.amounts
        if (type(fees) is np.ndarray and fees.dtype == np.float64
                and type(paths) is type(ticks) is type(amounts) is np.ndarray
                and paths.ndim == 1 and paths.shape == ticks.shape == amounts.shape
                and paths.dtype == ticks.dtype == np.int64 and amounts.dtype == np.float64):
            _add_fees(fees, paths, ticks, amounts, fee_multiplier)
        else:
            np.add.at(fees, (paths, ticks), fee_multiplier * amounts)


@njit(cache=True, boundscheck=True)
def _add_fees(fees, paths, ticks, amounts, multiplier):
    """Accumulate in execution order, including repeated cells."""
    for i in range(len(paths)):
        fees[paths[i], ticks[i]] += multiplier * amounts[i]
