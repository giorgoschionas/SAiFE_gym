"""Numerical primitives shared by swap and position accounting."""

from numba import njit


@njit(cache=True)
def _sum_block(values, start, left, right, lanes):
    """Skip empty branches of NumPy's float64 pairwise reduction tree."""
    stop = start + len(values)
    while right - left > 128:
        mid = left + (right - left) // 16 * 8
        if stop <= mid:
            right = mid
        elif start >= mid:
            left = mid
        else:
            return (_sum_block(values, start, left, mid, lanes)
                    + _sum_block(values, start, mid, right, lanes))

    # NumPy accumulates complete groups of eight in parallel, then the tail.
    lo = max(left, start)
    hi = min(right, stop)
    end = right - (right - left) % 8
    for j in range(8):
        lanes[j] = 0.0
    for i in range(lo, min(hi, end)):
        lanes[(i - left) % 8] += values[i - start]
    total = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
             + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])))
    for i in range(max(lo, end), hi):
        total += values[i - start]
    return total


@njit(cache=True)
def padded_sum(values, start, size, lanes):
    """Sum a contiguous slice as if it were zero-padded to a full float64 row.

    Moving a slice changes the grouping of floating-point additions. Preserve
    NumPy's reduction order so small differences don't compound on redeploy.
    Callers reuse eight scratch values across the batch.
    """
    total = 0.0
    for left in range(start // 8192 * 8192, start + len(values), 8192):
        total += _sum_block(values, start, left, min(left + 8192, size), lanes)
    return total
