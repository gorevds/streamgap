"""Invert finite gap certificates without assuming monotonicity in memory."""

from dataclasses import dataclass

from .bounds import _BRIDGES, _area, gap_bounds
from .guard import _positive


def _left(lo, hi, ok):
    """First true value of a nondecreasing predicate, with ok(hi)."""
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _right(lo, hi, ok):
    """Last true value of a nonincreasing predicate, with ok(lo)."""
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def rank_limit(
    output_cap: int,
    memory: int,
    slots: int,
    target_steps: int,
    *,
    deferred: bool = False,
    prompt_cap: int | None = None,
    sequences: int | None = None,
) -> int:
    """Largest feasible prefix rank certified for target_steps.

    Any configured running-list cap at or below this rank is covered.
    The method inverts sufficient bounds, not the unknown finite worst case.
    Only the strict scan enforces a physical KV cap.
    """
    _positive(target_steps=target_steps)
    if sequences is not None:
        _positive(sequences=sequences)
    kwargs = dict(deferred=deferred, prompt_cap=prompt_cap)

    def fits(r):
        bounds = gap_bounds(r, output_cap, memory, slots, **kwargs)
        return min(bounds.values()) <= target_steps

    fits(1)  # Validate even when there is no search.
    top = min(slots, memory if deferred else memory // 2)
    if sequences is not None:
        top = min(top, sequences)
    return _right(1, top, fits)


@dataclass(frozen=True, slots=True)
class MemoryRange:
    """Inclusive integer capacities in KV token units. None means unbounded."""
    minimum: int
    maximum: int | None

    def contains(self, memory: int) -> bool:
        _positive(memory=memory)
        return self.minimum <= memory and (self.maximum is None or memory <= self.maximum)


@dataclass(frozen=True, slots=True)
class Sizing:
    """Capacities certified by any method, and the intervals for each method."""
    ranges: tuple[MemoryRange, ...]
    by_method: dict[str, MemoryRange]

    def contains(self, memory: int) -> bool:
        _positive(memory=memory)
        return any(r.contains(memory) for r in self.ranges)


def _merge(ranges):
    result = []
    for interval in sorted(ranges, key=lambda a: a.minimum):
        if result and result[-1].maximum is None:
            break
        if not result or interval.minimum > result[-1].maximum + 1:
            result.append(interval)
        else:
            upper = (None if interval.maximum is None
                     else max(result[-1].maximum, interval.maximum))
            result[-1] = MemoryRange(result[-1].minimum, upper)
    return tuple(result)


def _area_range(r, h, slots, target, floor):
    # The unrounded area expression is convex for m>2h. Locate its
    # derivative crossing by integer arithmetic, then check both neighbors.
    lo = max(floor, 2*h + 1)
    hi = ((target - 2*h) * slots - r*h - 1) // 2
    if hi < lo:
        return None

    def nonnegative(m):
        a = h*m + r*h*(h+1)//2
        j = 4*h*m
        x = m - 2*h
        # Sign of p*sqrt(a*j) - q with q>0.
        p = 2*x*x + slots*(5*h*x - a - j)
        q = slots*(2*a*j - x*h*(j + 4*a))
        return p >= 0 and p*p*a*j >= q*q

    def ok(m):
        return _area(r, h, m, slots) <= target

    peak = _left(lo, hi, nonnegative) if nonnegative(hi) else hi
    if not ok(peak):
        if peak == lo or not ok(peak-1):
            return None
        peak -= 1
    return MemoryRange(_left(lo, peak, ok), _right(peak, hi, ok))


def memory_ranges(
    rank: int,
    output_cap: int,
    slots: int,
    target_steps: int,
    *,
    deferred: bool = False,
    prompt_cap: int | None = None,
) -> Sizing:
    """All feasible integer memory capacities certified at this fixed rank.

    Each returned interval includes both ends. The search includes every
    capacity where H is valid and rank is within the model's ceiling.
    Ensure individual request fit separately. Pass prompt_cap only for a
    proven upper bound. An empty set means insufficient evidence.
    """
    _positive(rank=rank, output_cap=output_cap, slots=slots, target_steps=target_steps)
    h, r = output_cap, rank
    floor = max(h+1, r if deferred else 2*r)

    def bounds(m):
        return gap_bounds(r, h, m, slots, deferred=deferred, prompt_cap=prompt_cap)

    start = bounds(floor)
    found = {}

    def add(key, lo, hi=None):
        if hi is None or hi >= lo:
            found[key] = MemoryRange(lo, hi)

    def decreasing(key, lo, hi, infinite=False):
        if lo > hi:
            return

        def ok(m):
            return bounds(m)[key] <= target_steps

        if ok(hi):
            add(key, _left(lo, hi, ok), None if infinite else hi)

    def valley(key, lo, turn):
        # Before the change in H the bound falls. Once H has been
        # enlarged the whole real expression (apart from 2r) is linear
        # in m with strictly positive slope.
        left = None
        if lo <= turn:
            decreasing(key, lo, turn)
            if key in found:
                left = found[key].minimum
        m = max(lo, turn+1)
        if bounds(m)[key] <= target_steps:
            # After the turn the real bound is at least 23*m/2.
            hi = 2*target_steps//23 + 1
            right = _right(m, hi, lambda u: bounds(u)[key] <= target_steps)
            add(key, left if left is not None else m, right)

    if start["rank"] <= target_steps:
        add("rank", floor)
    if target_steps >= 5*h:
        add("capacity", max(floor, 2*r*h*h//(target_steps-5*h+1)+1))
    decreasing("slack", floor, max(floor, 2*h), True)
    decreasing("slope", floor, 3*h//2)
    if bounds(max(floor, 2*h))["two_positions"] <= target_steps:
        add("two_positions", max(floor, 2*h))
    area = _area_range(r, h, slots, target_steps, floor)
    if area is not None:
        found["area"] = area
    valley("envelope_first", max(floor, (100*h+66)//67), 100*h//61)
    valley("envelope_second", max(floor, (20*h+10)//11), 2*h)
    for key, low, high, _, _ in _BRIDGES:
        valley(key, max(floor, (10000*h+high-1)//high), 10000*h//low)
    if prompt_cap is not None:
        lag = int(deferred)
        add("joint_fit", max(floor, r*(prompt_cap + h - lag) + lag))
    return Sizing(_merge(found.values()), found)
