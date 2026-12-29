"""Measure completion-to-completion times and test a declared cost envelope."""
from dataclasses import dataclass
from time import monotonic_ns
from typing import Iterable

from ._integer import ceildiv
from .calendar import Clock, _count
from .controller import Dispatch
from .guard import _positive


@dataclass(frozen=True, slots=True)
class Sample:
    """One completed step. All durations use the same integer tick unit."""
    prefill: int
    context: int
    decoders: int
    elapsed: int

    def __post_init__(self):
        for name in ("prefill","context","decoders","elapsed"):
            _count(name,getattr(self,name))
        if self.context and not self.decoders:
            raise ValueError("nonzero context requires decoders")

    @classmethod
    def from_dispatch(cls, dispatch: Dispatch, elapsed_ns: int, tick_ns: int):
        """Use only for an observed step reconciled with the dispatch."""
        _count("elapsed_ns",elapsed_ns)
        _positive(tick_ns=tick_ns)
        return cls(dispatch.token_budget-len(dispatch.decoders),dispatch.context,
                   len(dispatch.decoders),ceildiv(elapsed_ns,tick_ns))

    def predicted(self, clock: Clock):
        return clock.cost(self.prefill,self.context,self.decoders)


class CompletionTimer:
    """Use one timer per worker, in commit order, after actual completion.

    Reset at the start of a new busy period, before scheduling work. Do not
    reset on an active stream. Time between complete() calls includes all
    scheduling and synchronization between the observed completions.
    """
    def __init__(self, tick_ns: int, *, now_ns=monotonic_ns):
        _positive(tick_ns=tick_ns)
        self._tick = tick_ns
        self._now = now_ns
        self.reset()

    def reset(self):
        self._last = self._now()

    def complete(self, dispatch: Dispatch) -> Sample:
        now = self._now()
        sample = Sample.from_dispatch(dispatch,now-self._last,self._tick)
        self._last = now
        return sample


@dataclass(frozen=True, slots=True)
class Audit:
    """Counts for the supplied finite observations only."""
    steps: int
    decode_steps: int
    mixed_steps: int
    clock_misses: int
    first_miss: int | None
    worst_excess: int
    gap_misses: int | None
    worst_gap: int | None
    worst_mixed_gap: int | None


def audit(clock: Clock, samples: Iterable[Sample], *, gap_ticks: int | None = None) -> Audit:
    """One pass. first_miss is the one-based index of the first clock violation."""
    if gap_ticks is not None:
        _positive(gap_ticks=gap_ticks)
    steps = decode = mixed = miss = excess = gap = high = high_mixed = 0
    first = None
    for s in samples:
        steps += 1
        debt = s.elapsed-s.predicted(clock)
        if debt>0:
            miss += 1
            first = first or steps
            excess = max(excess,debt)
        if s.decoders:
            decode += 1
            high = max(high,s.elapsed)
            if s.prefill:
                mixed += 1
                high_mixed = max(high_mixed,s.elapsed)
            if gap_ticks is not None and s.elapsed>gap_ticks:
                gap += 1
    return Audit(steps,decode,mixed,miss,first,excess,
                 None if gap_ticks is None else gap,
                 high if decode else None,high_mixed if mixed else None)


def fit_clock(samples: Iterable[Sample], candidates: Iterable[Clock], *,
              margin: int = 0) -> Clock:
    """Pick a finite-sample upper fit among supplied nonnegative slopes.

    Raise each fixed term just enough to cover every training step with the
    requested extra margin, then minimize the total fitted charge. This is
    empirical calibration only. Validate on separate operating periods.
    """
    _count("margin",margin)
    options = tuple(candidates)
    if not options or any(not isinstance(c,Clock) for c in options):
        raise ValueError("supply at least one candidate Clock")
    added = [0]*len(options)
    total = [0]*len(options)
    count = 0
    for s in samples:
        count += 1
        for i,c in enumerate(options):
            cost = s.predicted(c)
            total[i] += cost
            added[i] = max(added[i],s.elapsed+margin-cost)
    if not count:
        raise ValueError("empty calibration data")
    i = min(range(len(options)),key=lambda j:total[j]+count*added[j])
    c = options[i]
    return Clock(c.fixed+added[i],c.prefill,c.context,c.decode)
