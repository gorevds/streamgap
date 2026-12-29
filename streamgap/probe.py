"""Finite-horizon checks for private-block FCFS with unknown stopping times."""

from dataclasses import dataclass
from typing import Sequence

from ._integer import ceildiv
from .exposure import block_exposure
from .guard import Guard, Stream, _positive


@dataclass(frozen=True, slots=True)
class Probe:
    """Interval for the worst next gap over all legal stopping times.

    lengths, when present, are attainable TOTAL output lengths proving
    at least lower steps. A negative decision always has such a witness.
    None in meets means the computation budget ran out before a decision.
    """
    target_steps: int
    lower: int
    upper: int
    lengths: tuple[int, ...] | None
    reason: str
    cells: int
    peak_states: int

    @property
    def meets(self) -> bool | None:
        if self.upper <= self.target_steps:
            return True
        if self.lower > self.target_steps:
            return False
        return None


def _extend(residual, job, guard, cached, wait_after_eviction, *, tag=False):
    """Serve one more rank behind a fixed history of earlier ranks.

    A blocked step has residual None. No later member can then emit
    or retain a partial input at that step's end. If the last member
    is itself a partial input, None is passed downstream as well.
    """
    result = []
    cuts = []
    prompt = job.prompt
    emitted = job.emitted
    # -1 is a resident decoder, 0 is waiting, positive is partial input.
    held = -1
    for t, capacity in enumerate(residual, 1):
        if capacity is None or not capacity[0]:
            held = 0
            result.append(None)
            continue
        slots, pages = capacity
        before = prompt + emitted
        after = ceildiv(before + 1 - guard.lag, guard.block)
        if held == -1 and after <= pages:
            used = 1
        else:
            if held == -1:
                held = 0
                if wait_after_eviction:
                    result.append(None)
                    continue
            # A failed running allocation can reset the partial input
            # and retry once as a waiting request in the same step.
            while True:
                start = held or (prompt if cached else 0)
                used = min(slots, before-start)
                done = start + used == before
                need = after if done else ceildiv(start+used, guard.block)
                if not held and guard.reserve_prompt:
                    need = max(need, ceildiv(before, guard.block))
                if need <= pages:
                    held = -1 if done else start + used
                    break
                retry = held and not wait_after_eviction
                held = 0
                if not retry:
                    break
            if held != -1:
                result.append(None)
                continue
        if tag:
            return t
        emitted += 1
        result.append((slots-used, pages-after))
        if emitted == job.limit:
            result.extend(residual[t:])
            break
        cuts.append((t,emitted))
    if tag:
        return len(residual)+1
    return tuple(result), cuts


def _lengths(node, last):
    path = [last]
    while node is not None:
        node, length = node
        path.append(length)
    return tuple(reversed(path))


def probe(
    prefix: Sequence[Stream], guard: Guard, target_steps: int, *,
    cached: bool = False, wait_after_eviction: bool = True,
    max_cells: int = 1_000_000,
) -> Probe:
    """Does the last stream always emit within target_steps?

    Same post-release prefix and physical allocation as block_exposure.
    The scheduler is greedy. Turn off wait_after_eviction for immediate
    waiting retries after preemption. reserve_prompt requires a new
    admission (also a rebuild) to fit its full current input. A partial
    input already running is charged for its actual next chunk.

    The fast deterministic bound is used first. For a short deadline,
    add older requests one at a time and merge identical residual slot
    and block histories. The search may grow exponentially. max_cells
    caps charged history entries, including the all-long pass and each
    attempted alternative, even duplicates. It is not a time bound.
    A budget exit never counts as a successful proof.
    """
    _positive(target_steps=target_steps, max_cells=max_cells)
    if type(wait_after_eviction) is not bool:
        raise TypeError("wait_after_eviction must be a boolean")
    jobs = tuple(prefix)
    upper = block_exposure(jobs, guard, cached=cached).steps
    caps = tuple(j.limit for j in jobs)
    if upper == 1:
        return Probe(target_steps, 1, 1, caps, "residence", 0, 0)
    # Private allocations forbid same-step emission on a failed first
    # prefix test. Thus all full lengths already witness at least two.
    if target_steps == 1:
        return Probe(1, 2, upper, caps, "first_step", 0, 0)
    if upper <= target_steps:
        return Probe(target_steps, 2, upper, caps, "envelope", 0, 0)

    h = target_steps
    cells = 0
    peak = 1
    lower = 2
    witness = caps

    def budget():
        return Probe(h, lower, upper, witness, "budget", cells, peak)

    # Explore the full-length continuation first. Never allocate a
    # horizon-sized vector unless its affordable work has been checked.
    if len(jobs)*h > max_cells:
        return budget()
    origin = ((guard.slots, guard.blocks),)*h
    current = origin
    for job in jobs[:-1]:
        current, _ = _extend(current, job, guard, cached, wait_after_eviction)
    lower = _extend(current, jobs[-1], guard, cached, wait_after_eviction, tag=True)
    cells = len(jobs)*h
    if lower > h:
        return Probe(h, lower, upper, caps, "full_lengths", cells, 1)

    frontier = {origin: None}
    for job in jobs[:-1]:
        following = {}
        for residual, node in frontier.items():
            if cells+h > max_cells:
                return budget()
            cells += h
            continuation, cuts = _extend(residual, job, guard, cached, wait_after_eviction)
            following.setdefault(continuation, (node, job.limit))
            peak = max(peak, len(following))
            for t, length in cuts:
                if t == h:
                    break
                if cells+h > max_cells:
                    return budget()
                cells += h
                key = continuation[:t] + residual[t:]
                following.setdefault(key, (node, length))
                peak = max(peak, len(following))
        frontier = following
    best = None
    for residual, node in frontier.items():
        if cells+h > max_cells:
            if best is not None:
                witness = _lengths(best, caps[-1])
            return budget()
        cells += h
        t = _extend(residual, jobs[-1], guard, cached, wait_after_eviction, tag=True)
        if t > lower:
            lower, best = t, node
        if lower > h:
            return Probe(h, lower, upper, _lengths(best, caps[-1]), "early_stop", cells, peak)
    if best is not None:
        witness = _lengths(best, caps[-1])
    return Probe(h, lower, lower, witness, "all_histories", cells, peak)
