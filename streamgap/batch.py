"""Frozen first-come, first-served schedules for a queue known at a boundary."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, TYPE_CHECKING

from .guard import Stream, _positive

if TYPE_CHECKING:
    from .calendar import Pacer, Plan


@dataclass(frozen=True, slots=True)
class JobPlan:
    """One position in a batch. All exposed step and tick counts are absolute
    relative to the batch snapshot. zero-based queue order is preserved.
    """
    first: int
    worst_ticks: int
    _offset: int = field(repr=False)
    _plan: Plan = field(repr=False)

    def chunk(self, step: int = 1) -> int:
        _positive(step=step)
        if not self._offset < step <= self.first:
            return 0
        return self._plan.chunk(step-self._offset)


@dataclass(frozen=True, slots=True)
class Batch:
    """Fixed plans up to the first infeasible job. blocked_index is zero-based."""
    objective: str
    jobs: tuple[JobPlan, ...]
    blocked_reason: str | None = None

    @property
    def feasible(self):
        return self.blocked_reason is None

    @property
    def blocked_index(self):
        return len(self.jobs) if self.blocked_reason is not None else None

    def chunks(self, step: int = 1) -> tuple[int, ...]:
        """One count per planned job. A zero is not a request submission."""
        _positive(step=step)
        return tuple(j.chunk(step) for j in self.jobs)

    def summary(self):
        return dict(objective=self.objective, blocked_index=self.blocked_index,
                    blocked_reason=self.blocked_reason, chunks=self.chunks(),
                    first=[j.first for j in self.jobs],
                    worst_ticks=[j.worst_ticks for j in self.jobs])


def _advance(active, bounds, delta):
    active2,bounds2 = [],[]
    for s,dt in zip(active,bounds):
        if s.emitted+delta < s.limit:
            active2.append(Stream(s.prompt,s.limit,s.emitted+delta))
            bounds2.append(dt)
    return active2, bounds2


def plan_batch(pacer: Pacer, active: Sequence[Stream], waiting: Sequence[Stream],
               *, prefilled: int, deadlines: Sequence[int | None] | None,
               targets: Sequence[int | None] | None, objective: str) -> Batch:
    """Greedy composition. A completed prompt may share its last step."""
    from .calendar import _count

    if objective not in ("steps","ticks"):
        raise ValueError("objective must be steps or ticks")
    _count("prefilled",prefilled)
    if any(not s.emitted for s in active):
        raise ValueError("batch expects only resident decoders")
    if any(s.emitted for s in waiting):
        raise ValueError("waiting requests must be new")
    if prefilled and (not waiting or prefilled>=waiting[0].prompt):
        raise ValueError("prefilled must leave the head unfinished")
    if deadlines is None:
        deadlines = [None]*len(active)
    if targets is None:
        targets = [None]*len(waiting)
    if len(deadlines)!=len(active) or len(targets)!=len(waiting):
        raise ValueError("one deadline required per active and waiting stream")
    for x in (*deadlines,*targets):
        if x is not None:
            _positive(deadline=x)
    if not waiting:
        # Validate all existing commitments even with no new submissions.
        pacer.plan(active,Stream(1,1),deadlines=deadlines)
        return Batch(objective,())

    resident, bounds = list(active), list(deadlines)
    offset = elapsed = spent = 0
    share = objective=="steps" or pacer.clock.prefill==0
    records, timings = [], []
    blocked = None
    for i,(job,target) in enumerate(zip(waiting,targets)):
        plan = pacer.plan(resident,job,prefilled=prefilled if not i else 0,
                          deadlines=bounds,deadline=target,spent=spent)
        if not plan.feasible:
            blocked = plan.reason
            break
        h = plan.earliest
        when = offset+h
        ticks = elapsed+plan.worst_ticks
        # The older first emissions in our starting step also pay for
        # this job's first chunk, even when it only starts a partial.
        add = pacer.clock.prefill*plan.chunk()
        if add:
            for j in range(len(records)-1,-1,-1):
                if records[j][0]!=offset+1:
                    break
                timings[j] += add
        records.append((when,offset,plan))
        timings.append(ticks)
        if i+1==len(waiting):
            break

        if share:
            if h>1:
                resident,bounds = _advance(resident,bounds,h-1)
                spent = 0
            spent += plan.chunk(h)
            resident.append(job)
            bounds.append(target)
            decoders = [s for s in resident if s.emitted]
            context = sum(s.prompt+s.emitted-pacer.guard.lag for s in decoders)
            elapsed = ticks-pacer.clock.cost(spent,context,len(decoders))
            offset = when-1
        else:
            # Positive prefill cost makes any younger work on this commit
            # strictly worse for the older first token.
            resident,bounds = _advance(resident,bounds,h)
            if job.limit>1:
                resident.append(Stream(job.prompt,job.limit,1))
                bounds.append(target)
            offset,elapsed = when,ticks
    jobs = tuple(JobPlan(t,cost,off,plan)
                 for (t,off,plan),cost in zip(records,timings))
    return Batch(objective,jobs,blocked)
