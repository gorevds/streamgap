"""Backward bounds and exact scheduling for ordered output lifetimes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ._integer import ceildiv
from .calendar import Pacer, _count, _smaller
from .guard import Stream, UnsafeCohort, Window, _positive


@dataclass(frozen=True, slots=True)
class Starts:
    """Conditional windows under earlier choices, plus a greatest vector.

    On success, first minimizes the vector lexicographically. latest is
    feasible and dominates every feasible fixed vector coordinate by
    coordinate. These are all-maximum schedules, not realized times of
    an adaptive policy that changes its choices after observing a stop.
    windows[i] gives all choices for i with the earlier entries of first
    fixed. On an inconclusive relaxation, latest contains only upper bounds.
    No dispatch is available in that case.
    """
    feasible: bool | None
    reason: str
    latest: tuple[int,...] = ()
    first: tuple[int,...] = ()
    windows: tuple[tuple[Window,...],...] = ()
    worst_ticks: tuple[int,...] = ()

    def chunks(self, step: int = 1) -> tuple[int,...]:
        _positive(step=step)
        if not self.feasible:
            raise ValueError(f"no schedule: {self.reason}")
        return tuple(int(h==step) for h in self.first)

    def summary(self):
        return dict(feasible=self.feasible,reason=self.reason,latest=self.latest,
                    first=self.first,worst_ticks=self.worst_ticks,
                    windows=[[(w.first,w.last) for w in row] for row in self.windows])


def _charge(c,lag,job,age):
    if age:
        return c.decode+c.context*(job.prompt+age-lag)
    if job.limit==1:
        return c.prefill
    return min(c.prefill,c.decode+c.context*(job.prompt+1-lag))


def _windows(pacer,fixed,job,due,lo,hi):
    """Insert a relaxed job into a fixed feasible calendar.

    fixed holds (job, first step, decode deadline). An old decoder with e
    past outputs has a virtual first step 1-e. Check ages 0,...,limit-1.
    Between departures each resource load is nondecreasing. Invalid starts
    in one such phase form at most one interval.
    """
    if lo>hi:
        return ()
    g,c=pacer.guard,pacer.clock
    width=min(g.slots,g.sequences)
    length=job.limit
    last=length-1
    if g.charge(job.prompt+length-g.lag)>g.blocks:
        return ()
    if last and due is not None and c.fixed+_charge(c,g.lag,job,last)>due:
        return ()

    def state(t):
        count=used=0
        ticks=c.fixed
        bound=None
        for other,s,d in fixed:
            age=t-s
            if 0<=age<other.limit:
                used+=g.charge(other.prompt+age+1-g.lag)
                ticks+=_charge(c,g.lag,other,age)
                count+=1
                if age:
                    bound=_smaller(bound,d)
        return count,used,ticks,bound

    def fails(load,age):
        count,used,ticks,bound=load
        if count>=width or used+g.charge(job.prompt+age+1-g.lag)>g.blocks:
            return True
        if age:
            bound=_smaller(bound,due)
        return bound is not None and ticks+_charge(c,g.lag,job,age)>bound

    result=[]
    left=1
    for end in sorted({s+x.limit-1 for x,s,_ in fixed}):
        if left>hi+last:
            break
        start=left
        left=end+1
        if end<lo:
            continue
        end=min(end,hi+last)
        final=state(end)
        if not fails(final,last):
            continue
        l,r=max(start,lo),end
        while l<r:
            t=(l+r)//2
            if fails(state(t),last):
                r=t
            else:
                l=t+1
        bad=l-last
        l,r=0,last
        while l<r:
            age=(l+r)//2
            if fails(final,age):
                r=age
            else:
                l=age+1
        through=end-l
        if bad>lo:
            result.append(Window(lo,min(hi,bad-1)))
        lo=max(lo,through+1)
        if lo>hi:
            return tuple(result)
    if lo<=hi:
        result.append(Window(lo,hi))
    return tuple(result)


def _cost(pacer,active,waiting,starts,t):
    c,g=pacer.clock,pacer.guard
    cost=t*c.fixed
    for job in active:
        n=min(t,job.limit-job.emitted)
        cost+=n*c.decode+c.context*(n*(job.prompt+job.emitted-g.lag)+n*(n-1)//2)
    for job,h in zip(waiting,starts):
        if h>t:
            break
        n=min(t-h,job.limit-1)
        cost+=c.prefill*job.prompt+n*c.decode
        cost+=c.context*(n*(job.prompt+1-g.lag)+n*(n-1)//2)
    return cost


def _backward(pacer,old,queue,due,lower,upper):
    """Place an ordered suffix. Also return each suffix head's full domain."""
    fixed=list(old)
    windows=[None]*len(queue)
    cap=upper[-1]
    for i in reversed(range(len(queue))):
        cap=min(upper[i],cap)
        row=_windows(pacer,fixed,queue[i],due[i],lower[i],cap)
        if not row:
            return None
        cap=row[-1].last
        windows[i]=row
        fixed.append((queue[i],cap,due[i]))
    return tuple(windows)


def ordered_starts(
    pacer: Pacer, active: Sequence[Stream], waiting: Sequence[Stream], *,
    last_step: int, first_steps: Sequence[int | None] | None = None,
    deadlines: Sequence[int | None] | None = None,
    targets: Sequence[int | None] | None = None,
    prefilled: int = 0,
) -> Starts:
    """Decide the ordered unit case or give necessary bounds on first steps.

    last_step is an inclusive deadline for every first output. first_steps
    can tighten it. deadlines and targets apply only to later decodes.
    The exact case has unit prompts and nondecreasing output limits.
    With a binding decode clock, each first emission of a multi-output
    job must cost at most its first decode. A queue outside this class is
    relaxed. False still proves impossibility. None carries bounds but
    never permits dispatch. Tick deadlines for first outputs are not tested.
    """
    if not isinstance(pacer,Pacer):
        raise TypeError("expected Pacer")
    _positive(last_step=last_step)
    _count("prefilled",prefilled)
    active=tuple(active)
    waiting=tuple(waiting)
    n=len(waiting)
    if any(not isinstance(s,Stream) or not s.emitted for s in active):
        raise ValueError("active must contain only live decoders")
    if any(not isinstance(s,Stream) or s.emitted for s in waiting):
        raise ValueError("waiting must contain only new prompts")
    if prefilled and (not n or prefilled>=waiting[0].prompt):
        raise ValueError("prefilled must leave the head unfinished")

    def limits(name,values,length,default):
        result=(None,)*length if values is None else tuple(values)
        if len(result)!=length:
            raise ValueError(f"wrong length for {name}")
        for value in result:
            if value is not None:
                _positive(**{name:value})
        return tuple(_smaller(default,x) for x in result)

    old_due=limits("deadlines",deadlines,len(active),pacer.gap_ticks)
    due=limits("targets",targets,n,pacer.gap_ticks)
    upper=limits("first_steps",first_steps,n,last_step)
    if not waiting:
        pacer.batch(active,(),deadlines=old_due)
        return Starts(True,"feasible")
    # Validate only the old cohort and the boundary occupancy. Computing a
    # whole single-head calendar would add an unnecessary inverse floor sum.
    g=pacer.guard
    if prefilled:
        held=sum(g.charge(s.prompt+s.emitted-g.lag) for s in active)
        length=waiting[0].prompt if g.reserve_prompt else prefilled
        if len(active)>=g.sequences or held+g.charge(length)>g.blocks:
            raise UnsafeCohort("initial partial and decoders do not fit")
    pacer._phases(active,old_due,waiting[0],due[0],0,0)
    old=[(x,1-x.emitted,d) for x,d in zip(active,old_due)]
    g,c=pacer.guard,pacer.clock
    lower=[]
    work=-prefilled
    clock=any(d is not None for d in old_due+due)
    exact=True
    for job,d in zip(waiting,due):
        work+=job.prompt
        lower.append(ceildiv(work,g.slots))
        if g.charge(job.prompt+job.limit-g.lag)>g.blocks:
            return Starts(False,"individual_memory")
        if (job.limit>1 and d is not None and
            c.cost(0,job.prompt+job.limit-1-g.lag,1)>d):
            return Starts(False,"individual_time")
        if job.prompt!=1 or (clock and _charge(c,g.lag,job,0)<c.prefill):
            exact=False
    relaxed=list(waiting)
    for i in range(n-2,-1,-1):
        if relaxed[i].limit>relaxed[i+1].limit:
            relaxed[i]=Stream(relaxed[i].prompt,relaxed[i+1].limit)
            exact=False
    domains=_backward(pacer,old,relaxed,due,lower,upper)
    if domains is None:
        return Starts(False,"no_ordered_extension")
    latest=tuple(row[-1].last for row in domains)
    if not exact:
        return Starts(None,"necessary_bounds",latest)

    chosen=[]
    windows=[]
    for i,job in enumerate(waiting):
        fixed=old+[(waiting[j],chosen[j] if j<i else latest[j],due[j])
                   for j in range(n) if j!=i]
        row=_windows(pacer,fixed,job,due[i],chosen[-1] if chosen else 1,latest[i])
        if not row:
            raise ArithmeticError("the certified suffix lost its extension")
        chosen.append(row[0].first)
        windows.append(row)
    ticks=tuple(_cost(pacer,active,waiting,chosen,t) for t in chosen)
    return Starts(True,"feasible",latest,tuple(chosen),tuple(windows),ticks)
