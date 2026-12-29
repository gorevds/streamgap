"""Deadline propagation for a queue whose maximum path has no early departure.

No prefill token is treated as divisible. The working domain is a vector of
latest first steps with implicit lower bounds on cumulative prompt work.
"""
from __future__ import annotations

from bisect import bisect_left,bisect_right
from dataclasses import dataclass,field
from itertools import accumulate
from typing import Sequence

from math import isqrt

from ._integer import Pages,ceildiv
from .calendar import Pacer,_Budget,_count,_smaller
from .guard import Stream,UnsafeCohort,_positive


@dataclass(frozen=True,slots=True)
class CohortJob:
    """Fixed chunks backed by a shared table of cumulative prompt work."""
    first: int
    worst_ticks: int
    _before: int = field(repr=False)
    _end: int = field(repr=False)
    _total: _Work = field(repr=False)

    def chunk(self,step: int=1) -> int:
        _positive(step=step)
        if step>self.first:
            return 0
        return max(0,min(self._end,self._total.at(step))-max(self._before,self._total.at(step-1)))

    def next_work(self,step: int=1) -> int:
        _positive(step=step)
        if step>self.first:
            raise ValueError("first output has already committed")
        previous=max(self._before,self._total.at(step-1))
        lo,hi=step,self.first
        while lo<hi:
            mid=(lo+hi)//2
            if self._total.at(mid)>previous:
                hi=mid
            else:
                lo=mid+1
        return lo


@dataclass(frozen=True,slots=True)
class CohortPlan:
    """Feasibility result and fixed calendar, if one was certified.

    latest bounds all fixed first steps from above. jobs holds one actual
    schedule. With earliest=True this schedule minimizes the first-step
    vector lexicographically. No CPU time bound follows from a round count.
    """
    feasible: bool | None
    reason: str
    horizon: int | None
    rounds: int
    initial_drop: int | None = None
    latest: tuple[int,...] = ()
    jobs: tuple[CohortJob,...] = ()

    @property
    def first(self):
        return tuple(j.first for j in self.jobs)

    def chunks(self,step: int=1) -> tuple[int,...]:
        _positive(step=step)
        if not self.feasible:
            raise ValueError(f"no schedule: {self.reason}")
        return tuple(j.chunk(step) for j in self.jobs)

    def summary(self):
        return dict(feasible=self.feasible,reason=self.reason,horizon=self.horizon,
                    rounds=self.rounds,initial_drop=self.initial_drop,
                    latest=self.latest,first=self.first,
                    worst_ticks=tuple(j.worst_ticks for j in self.jobs),
                    chunks=self.chunks() if self.feasible else None)


class _Exhausted(Exception):
    pass


@dataclass(frozen=True,slots=True)
class _Curve:
    ends: tuple[int,...]
    slots: tuple[int,...]
    parts: tuple
    ticks: tuple[int,...]

    def capacity(self,t):
        i=bisect_left(self.ends,t)
        if t==self.ends[i]:
            return self.slots[i]
        start,before,budget,_,_,_=self.parts[i]
        return before+budget.total(t-start+1)

    def reach(self,k):
        # The table always has enough room for k on a nonempty prefix.
        i=bisect_left(self.slots,k)
        start,before,budget,_,_,_=self.parts[i]
        size=self.ends[i]-start+1
        if not budget.price:
            return start-1+ceildiv(k-before,budget.cap)
        last=min(budget.cap,(budget.credit-budget.rate*(size-1))//budget.price)
        if k>self.slots[i]-last:
            return self.ends[i]
        return start-1+budget.reach(k-before,size)

    def through(self,k):
        if k<=0:
            return 0
        i=bisect_right(self.ticks,k)
        if i==len(self.ticks):
            return self.ends[-1]
        start,_,_,cost,base,rate=self.parts[i]
        if not rate:
            return start-1+(k-cost)//base
        b=2*base-rate
        return start-1+(isqrt(b*b+8*rate*(k-cost))-b)//(2*rate)

    def fixed(self,t):
        i=bisect_left(self.ends,t)
        start,_,_,cost,base,rate=self.parts[i]
        n=t-start+1
        return cost+base*n+rate*(n*(n-1)//2)


@dataclass(frozen=True,slots=True)
class _Work:
    curve: _Curve
    retained: int
    ends: tuple[int,...]
    starts: tuple[int,...]
    excess: tuple[int,...]

    def at(self,t):
        if t<=0:
            return self.retained
        j=bisect_right(self.starts,t)
        done=self.ends[j-1] if j else self.retained
        if j==len(self.starts):
            return done
        return max(done,self.curve.capacity(t)+self.excess[j])


def _curve(pacer,active,waiting,deadlines,targets,starts,h):
    """Capacities and decode-only ticks in phases of constant membership."""
    g,c=pacer.guard,pacer.clock
    events={}
    for job,d in zip(active,deadlines):
        end=min(h,job.limit-job.emitted)
        events.setdefault(end,[]).append((job.prompt+job.emitted-1-g.lag,d))
    cuts=sorted(events.keys()|set(starts)|{h})
    old={}
    count=context=0
    due=None
    for end in reversed(cuts):
        for x,d in events.get(end,()):
            count+=1
            context+=x
            due=_smaller(due,d)
        old[end]=count,context,due

    slots=[]
    parts=[]
    ticks=[]
    previous=total=cost=i=count=context=0
    due=None
    for end in cuts:
        while i<len(starts) and starts[i]<end:
            count+=1
            context+=waiting[i].prompt-starts[i]-g.lag
            due=_smaller(due,targets[i])
            i+=1
        old_n,old_k,old_due=old[end]
        n=old_n+count
        if n>g.slots or n>g.sequences:
            return None
        start=previous+1
        length=end-previous
        base=c.cost(0,old_k+context+n*start,n)
        rate=n*c.context
        bound=_smaller(old_due,due)
        margin=None if bound is None else bound-base
        if margin is not None and margin<rate*(length-1):
            return None
        free=0 if n==g.sequences else g.slots-n
        budget=_Budget.make(length,free,margin,rate,c.prefill)
        parts.append((start,total,budget,cost,base,rate))
        total+=budget.total(length)
        slots.append(total)
        cost+=length*base+rate*(length*(length-1)//2)
        previous=end
        ticks.append(cost)
    return _Curve(tuple(cuts),tuple(slots),tuple(parts),tuple(ticks))


def _old(pacer,active,h):
    """Only these endpoints can maximize occupancy before the last start."""
    g=pacer.guard
    out=[]
    for t in sorted({min(x.limit-x.emitted,h) for x in active}|{h}):
        pages=count=0
        for x in active:
            if x.limit-x.emitted>=t:
                pages+=g.charge(x.prompt+x.emitted+t-g.lag)
                count+=1
        out.append((t,count,pages))
    return out


def _fits(g,old,waiting,profile):
    for t,count,pages in old:
        done=bisect_right(profile.starts,t)
        if count+done>g.sequences:
            return False
        for j in range(done):
            pages+=g.charge(waiting[j].prompt+t-profile.starts[j]+1-g.lag)
        part=profile.at(t)-(profile.ends[done-1] if done else 0)
        if part:
            if count+done>=g.sequences:
                return False
            pages+=g.charge(waiting[done].prompt if g.reserve_prompt else part)
        if pages>g.blocks:
            return False
    return True


def _tail(pacer,active,waiting,deadlines,targets,starts,h):
    """Advance the first surviving job at every overloaded late phase."""
    g,c=pacer.guard,pacer.clock
    events={}
    for job,d in zip(active,deadlines):
        end=job.limit-job.emitted
        if end>h:
            x=job.prompt+job.emitted-g.lag
            events.setdefault(end,[]).append((x,d,len(waiting)))
    for i,(job,a,d) in enumerate(zip(waiting,starts,targets)):
        end=a+job.limit-1
        if end>h:
            x=job.prompt+1-a-g.lag
            events.setdefault(end,[]).append((x,d,i))
    if not events:
        return
    cuts=sorted(events)
    pages=Pages(g.block,(x for row in events.values() for x,_,_ in row))
    n=context=0
    due=None
    first=len(waiting)
    for k in range(len(cuts)-1,-1,-1):
        end=cuts[k]
        for x,d,i in events[end]:
            pages.insert(x)
            n+=1
            context+=x-1
            due=_smaller(due,d)
            first=min(first,i)
        if first==len(waiting):
            continue
        floor=cuts[k-1]+1 if k else h+1
        last=pages.through(g.blocks)
        if n>min(g.slots,g.sequences):
            last=floor-1
        if due is not None:
            extra=due-c.cost(0,context,n)
            if c.context:
                last=min(last,extra//(n*c.context))
            elif extra<0:
                last=floor-1
        if last<end:
            yield first,max(floor,last+1)-waiting[first].limit


def _solve(pacer,active,old,waiting,deadlines,targets,ends,retained,steps,times,
           h,effort,budget):
    price=pacer.clock.prefill
    upper=list(steps)
    n=len(upper)
    while True:
        if budget is not None and effort[0]>=budget:
            raise _Exhausted
        effort[0]+=1
        for i in range(n-2,-1,-1):
            upper[i]=min(upper[i],upper[i+1])
        starts=tuple(upper)
        if any(s+x.limit-1<h for s,x in zip(starts,waiting)):
            return None
        curve=_curve(pacer,active,waiting,deadlines,targets,starts,h)
        if curve is None:
            return None
        excess=[0]*n
        for i in range(n-1,-1,-1):
            x=ends[i]-curve.capacity(starts[i])
            excess[i]=max(x,excess[i+1]) if i+1<n else x
        if excess[0]>retained:
            return None
        for i,value in enumerate(ends):
            upper[i]=curve.reach(value-excess[i])
        profile=_Work(curve,retained,ends,starts,tuple(excess))
        for i,limit in enumerate(times):
            if limit is None:
                continue
            # Before the first forced completion, even the compulsory
            # profile has less work than this job needs. Only at that
            # completion itself can sharing increase the lower price.
            t=upper[i]
            if curve.fixed(t)+price*(profile.at(t)-retained)>limit:
                last=curve.through(limit-price*(ends[i]-retained))
                upper[i]=min(t-1,last)
                if upper[i]<1:
                    return None
        for i,last in _tail(pacer,active,waiting,deadlines,targets,starts,h):
            if last<1:
                return None
            upper[i]=min(upper[i],last)

        if tuple(upper)==starts:
            if not _fits(pacer.guard,old,waiting,profile):
                return None
            return tuple(CohortJob(s,curve.fixed(s)+price*(profile.at(s)-retained),
                                   ends[i-1] if i else 0,ends[i],profile)
                         for i,s in enumerate(starts))


def cohort_promises(
    pacer: Pacer, active: Sequence[Stream], waiting: Sequence[Stream], *,
    prefilled: int = 0, discard_limit: int | None = 0,
    first_steps: Sequence[int | None] | None = None,
    first_ticks: Sequence[int | None] | None = None,
    deadlines: Sequence[int | None] | None = None,
    targets: Sequence[int | None] | None = None,
    earliest: bool = False, max_horizon: int | None = 4096,
    max_rounds: int | None = 10000,
) -> CohortPlan:
    """Check all step and tick commitments by forcing earlier prompt work.

    Waiting completions on the full path must follow queue order. For
    decreasing caps the adjacent calendar checks this sufficient condition.
    All first emissions must be due by the earliest possible last output
    of the head.
    A tick bound on the last job can imply this. No assumption is made
    about actual early stops. Use promises() outside this class.

    On success, the default plan is the latest schedule. earliest=True
    minimizes first steps in order, preserving every commitment. Individual
    fit and prefix-deadline tests can prove infeasibility before any domain
    or budget checks. Otherwise budget exhaustion or a queue outside the
    covered class gives feasible=None. Round counts may depend on the
    horizon. Use limits suitable for the application.
    """
    if not isinstance(pacer,Pacer):
        raise TypeError("expected Pacer")
    if type(earliest) is not bool:
        raise TypeError("earliest must be boolean")
    _count("prefilled",prefilled)
    for k,v in (("discard_limit",discard_limit),("max_rounds",max_rounds),("max_horizon",max_horizon)):
        if v is not None:
            _count(k,v)
    active=tuple(active)
    waiting=tuple(waiting)
    n=len(waiting)
    if any(not isinstance(s,Stream) or not s.emitted for s in active):
        raise ValueError("active must contain only live decoders")
    if any(not isinstance(s,Stream) or s.emitted for s in waiting):
        raise ValueError("waiting must contain only new prompts")
    if prefilled and (not n or prefilled>=waiting[0].prompt):
        raise ValueError("prefilled must leave the head unfinished")

    def limits(name,values,length,default=None):
        result=(None,)*length if values is None else tuple(values)
        if len(result)!=length:
            raise ValueError(f"wrong length for {name}")
        for value in result:
            if value is not None:
                _positive(**{name:value})
        return tuple(_smaller(default,x) for x in result)

    deadlines=limits("deadlines",deadlines,len(active),pacer.gap_ticks)
    targets=limits("targets",targets,n,pacer.gap_ticks)
    times=limits("first_ticks",first_ticks,n)
    steps=limits("first_steps",first_steps,n)
    if not waiting:
        pacer.batch(active,(),deadlines=deadlines)
        return CohortPlan(True,"feasible",0,0,0)

    g,c=pacer.guard,pacer.clock
    head=waiting[0]
    if prefilled:
        held=sum(g.charge(s.prompt+s.emitted-g.lag) for s in active)
        length=head.prompt if g.reserve_prompt else prefilled
        if len(active)>=g.sequences or held+g.charge(length)>g.blocks:
            raise UnsafeCohort("initial partial and decoders do not fit")
    pacer._phases(active,deadlines,head,targets[0],0,0)
    ends=tuple(accumulate(s.prompt for s in waiting))
    h=steps[-1]
    if times[-1] is not None:
        h=_smaller(h,(times[-1]-c.prefill*(ends[-1]-prefilled))//c.fixed)
    for job,work,step,tick,d in zip(waiting,ends,steps,times,targets):
        least=ceildiv(work-prefilled,g.slots)
        if g.charge(job.prompt+job.limit-g.lag)>g.blocks:
            return CohortPlan(False,"individual_memory",None,0)
        if job.limit>1 and d is not None and c.cost(0,job.prompt+job.limit-1-g.lag,1)>d:
            return CohortPlan(False,"individual_time",None,0)
        if ((step is not None and least>step) or
            (tick is not None and c.fixed*least+c.prefill*(work-prefilled)>tick)):
            return CohortPlan(False,"prefix_deadline",None,0)
    for i,(x,y) in enumerate(zip(waiting,waiting[1:])):
        difference=x.limit-y.limit
        # A reversal leaves at most difference steps through the second
        # start. Each owes the first job a slot. Otherwise check the pair
        # with just one final token of the first prompt on the open step.
        if (difference<=0 or g.sequences==1 or
                y.prompt>(g.slots-1)*difference):
            continue
        pair=pacer.plan((x,),y,spent=1,deadlines=(targets[i],),deadline=targets[i+1])
        if pair.earliest-1<difference:
            return CohortPlan(None,"unordered_limits",h,0)
    if h is None or h>ceildiv(head.prompt-prefilled,g.slots)+head.limit-1:
        return CohortPlan(None,"late_horizon",h,0)
    if max_horizon is not None and h>max_horizon:
        return CohortPlan(None,"horizon_limit",h,0)
    old=_old(pacer,active,h)
    retained=prefilled
    if retained:
        for _,count,pages in old:
            room=g.block*(g.blocks-pages)
            if count>=g.sequences or (g.reserve_prompt and room<head.prompt):
                room=0
            retained=min(retained,room)
    loss=prefilled-retained
    if discard_limit is not None and loss>discard_limit:
        return CohortPlan(False,"discard_limit",h,0)
    upper=[_smaller(h,x) for x in steps]
    effort=[0]

    def solve():
        return _solve(pacer,active,old,waiting,deadlines,targets,ends,retained,upper,
                      times,h,effort,max_rounds)

    try:
        result=solve()
        if result is None:
            return CohortPlan(False,"infeasible",h,effort[0])
        latest=tuple(x.first for x in result)
        if earliest:
            left=1
            for i in range(n):
                left=max(left,ceildiv(ends[i]-retained,g.slots))
                right=result[i].first
                while left<right:
                    mid=(left+right)//2
                    upper[i]=mid
                    candidate=solve()
                    if candidate is None:
                        left=mid+1
                    else:
                        result=candidate
                        right=candidate[i].first
                upper[i]=left
        return CohortPlan(True,"feasible",h,effort[0],loss,latest,result)
    except _Exhausted:
        return CohortPlan(None,"round_limit",h,effort[0])
