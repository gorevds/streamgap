"""Find a common FCFS first-output schedule subject to individual deadlines."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .batch import JobPlan, _advance
from .calendar import (Pacer, Plan, _Budget, _count, _schedule, _smaller,
                       _windows)
from .guard import Stream, Window, _positive
from ._integer import ceildiv


@dataclass(frozen=True, slots=True)
class Promises:
    """A fixed schedule, proved infeasibility, or an unfinished search.

    When feasible, first subtract initial_drop from the carried prefix,
    then replay chunks(t) at each relative step t, even after early stops.
    Do not add younger work on a promised step. None means unknown.
    """
    feasible: bool | None
    reason: str
    nodes: int
    jobs: tuple[JobPlan,...] = ()
    initial_drop: int | None = None

    def chunks(self, step: int = 1) -> tuple[int,...]:
        _positive(step=step)
        if not self.feasible:
            raise ValueError(f"no schedule: {self.reason}")
        return tuple(j.chunk(step) for j in self.jobs)

    def summary(self):
        return dict(feasible=self.feasible,reason=self.reason,nodes=self.nodes,
                    initial_drop=self.initial_drop,
                    first=[j.first for j in self.jobs],
                    worst_ticks=[j.worst_ticks for j in self.jobs],
                    chunks=self.chunks() if self.feasible else None)


@dataclass(frozen=True, slots=True)
class _State:
    resident: tuple
    due: tuple
    offset: int = 0
    elapsed: int = 0
    spent: int = 0
    share_until: int | None = None


def _old_ticks(c,lag,live,spent,h):
    value=h*c.fixed+c.prefill*spent
    for s in live:
        n=min(h,s.limit-s.emitted)
        x=s.prompt+s.emitted-lag
        value+=c.decode*n+c.context*(n*x+n*(n-1)//2)
        if not s.emitted:
            value-=c.decode+c.context*x
    return value


def _overlap(pacer,state,queue,step,tick,i,carry,end):
    """Necessary interval for the next first output, relative to the open step.

    On the maximum-length path every known old lifetime is exact. Later
    waiting requests have latest first-output steps forced by their own
    deadlines even if all other waiting decodes are free. Check unavoidable
    block overlap at old departures and at the current prompt's last output.
    """
    g,c=pacer.guard,pacer.clock
    live=state.resident
    work=-carry
    bounds=[]
    for j in range(i,len(queue)):
        job=queue[j]
        work+=job.prompt
        lo=ceildiv(work+state.spent,g.slots)
        upper=None if step[j] is None else step[j]-state.offset
        if tick[j] is not None:
            available=tick[j]-state.elapsed-c.prefill*work
            r=_smaller(upper,(available-c.prefill*state.spent)//c.fixed)
            l=0
            while l<r:
                mid=(l+r+1)//2
                if _old_ticks(c,g.lag,live,state.spent,mid)<=available:
                    l=mid
                else:
                    r=mid-1
            upper=l
        if upper is not None and upper<lo:
            return 1,0
        bounds.append((job,lo,upper))

    head,lo,latest=bounds[0]
    end=_smaller(end,latest)
    width=min(g.sequences,g.slots)
    for t in sorted({z.limit-z.emitted for z in live}):
        used=mandatory=0
        for z in live:
            if z.limit-z.emitted>=t:
                used+=g.charge(z.prompt+z.emitted+t-g.lag)
                mandatory+=1
        for x,l,u in bounds[1:]:
            if u is not None and u<=t<l+x.limit:
                used+=g.charge(x.prompt+1+t-u-g.lag)
                mandatory+=1
        if used>g.blocks or mandatory>width:
            return 1,0
        if t<lo+head.limit:
            room=0 if mandatory==width else (g.blocks-used)*g.block
            lo=max(lo,min(t+1,head.prompt+1-g.lag+t-room))

    # Every successor with at least the head's lifetime still occupies
    # a position at its last step if that successor has already started.
    def fits(h):
        t=h+head.limit-1
        used=g.charge(head.prompt+head.limit-g.lag)
        mandatory=1
        for x,l,u in bounds[1:]:
            if x.limit>=head.limit and u is not None and u<=t:
                used+=g.charge(x.prompt+1+t-u-g.lag)
                mandatory+=1
        return used<=g.blocks and mandatory<=width

    if lo>end or not fits(lo):
        return 1,0
    if not fits(end):
        l=lo
        while l<end:
            mid=(l+end+1)//2
            if fits(mid):
                l=mid
            else:
                end=mid-1
    return lo,end


def _options(pacer, state, job, due, carried, allowance, by_step, by_tick, suffix):
    """For each canonical first step, leave as much room as possible."""
    c,g=pacer.clock,pacer.guard
    live=state.resident
    p=job.prompt
    plan=pacer.plan(live,job,prefilled=carried,deadlines=state.due,
                    deadline=due,spent=state.spent)
    if plan.reason in ("individual_memory","individual_time"):
        return
    phases=plan._phases
    if state.share_until is not None and c.prefill:
        # A first output already assigned on this step has a time limit.
        # It constrains only this step, even if its own output cap is one.
        slack=(state.share_until-state.elapsed
               -_old_ticks(c,g.lag,live,state.spent,1))
        if slack<0:
            return
        phase=phases[0]
        if phase.last!=1:
            raise ArithmeticError("shared commit not isolated")
        cap=min(phase.budget.total(1),slack//c.prefill)
        phases=(replace(phase,budget=_Budget(cap)),)+phases[1:]

    floor=0 if allowance is None else max(0,carried-allowance)
    windows=_windows(phases,p,carried,floor=floor)
    # Once the old jobs drain, p-1 tokens fit in this many steps.
    # A later solution can be shifted left with a one-token final chunk.
    end=max((s.limit-s.emitted for s in live),default=0)+ceildiv(p-1,g.slots)+1
    if by_step is not None:
        end=min(end,by_step-state.offset)
    if by_tick is not None:
        end=min(end,(by_tick-state.elapsed-c.prefill*(state.spent+p-carried))//c.fixed)
    start=1
    tested=(suffix[-1]+1==len(suffix[0]))
    for w in windows:
        h=max(start,w.first)
        while h<=end and (w.last is None or h<=w.last):
            keep=min((s.hold for s in phases if s.last<h),default=p-1)
            retained=min(keep,carried)
            cost=_old_ticks(c,g.lag,live,state.spent,h)+c.prefill*(p-retained)
            if by_tick is not None and state.elapsed+cost>by_tick:
                return
            ends,spans=_schedule(phases,h,p,retained)
            fixed=Plan("feasible",(Window(h,h),),cost,p,retained,ends,spans,phases)
            yield fixed,carried-retained
            h+=1
            if not tested:
                start,end=_overlap(pacer,state,*suffix,carried,end)
                h=max(h,start)
                tested=True


def _next(pacer, state, plan, job, due, first_ticks):
    h=plan.earliest
    if h==1:
        resident=list(state.resident)
        bounds=list(state.due)
        spent=state.spent
        share=_smaller(state.share_until,first_ticks)
    else:
        resident,bounds=_advance(state.resident,state.due,h-1)
        spent=0
        share=first_ticks
    spent+=plan.chunk(h)
    resident.append(job)
    bounds.append(due)
    last=_old_ticks(pacer.clock,pacer.guard.lag,resident,spent,1)
    elapsed=state.elapsed+plan.worst_ticks-last
    return _State(tuple(resident),tuple(bounds),state.offset+h-1,elapsed,spent,share)


def _records(pacer, choices):
    # Charge all work in a shared commit to all outputs on that commit.
    b=pacer.clock.prefill
    reverse=[]
    next_step=extra=0
    for state,plan,_ in reversed(choices):
        t=state.offset+plan.earliest
        cost=state.elapsed+plan.worst_ticks+(extra if t==next_step else 0)
        reverse.append(JobPlan(t,cost,state.offset,plan))
        if plan.earliest!=1:
            extra=0
        next_step=state.offset+1
        extra+=b*plan.chunk()
    return tuple(reversed(reverse))


def promises(
    pacer: Pacer, active: Sequence[Stream], waiting: Sequence[Stream], *,
    prefilled: int = 0, discard_limit: int | None = 0,
    first_steps: Sequence[int | None] | None = None,
    first_ticks: Sequence[int | None] | None = None,
    deadlines: Sequence[int | None] | None = None,
    targets: Sequence[int | None] | None = None,
    max_nodes: int | None = 10000,
) -> Promises:
    """Can every queued first output meet its own step and time deadlines?

    All deadlines are inclusive and relative to this scheduling boundary.
    first_steps and first_ticks refer to waiting first outputs. deadlines
    and targets bound later decode gaps for active and waiting streams,
    respectively. None means no limit. Only the head can have a retained
    prefix. discard_limit allows a suffix of that prefix to be removed.

    Feasible schedules minimize the vector of first steps lexicographically
    among schedules meeting *all* bounds. The search can be exponential.
    Each node extends one fixed prefix of first steps by one job. On
    exhaustion of max_nodes, feasible=None is inconclusive. Use a finite
    budget on a live request path. This function never mutates the worker.
    """
    if not isinstance(pacer,Pacer):
        raise TypeError("expected Pacer")
    _count("prefilled",prefilled)
    for key,value in (("discard_limit",discard_limit),("max_nodes",max_nodes)):
        if value is not None:
            _count(key,value)
    active=tuple(active)
    waiting=tuple(waiting)
    n=len(waiting)
    if any(not isinstance(s,Stream) or not s.emitted for s in active):
        raise ValueError("active must contain only live decoders")
    if any(not isinstance(s,Stream) or s.emitted for s in waiting):
        raise ValueError("waiting must contain only new prompts")
    if prefilled and (not n or prefilled>=waiting[0].prompt):
        raise ValueError("prefilled must leave the head unfinished")

    def limits(name,values,length):
        result=(None,)*length if values is None else tuple(values)
        if len(result)!=length:
            raise ValueError(f"wrong length for {name}")
        for value in result:
            if value is not None:
                _positive(**{name:value})
        return result

    deadlines=limits("deadlines",deadlines,len(active))
    targets=limits("targets",targets,n)
    first_steps=limits("first_steps",first_steps,n)
    first_ticks=limits("first_ticks",first_ticks,n)
    if not waiting:
        pacer.batch(active,(),deadlines=deadlines)
        return Promises(True,"feasible",0,(),0)

    # Short-circuit impossibilities in the suffix before considering
    # alternate times for the head. Validate the incoming snapshot first
    # on rejection so a corrupt cohort is never classified as a new miss.
    g,c=pacer.guard,pacer.clock
    work=-prefilled
    for job,bound,h,t in zip(waiting,targets,first_steps,first_ticks):
        d=_smaller(bound,pacer.gap_ticks)
        work+=job.prompt
        need=ceildiv(work,g.slots)
        if g.charge(job.prompt+job.limit-g.lag)>g.blocks:
            reject="individual_memory"
        elif (job.limit>1 and d is not None
              and c.cost(0,job.prompt+job.limit-1-g.lag,1)>d):
            reject="individual_time"
        elif ((h is not None and h<need)
              or (t is not None and t<c.fixed*need+c.prefill*work)):
            reject="prefix_deadline"
        else:
            continue
        pacer.plan(active,waiting[0],prefilled=prefilled,deadlines=deadlines,
                   deadline=targets[0])
        return Promises(False,reject,0)

    step=list(first_steps)
    tick=list(first_ticks)
    for i in range(n-2,-1,-1):
        if step[i+1] is None and tick[i+1] is None:
            continue
        # Drop all earlier streams. Keep one last prompt token of job i
        # on the opening step. Even this relaxed two-job problem needs
        # a definite separation between consecutive first emissions.
        pair=pacer.plan((waiting[i],),waiting[i+1],spent=1,
                        deadlines=(targets[i],),deadline=targets[i+1])
        if not pair.feasible:
            raise ArithmeticError("individually feasible pair has no schedule")
        if step[i+1] is not None:
            step[i]=_smaller(step[i],step[i+1]-(pair.earliest-1))
        if tick[i+1] is not None:
            tick[i]=_smaller(tick[i],tick[i+1]-(pair.worst_ticks-c.fixed-c.prefill))

    def search(state,i):
        return _options(pacer,state,waiting[i],targets[i],
                        0 if i else prefilled,0 if i else discard_limit,step[i],tick[i],
                        (waiting,step,tick,i))

    state=_State(active,deadlines)
    stack=[(state,search(state,0))]
    choices=[]
    nodes=0
    while stack:
        state,iterator=stack[-1]
        branch=next(iterator,None)
        if branch is None:
            stack.pop()
            if choices:
                choices.pop()
            continue
        if max_nodes is not None and nodes>=max_nodes:
            return Promises(None,"node_limit",nodes)
        nodes+=1
        plan,drop=branch
        i=len(choices)
        choices.append((state,plan,drop))
        if len(choices)==n:
            return Promises(True,"feasible",nodes,_records(pacer,choices),choices[0][2])
        child=_next(pacer,state,plan,waiting[i],targets[i],first_ticks[i])
        stack.append((child,search(child,i+1)))
    return Promises(False,"infeasible",nodes)
