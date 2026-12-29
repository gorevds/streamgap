"""Trace evaluation with hard commitments and explicit non-service outcomes."""
from dataclasses import dataclass
from typing import Sequence

from .calendar import Clock, Pacer, _count
from .contracts import DeadlineQueue, Offer
from .controller import Request
from .guard import Guard, _positive
from .replay import Arrival, Service
from ._offered import OfferedQueue


@dataclass(frozen=True, slots=True)
class Admission:
    """An outcome for every offered job, including clients never served."""
    status: str
    attempts: int
    waited: bool
    admitted_after: int | None
    service: Service | None


@dataclass(frozen=True, slots=True)
class AdmissionReplay:
    """Offered denominators and conditional latency for accepted jobs."""
    policy: str
    offers: tuple[Admission,...]
    first_ticks: int
    gap_ticks: int
    max_nodes: int | None
    steps: int
    end_ticks: int
    busy_ticks: int
    outputs: int
    peak_blocks: int
    nodes: int
    peak_nodes: int
    open_calls: int
    cohort_rounds: int | None = 0
    cohort_calls: int = 0
    rounds: int = 0
    peak_rounds: int = 0
    resolved: int = 0
    additional: int = 0
    cohort_earliest: bool = False

    def summary(self):
        accepted=[r.service for r in self.offers if r.service is not None]
        first=sorted(s.first for s in accepted)
        n=len(first)
        result=dict(policy=self.policy,n=len(self.offers),served=n,unserved=len(self.offers)-n,
                    target=self.first_ticks,gap=self.gap_ticks,budget=self.max_nodes,
                    infeasible=sum(x.status=="infeasible" for x in self.offers),
                    unknown=sum(x.status=="open" for x in self.offers),
                    expired=sum(x.status=="expired" for x in self.offers),
                    deferred=sum(x.waited for x in self.offers),
                    rescued=sum(x.waited and x.service is not None for x in self.offers),
                    attempts=sum(x.attempts for x in self.offers),
                    max_tries=max((x.attempts for x in self.offers),default=0),
                    open_calls=self.open_calls,nodes=self.nodes,peak_nodes=self.peak_nodes,
                    steps=self.steps,end_ticks=self.end_ticks,busy_ticks=self.busy_ticks,
                    tokens=self.outputs,blocks=self.peak_blocks,
                    first_p99=first[(99*n+99)//100-1] if n else None,
                    first_max=max(first,default=0),
                    gap_max=max((s.worst_gap for s in accepted),default=0))
        if self.cohort_rounds!=0:
            result.update(cohort_rounds=self.cohort_rounds,cohort_calls=self.cohort_calls,
                          rounds=self.rounds,peak_rounds=self.peak_rounds,
                          resolved=self.resolved,additional=self.additional)
        if self.cohort_earliest:
            result.update(cohort_earliest=True)
        return result


def admission_replay(
    arrivals: Sequence[Arrival], guard: Guard, clock: Clock = Clock(), *,
    first_ticks: int, gap_ticks: int, defer: bool = True,
    max_nodes: int | None = 64, cohort_rounds: int | None = 0,
    compress: bool = False, cohort_earliest: bool = False,
) -> AdmissionReplay:
    """Offer one job at a time in timestamp order to a DeadlineQueue.

    Each first deadline starts at recorded arrival, including time inside
    the current commit. With defer=True, an unaccepted head waits outside
    the worker and blocks subsequent offers. Retry after a departure.
    Retire the head once even its prompt alone cannot meet the deadline.
    With defer=False, immediately report each missed admission. Never count
    unserved offers as successes. Times exclude costs outside the clock.
    Input jobs must be individually serviceable. No output limits change.
    A positive cohort_rounds or None triggers a second test on inconclusive
    searches using up to this many propagation rounds per call. None allows
    unlimited rounds. The horizon cap for that test remains 4096. Use
    compress=True to combine pure decode runs in a separate event replay.
    With cohort_earliest=True the second test spends its round budget on
    minimizing first steps in order, and may exhaust it before certification.
    """
    _positive(first_ticks=first_ticks,gap_ticks=gap_ticks)
    if type(defer) is not bool:
        raise TypeError("defer must be boolean")
    if max_nodes is not None:
        _count("max_nodes",max_nodes)
    if type(cohort_earliest) is not bool:
        raise TypeError("cohort_earliest must be boolean")
    if cohort_earliest and cohort_rounds==0:
        raise ValueError("cohort_earliest requires a second test")
    if type(compress) is not bool:
        raise TypeError("compress must be boolean")
    if cohort_rounds is not None:
        _count("cohort_rounds",cohort_rounds)
    rows=tuple(arrivals)
    g,c=guard,clock
    pacer=Pacer(g,c,gap_ticks)
    q=OfferedQueue(pacer,rows,first_ticks) if compress else DeadlineQueue(pacer)
    for i,r in enumerate(rows):
        if not isinstance(r,Arrival):
            raise TypeError("expected Arrival records")
        if i and rows[i-1].at>r.at:
            raise ValueError("arrivals must be sorted")
        if g.charge(r.prompt+r.limit-g.lag)>g.blocks:
            raise ValueError(f"row {i}: individual memory")
        if r.limit>1 and c.cost(0,r.prompt+r.limit-1-g.lag,1)>gap_ticks:
            raise ValueError(f"row {i}: individual time")
    n=len(rows)
    service=[[0]*5 for _ in rows]
    admitted=[None]*n
    status=[None]*n
    attempts=[0]*n
    held=[False]*n
    seen=[0]*n
    time=pos=nodes=peak=peak_nodes=open_calls=0
    calls=rounds=peak_rounds=resolved=additional=0
    wake=True
    while q or pos<n:
        if not q:
            time=max(time,rows[pos].at)
            wake=True
        while pos<n and rows[pos].at<=time:
            row=rows[pos]
            left=first_ticks+row.at-time
            least=c.fixed*((row.prompt+g.slots-1)//g.slots)+c.prefill*row.prompt
            if left<=0 or (defer and left<least):
                status[pos]="expired"
            elif held[pos] and not wake:
                break
            else:
                if compress:
                    decision=q.test(pos,time,rounds=0,nodes=max_nodes)
                else:
                    offer=Offer(Request(str(pos),row.prompt,row.limit),first_ticks=left)
                    decision=q.admit((offer,),max_nodes=max_nodes)
                attempts[pos]+=1
                nodes+=decision.nodes
                peak_nodes=max(peak_nodes,decision.nodes)
                if decision.feasible is None and cohort_rounds!=0:
                    calls+=1
                    if compress:
                        decision=q.test(pos,time,rounds=cohort_rounds,earliest=cohort_earliest)
                    else:
                        decision=q.admit_cohort((offer,),max_rounds=cohort_rounds,earliest=cohort_earliest)
                    rounds+=decision.rounds
                    peak_rounds=max(peak_rounds,decision.rounds)
                    resolved+=int(decision.feasible is not None)
                    additional+=int(decision.feasible is True)
                if decision.feasible:
                    status[pos]="accepted"
                    admitted[pos]=time-row.at
                else:
                    unresolved=decision.feasible is None
                    open_calls+=int(unresolved)
                    if q and defer:
                        held[pos]=True
                        break
                    status[pos]="open" if unresolved else "infeasible"
            pos+=1
        if not q:
            continue
        if compress:
            target=None
            if pos<n:
                r=rows[pos]
                target=r.at
                if held[pos]:
                    need=c.fixed*((r.prompt+g.slots-1)//g.slots)+c.prefill*r.prompt
                    target+=first_ticks-need+1
                if target<=time:
                    raise ArithmeticError("missed admission boundary")
            time,blocks,wake=q.advance(time,target,service,seen)
            peak=max(peak,blocks)
            continue
        d=q.prepare()
        for key in d.launch:
            i=int(key)
            service[i][0]=time-rows[i].at
        peak=max(peak,d.blocks)
        time+=d.ticks
        ended=[]
        for key in d.emissions:
            i=int(key)
            item=service[i]
            if not seen[i]:
                item[1]=time-rows[i].at
                item[4]=d.step
                if item[1]>first_ticks:
                    raise ArithmeticError("accepted first deadline violated")
            else:
                item[3]=max(item[3],d.ticks)
                if d.ticks>gap_ticks:
                    raise ArithmeticError("accepted gap deadline violated")
            seen[i]+=1
            if seen[i]==rows[i].outputs:
                item[2]=time-rows[i].at
                ended.append(key)
        q.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=ended)
        wake=bool(ended)
    offers=[]
    for i,row in enumerate(rows):
        item=Service(*service[i]) if status[i]=="accepted" else None
        if not status[i] or seen[i]!=(row.outputs if item else 0):
            raise ArithmeticError("incomplete admission replay")
        offers.append(Admission(status[i],attempts[i],held[i],admitted[i],item))
    return AdmissionReplay("defer" if defer else "immediate",tuple(offers),first_ticks,
                           gap_ticks,max_nodes,q.step,time,q.ticks,sum(seen),peak,
                           nodes,peak_nodes,open_calls,cohort_rounds,
                           calls,rounds,peak_rounds,resolved,additional,cohort_earliest)
