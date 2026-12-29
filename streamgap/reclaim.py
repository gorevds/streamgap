"""Rolling, bounded reclamation of an unfinished FCFS prompt."""

from dataclasses import dataclass
from typing import Sequence

from ._integer import Pages
from .calendar import Clock, Pacer, _count
from .guard import Guard, Stream
from .preview import preview
from .replay import Arrival, Replay, Service, _reach


@dataclass(frozen=True, slots=True)
class ReclaimReplay(Replay):
    """The discard counter resets when the head emits its first output."""
    discarded: tuple[int,...]
    drops: int
    slots_used: int

    def summary(self, *, gap_ticks=None, first_ticks=None):
        out=Replay.summary(self,gap_ticks=gap_ticks,first_ticks=first_ticks)
        out.update(discarded=sum(self.discarded),drops=self.drops,
                   repeated=sum(x>0 for x in self.discarded),
                   lost_max=max(self.discarded,default=0),slots_used=self.slots_used)
        return out


def reclaim_replay(
    arrivals: Sequence[Arrival], guard: Guard, clock: Clock = Clock(), *,
    discard_limit: int | None = 0, gap_ticks: int | None = None,
    compress: bool = True, share_extra: bool = True,
) -> ReclaimReplay:
    """Advance the FCFS head as far as possible under its discard limit.

    No decoder is ever evicted. The worker must be able to discard exactly
    a suffix of a single unfinished prompt before a commit. With full prompt
    reservation only whole-prefix drops are needed. Pending first emissions
    can share the same commit when there are spare resources. This replay
    applies no first-token deadline. Each job has a fresh discard allowance.
    With share_extra=False the additional risk on a step already making a
    first emission is zero. This does not promise global queue dominance.
    """
    if discard_limit is not None:
        _count("discard_limit",discard_limit)
    if type(share_extra) is not bool:
        raise TypeError("share_extra must be boolean")
    if type(compress) is not bool:
        raise TypeError("compress must be boolean")
    pacer=Pacer(guard,clock,gap_ticks)
    g=guard
    rows=tuple(arrivals)
    for i,r in enumerate(rows):
        if not isinstance(r,Arrival):
            raise TypeError("expected Arrival records")
        if i and rows[i-1].at>r.at:
            raise ValueError("arrivals must be sorted")
        if g.charge(r.prompt+r.limit-g.lag)>g.blocks:
            raise ValueError(f"row {i}: individual memory")
        if (gap_ticks is not None and r.limit>1 and
                clock.cost(0,r.prompt+r.limit-1-g.lag,1)>gap_ticks):
            raise ValueError(f"row {i}: individual time")
    queue=tuple(Stream(r.prompt,r.limit) for r in rows)
    n=len(rows)
    launch=[None]*n
    first=[0]*n
    last=[0]*n
    starts=[0]*n
    gaps=[0]*n
    lost=[0]*n
    live={}
    pos=t=step=busy=peak=checks=intervals=drops=carry=used_total=0
    while live or pos<n:
        if not live and not carry:
            t=max(t,rows[pos].at)
        intervals+=1
        context=sum(rows[i].prompt+e-g.lag for i,e in live.items())
        finish=min((rows[i].outputs-e for i,e in live.items()),default=1)
        base=clock.cost(0,context,len(live))
        slope=clock.context*len(live)
        count=1
        if compress and (pos==n or rows[pos].at>t):
            count=finish
            if pos<n:
                count=min(count,_reach(base,slope,rows[pos].at-t))
        before=pos
        cohort=None
        used=0
        while pos<n and rows[pos].at<=t:
            if not carry and (len(live)+pos-before==g.sequences or
                              len(live)+used==g.slots):
                if compress and not used:
                    count=finish
                break
            if cohort is None:
                cohort=[Stream(rows[i].prompt,rows[i].limit,e) for i,e in live.items()]
                cohort.extend(queue[before:pos])
            head=queue[pos]
            left=None if discard_limit is None else discard_limit-lost[pos]
            if used and not share_extra:
                left=0
            schedule=preview(pacer,cohort,head,prefilled=carry,spent=used,
                             discard_limit=left)
            checks+=1
            if not schedule.feasible:
                raise ArithmeticError(f"lost carried job {pos}: {schedule.reason}")
            action=schedule.action
            if action.drop:
                lost[pos]+=action.drop
                drops+=1
            if action.chunk and launch[pos] is None:
                launch[pos]=t-rows[pos].at
            used+=action.chunk
            if not action.complete:
                carry=action.prefix
                if compress and not used:
                    # No departure can be crossed. While the cohort is
                    # unchanged, neither spare budget nor hold cap can
                    # increase. Stop at a forced trim or a planned finish.
                    count=min(finish,schedule.earliest-1)
                    if carry and count>1:
                        lengths=[rows[i].prompt+e-g.lag for i,e in live.items()]
                        profile=Pages(g.block,lengths)
                        for x in lengths:
                            profile.insert(x)
                        charge=g.charge(head.prompt if g.reserve_prompt else carry)
                        count=min(count,profile.through(g.blocks-charge))
                break
            cohort.append(head)
            carry=0
            pos+=1
        if count<=0 or (not used and not live) or (used and count!=1):
            raise ArithmeticError("invalid replay progress")
        used_total+=used+count*len(live)
        largest=base+slope*(count-1)+clock.prefill*used
        duration=count*base+slope*count*(count-1)//2+clock.prefill*used
        if live and gap_ticks is not None and largest>gap_ticks:
            raise ArithmeticError("decode budget exceeded")
        t+=duration
        busy+=duration
        step+=count
        nxt={}
        pages=0
        seats=len(live)+(pos-before)+int(bool(carry))
        for i,e in live.items():
            r=rows[i]
            pages+=g.charge(r.prompt+e+count-g.lag)
            gaps[i]=max(gaps[i],largest)
            e+=count
            if e==r.outputs:
                last[i]=t-r.at
            else:
                nxt[i]=e
        for i in range(before,pos):
            r=rows[i]
            pages+=g.charge(r.prompt+1-g.lag)
            first[i]=t-r.at
            starts[i]=step
            if r.outputs==1:
                last[i]=first[i]
            else:
                nxt[i]=1
        if carry:
            pages+=g.charge(rows[pos].prompt if g.reserve_prompt else carry)
        if pages>g.blocks or seats>g.sequences or len(live)+used>g.slots:
            raise ArithmeticError("invalid resource use")
        peak=max(peak,pages)
        live=nxt
    if used_total!=sum(r.prompt+r.outputs-1 for r in rows)+sum(lost):
        raise ArithmeticError("slot mismatch")
    if discard_limit is not None and any(x>discard_limit for x in lost):
        raise ArithmeticError("discard limit exceeded")
    services=tuple(Service(*x) for x in zip(launch,first,last,gaps,starts))
    return ReclaimReplay("reclaim",step,busy,t,peak,checks,intervals,services,
                         tuple(lost),drops,used_total)
