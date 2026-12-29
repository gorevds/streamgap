"""Reclaimable prompt work before first output, with bounded discarded tokens."""

from dataclasses import dataclass, field
from typing import Sequence

from .calendar import Pacer, _count, _schedule, _windows
from .guard import Stream, Window, _positive
from .replay import _reach


@dataclass(frozen=True, slots=True)
class Advance:
    """One action before the next commit.

    First release the last drop prefilled tokens, then compute chunk new
    tokens. prefix is the resulting processed length. If complete is false,
    retain exactly this prefix and pass remaining as the next discard limit.
    """
    drop: int
    chunk: int
    prefix: int
    complete: bool
    remaining: int | None


@dataclass(frozen=True, slots=True)
class Preview:
    """Attainable first emissions and the most progress that is safe now.

    minimum_drop and best_ticks refer to a fixed optimal schedule. The
    rolling action can spend more work than that schedule. The optional
    first-token deadline is respected by carrying its remaining ticks
    through every decision.
    """
    reason: str
    windows: tuple[Window,...]
    minimum_drop: int | None
    best_ticks: int | None
    action: Advance | None
    _ends: tuple[int,...] = field(repr=False)
    _spans: tuple = field(repr=False)
    _initial: int = field(repr=False)
    _prompt: int = field(repr=False)

    @property
    def feasible(self):
        return bool(self.windows)

    @property
    def earliest(self):
        return self.windows[0].first if self.windows else None

    def fixed_chunk(self, step: int = 1) -> int:
        """Fixed alternative. Drop minimum_drop once, then follow these chunks."""
        from bisect import bisect_left
        _positive(step=step)
        if not self.feasible:
            raise ValueError(f"no feasible plan: {self.reason}")

        def done(t):
            if t==0:
                return self._initial-self.minimum_drop
            if t>=self.earliest:
                return self._prompt
            return self._spans[bisect_left(self._ends,t)].cumulative(t)

        return done(step)-done(step-1)

    def summary(self):
        from dataclasses import asdict
        return dict(reason=self.reason, earliest=self.earliest, best_ticks=self.best_ticks,
                    minimum_drop=self.minimum_drop,
                    windows=[[w.first,w.last] for w in self.windows],
                    action=asdict(self.action) if self.action else None)


def _costs(phases, active, p, x, clock, lag, spent, credit, h, first_ticks):
    """Minimum ticks at h and last eligible step under a first-token target.

    For a feasible finish within a phase all its earlier steps can hold
    p-1. Thus only previous complete phases contribute to forced drops.
    """
    due = sorted((s.limit-s.emitted, s.prompt+s.emitted-lag) for s in active)
    context = sum(v for _,v in due)
    count = len(due)
    k = 0
    elapsed = clock.prefill*spent-credit
    # Count pending first emitters as decoders in the arithmetic sum
    # and remove the fictitious first decode exactly once here.
    elapsed -= sum(clock.decode+clock.context*(s.prompt-lag)
                   for s in active if not s.emitted)
    keep = p-1
    best = None
    ceiling = None
    for phase in phases:
        a = phase.first
        base = clock.cost(0,context+count*(a-1),count)
        slope = clock.context*count
        constant = elapsed+clock.prefill*(p-min(x,keep))
        if a<=h<=phase.last:
            length = h-a+1
            best = constant+base*length+slope*length*(length-1)//2
            if first_ticks is None:
                break
        if first_ticks is not None and ceiling is None:
            available = first_ticks-constant
            prefix = 0 if available<0 else _reach(base,slope,available+1)-1
            if prefix < phase.length or count==0:
                ceiling = a-1+prefix
                if best is not None:
                    break
        keep = min(keep,phase.hold)
        elapsed += base*phase.length+slope*phase.length*(phase.length-1)//2
        while k<len(due) and due[k][0]==phase.last:
            context-=due[k][1]
            count-=1
            k+=1
    return best,ceiling


def preview(
    pacer: Pacer, active: Sequence[Stream], candidate: Stream, *,
    prefilled: int = 0, discard_limit: int | None = 0, first_ticks: int | None = None,
    deadlines: Sequence[int | None] | None = None, deadline: int | None = None,
    spent: int | None = None, first_credit: int = 0,
) -> Preview:
    """Check all starting steps and maximize safe prefill progress in this one.

    Same conventions as Pacer.plan. The worker must be able to release a
    suffix of the candidate's unfinished prompt before a commit, with no
    decoder or other prefix affected. The total discard limit applies from
    the current snapshot. None allows unlimited future drops. No emitted
    work is ever discarded.

    first_ticks constrains time to the candidate's first output from this
    snapshot. Subtract actual elapsed ticks before replanning. Do not share
    a deadline-constrained completion with new younger work. deadline is a
    separate bound on the candidate's later decode gaps. first_credit
    reduces this step's fixed overhead only.
    """
    if not isinstance(pacer,Pacer):
        raise TypeError("expected a Pacer")
    if discard_limit is not None:
        _count("discard_limit",discard_limit)
    if first_ticks is not None:
        _positive(first_ticks=first_ticks)
    active=tuple(active)
    if not isinstance(candidate,Stream) or not all(isinstance(s,Stream) for s in active):
        raise TypeError("active and candidate entries must be Stream objects")
    initial=pacer.plan(active,candidate,prefilled=prefilled,deadlines=deadlines,
                       deadline=deadline,spent=spent,first_credit=first_credit)
    g,clock=pacer.guard,pacer.clock
    p,x=candidate.prompt,prefilled

    def reject(why):
        return Preview(why,(),None,None,None,(),(),x,p)

    if initial.reason in ("individual_memory","individual_time"):
        return reject(initial.reason)
    phases=initial._phases
    floor=0 if discard_limit is None else max(0,x-discard_limit)
    possible=initial.windows if floor==x else _windows(phases,p,x,floor=floor)
    if not possible:
        return reject("discard_limit")
    h=possible[0].first
    limit=min((s.hold for s in phases if s.last<h),default=p-1)
    minimum=max(0,x-limit)
    if spent is None:
        spent=sum(s.prompt for s in active if not s.emitted)
    best,last=_costs(phases,active,p,x,clock,g.lag,spent,first_credit,h,first_ticks)
    if first_ticks is not None:
        if best>first_ticks:
            return reject("first_ticks")
        possible=tuple(Window(w.first,last if w.last is None else min(w.last,last))
                       for w in possible if w.first<=last)
    ends,spans=_schedule(phases,h,p,x-minimum)
    if h==1:
        action=Advance(0,p-x,p,True,discard_limit)
    else:
        free=g.blocks-sum(g.charge(s.prompt+s.emitted+1-g.lag) for s in active)
        room=min(free*g.block,p-1)
        if len(active)==g.sequences or g.reserve_prompt and free*g.block<p:
            room=0
        drop=max(0,x-room)
        left=None if discard_limit is None else discard_limit-drop
        risk=left
        if first_ticks is not None and clock.prefill:
            time_room=minimum+(first_ticks-best)//clock.prefill-drop
            risk=time_room if risk is None else min(risk,time_room)
        progress=min(room,x+phases[0].budget.total(1))
        if risk is not None:
            progress=min(progress,limit+risk)
        chunk=progress-(x-drop)
        if chunk<0 or (left is not None and left<0):
            raise ArithmeticError("invalid carry decision")
        action=Advance(drop,chunk,progress,False,left)
    return Preview("feasible",possible,minimum,best,action,ends,spans,x,p)
