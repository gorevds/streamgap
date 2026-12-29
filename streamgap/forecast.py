"""Plan on a maximum-length copy while the accepted program runs.

Inputs and results are immutable local records for a trusted solver. The
owner keeps exclusive control of the real queue. No executor, timer or
thread is started by this module.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from typing import Sequence
from .calendar import Pacer,_count,_smaller
from .cohort import CohortPlan
from .contracts import DeadlineQueue,DeadlineState,Offer
from .controller import Controller,Snapshot
from .promises import Promises


@dataclass(frozen=True,slots=True)
class Adoption:
    """Only installed=True admits the offers. Failures are nonmutating."""
    installed: bool
    reason: str


@dataclass(frozen=True,slots=True)
class Proposal:
    """A conditional plan at an absolute worker step, not an admission."""
    step: int
    ticks: int
    reason: str
    plan: Promises | CohortPlan | None
    _revision: tuple[str,int] = field(repr=False)
    _worker: Snapshot = field(repr=False)
    _offers: tuple[Offer,...] = field(repr=False)
    _origin: tuple[int,int] = field(repr=False)

    @property
    def ready(self):
        return self.plan is not None and self.plan.feasible is True


@dataclass(frozen=True,slots=True)
class Forecast:
    """A boundary copy with pending offers timed from that boundary.

    The copy may be passed to a trusted local solver process. Keep the
    original worker on its accepted plan until a successful install.
    """
    after: int
    offers: tuple[Offer,...]
    _revision: tuple[str,int] = field(repr=False)
    _pacer: Pacer = field(repr=False)
    _origin: DeadlineState = field(repr=False)
    _position: int = field(repr=False)
    _program: tuple = field(repr=False)
    _trim: tuple | None = field(repr=False)

    def solve(self, *, max_nodes: int | None = 10000, use_cohort: bool = False,
              max_horizon: int | None = 4096, max_rounds: int | None = 10000,
              earliest: bool = False) -> Proposal:
        """Continue the old plan to the requested step, then try the offers.

        A negative answer concerns the projection only. If the full path
        drains before the requested boundary there is no target. Submit
        an earlier forecast or use the actual empty state instead.
        """
        if type(use_cohort) is not bool or type(earliest) is not bool:
            raise TypeError("use_cohort and earliest must be boolean")
        if earliest and not use_cohort:
            raise ValueError("earliest is an option of the cohort solver")
        for key,x in (("max_nodes",max_nodes),("max_rounds",max_rounds),("max_horizon",max_horizon)):
            if x is not None:
                _count(key,x)
        origin=self._origin
        base=origin.worker
        q=DeadlineQueue(self._pacer,discard_limit=base.discard_limit)
        q._core=Controller.restore(self._pacer,base)
        q._program=dict(self._program)
        q._position=self._position
        q._trim=self._trim
        q._reserved=origin.reserved_ticks
        q._ticks=origin.ticks
        for r,h,t in zip(base.queue,origin.first_steps,origin.first_ticks):
            q._due[r.key]=(None if h is None else base.step+h,
                           None if t is None else origin.ticks+t)
        for _ in range(self.after):
            if not q:
                return self._result("drained",None,q.snapshot())
            d=q.prepare()
            ended=[]
            for key in d.emissions:
                if q._core._live.get(key,0)+1==q._core._jobs[key].limit:
                    ended.append(key)
            q.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=ended,
                     discarded=dict([d.trim]) if d.trim else {})
        future=q.snapshot()
        offers=[]
        for o in self.offers:
            h=None if o.first_steps is None else o.first_steps-self.after
            t=None if o.first_ticks is None else o.first_ticks-(q.ticks-origin.ticks)
            if (h is not None and h<=0) or (t is not None and t<=0):
                return self._result("projected_expiry",None,future)
            offers.append(Offer(o.job,h,t))
        if use_cohort:
            result=q.admit_cohort(offers,earliest=earliest,max_horizon=max_horizon,max_rounds=max_rounds)
        else:
            result=q.admit(offers,max_nodes=max_nodes)
        return self._result("ready" if result.feasible else result.reason,result,future)

    def _result(self,reason,plan,state):
        return Proposal(state.worker.step,state.ticks,reason,plan,self._revision,state.worker,
                        self.offers,(self._origin.worker.step,self._origin.ticks))


def capture(q: DeadlineQueue, offers: Sequence[Offer], after: int) -> Forecast:
    _count("after",after)
    state=q.snapshot()
    keys=set(q._core._jobs)
    offers=tuple(offers)
    for o in offers:
        if not isinstance(o,Offer):
            raise TypeError("expected Offer records")
        if o.job.key in keys:
            raise ValueError("duplicate key")
        keys.add(o.job.key)
    return Forecast(after,offers,q._revision,q._pacer,state,q._position,
                    tuple(q._program.items()),q._trim)


def adopt(q: DeadlineQueue, proposal: Proposal, extra_ticks: int, *,
          idle_ticks: int | None = None) -> Adoption:
    """Validate a trusted solver output, with no schedule search on this path."""
    if not isinstance(proposal,Proposal):
        raise TypeError("expected a Proposal from Forecast.solve")
    _count("extra_ticks",extra_ticks)
    if idle_ticks is not None:
        _count("idle_ticks",idle_ticks)
    state=q.snapshot()
    if proposal._revision!=q._revision:
        return Adoption(False,"stale")
    if not proposal.ready:
        return Adoption(False,"no_plan")
    actual=state.worker
    expected=proposal._worker
    plan=proposal.plan
    if idle_ticks is None:
        if q.step!=proposal.step:
            return Adoption(False,"early" if q.step<proposal.step else "late")
        if (actual.queue!=expected.queue or actual.prefilled!=expected.prefilled
                or actual.discarded!=expected.discarded
                or actual.discard_limit!=expected.discard_limit):
            return Adoption(False,"different_prefix")
        # No missing decoder may reappear, and no new decoder may be added.
        shadow={r.key:(r,e) for r,e in expected.active}
        if any(shadow.get(r.key)!=(r,e) for r,e in actual.active):
            return Adoption(False,"different_decoders")
        program=plan.jobs
        drop=plan.initial_drop
    else:
        if q:
            return Adoption(False,"busy")
        if not proposal._offers:
            return Adoption(False,"no_offers")
        # Drop all projected old jobs, including their incomplete work.
        # No offered request can have a retained prefix at the forecast.
        program=plan.jobs[len(expected.queue):]
        drop=0
        extra_ticks+=idle_ticks
    old_step,old_ticks=proposal._origin
    limits=[]
    for o in proposal._offers:
        limits.append((None if o.first_steps is None else old_step+o.first_steps,
                       None if o.first_ticks is None else old_ticks+o.first_ticks))
    deadlines=[q._due[r.key] for r in actual.queue]+limits
    reserved=state.reserved_ticks+extra_ticks
    if len(program)!=len(deadlines):
        raise ValueError("proposal does not match the waiting jobs")
    for j,(step,ticks) in zip(program,deadlines):
        if (step is not None and q.step+j.first>step or
                ticks is not None and q.ticks+j.worst_ticks+reserved>ticks):
            return Adoption(False,"first_deadline")
    if reserved and actual.active:
        p=q._pacer
        due=p.gap_ticks
        context=0
        for r,e in actual.active:
            due=_smaller(due,r.deadline)
            context+=r.prompt+e-p.guard.lag
        cost=p.clock.cost(sum(plan.chunks(1)),context,len(actual.active))
        if due is not None and cost+reserved>due:
            return Adoption(False,"gap_deadline")
    jobs=actual.queue+tuple(o.job for o in proposal._offers)
    # All checks precede mutation. The solver already checked each new
    # request against the same worker. Revision excludes concurrent edits.
    for o,pair in zip(proposal._offers,limits):
        q._core.enqueue(o.job)
        q._due[o.job.key]=pair
    q._position=0
    q._trim=(jobs[0].key,drop) if drop else None
    q._reserved=reserved if q else 0
    q._program={r.key:j for r,j in zip(jobs,program)}
    q._changed()
    return Adoption(True,"installed")
