"""Transactional admission to a queue with promised first emissions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence
from uuid import uuid4

if TYPE_CHECKING:
    from .forecast import Adoption,Forecast,Proposal

from .calendar import Pacer, _count, _smaller
from .controller import (BudgetShortfall, Controller, Dispatch, Drift, Request,
                         Snapshot)
from .guard import UnsafeCohort, _positive
from .promises import Promises, _old_ticks, promises
from .cohort import CohortJob, CohortPlan, cohort_promises


@dataclass(frozen=True, slots=True)
class Offer:
    """Inclusive remaining step and tick limits from this boundary."""
    job: Request
    first_steps: int | None = None
    first_ticks: int | None = None

    def __post_init__(self):
        if not isinstance(self.job,Request):
            raise TypeError("expected a Request")
        for key,x in (("first_steps",self.first_steps),("first_ticks",self.first_ticks)):
            if x is not None:
                _positive(**{key:x})


@dataclass(frozen=True, slots=True)
class DeadlineState:
    """A boundary snapshot and the remaining deadlines of all waiting jobs."""
    worker: Snapshot
    ticks: int
    first_steps: tuple[int | None,...]
    first_ticks: tuple[int | None,...]
    reserved_ticks: int = 0


@dataclass(frozen=True, slots=True)
class Headroom:
    """Remaining extra ticks for this commit. None denotes no limit."""
    gap: int | None
    first: int | None
    first_key: str | None

    @property
    def limit(self):
        return _smaller(self.gap,self.first)


class DeadlineQueue:
    """Protect accepted FCFS deadlines on one controllable worker.

    Use admit for an all-or-nothing addition to the queue. An unsuccessful
    search leaves every accepted plan unchanged. An early stop never forces
    a search. The caller serializes all operations and must budget the entire
    interval between commits, including search, in the supplied clock.
    No unplanned work may use the worker. Use prepare and commit as for
    Controller. Pending proposals may be withdrawn only before submission.
    """

    def __init__(self, pacer: Pacer, *, discard_limit: int | None = 0):
        self._core=Controller(pacer,discard_limit=discard_limit)
        self._pacer=pacer
        self._ticks=self._position=self._next_position=self._reserved=0
        self._due={}
        self._program={}
        self._trim=None
        self._revision=(uuid4().hex,0)

    def _changed(self):
        worker,version=self._revision
        self._revision=worker,version+1

    def forecast(self, offers: Sequence[Offer], *, after: int = 1) -> Forecast:
        """Copy the fixed schedule for a background admission calculation.

        Offers are relative to this boundary and remain unaccepted.
        Invoke the copy's solve method outside the worker's critical path.
        Continue serving the old program for exactly after physical commits.
        """
        from .forecast import capture
        return capture(self,offers,after)

    def install(self, proposal: Proposal, *, extra_ticks: int = 0) -> Adoption:
        """Try one trusted forecast at its intended boundary.

        A success reserves extra_ticks for the upcoming commit. On any
        rejection there is no state change. Budget the check itself on
        the old program, including the failure path. Do not wait for a
        late solver while an accepted client needs service. On an empty
        worker extra_ticks must also include any idle time since the last
        completion, or since capture if already empty. In that case prefer
        install_idle with an explicit idle_ticks value.
        """
        from .forecast import adopt
        return adopt(self,proposal,extra_ticks)

    def install_idle(self, proposal: Proposal, *, idle_ticks: int,
                     extra_ticks: int = 0) -> Adoption:
        """Reuse only the new offers after the worker has emptied.

        idle_ticks is the elapsed time since the last completion, or
        since capture if the worker has stayed empty. extra_ticks covers
        additional launch and reporting costs above the clock. A success
        reserves both amounts in the upcoming commit. On a refusal no
        time is charged automatically. Keep aging the offers externally.
        """
        from .forecast import adopt
        return adopt(self,proposal,extra_ticks,idle_ticks=idle_ticks)

    def __len__(self):
        return len(self._core)

    @property
    def step(self):
        return self._core.step

    @property
    def ticks(self):
        return self._ticks

    @property
    def reserved_ticks(self):
        """Extra time held for the upcoming commit, including withdrawn proposals."""
        return self._reserved

    @property
    def fault(self):
        return self._core.fault

    @property
    def queued(self):
        return self._core.queued

    @property
    def resident(self):
        return self._core.resident

    def snapshot(self) -> DeadlineState:
        s=self._core.snapshot()
        steps=[]; times=[]
        for r in s.queue:
            h,t=self._due[r.key]
            steps.append(None if h is None else h-s.step)
            times.append(None if t is None else t-self._ticks)
        return DeadlineState(s,self._ticks,tuple(steps),tuple(times),self._reserved)

    @classmethod
    def restore(cls, pacer: Pacer, state: DeadlineState, *,
                max_nodes: int | None = 10000, use_cohort: bool = False,
                max_horizon: int | None = 4096,
                max_rounds: int | None = 10000) -> DeadlineQueue:
        """Revalidate a checkpoint after accounting for any downtime.

        The engine must match the checkpoint. Downtime during active
        service needs a separate time allowance. A failed search does
        not authorize dropping deadlines or using an unverified state.
        """
        _count("ticks",state.ticks)
        _count("reserved_ticks",state.reserved_ticks)
        if state.reserved_ticks and not (state.worker.queue or state.worker.active):
            raise ValueError("unassigned time on an empty worker")
        s=state.worker
        if not len(s.queue)==len(state.first_steps)==len(state.first_ticks):
            raise ValueError("one deadline pair is required per waiting job")
        worker=cls(pacer,discard_limit=s.discard_limit)
        worker._core=Controller.restore(pacer,s)
        worker._ticks=state.ticks
        worker._reserved=state.reserved_ticks
        for r,h,t in zip(s.queue,state.first_steps,state.first_ticks):
            Offer(r,h,t)
            worker._due[r.key]=(None if h is None else s.step+h,
                                None if t is None else state.ticks+t)
        if type(use_cohort) is not bool:
            raise TypeError("use_cohort must be boolean")
        if use_cohort:
            result=worker.admit_cohort((),max_horizon=max_horizon,max_rounds=max_rounds)
        else:
            result=worker.admit((),max_nodes=max_nodes)
        if result.feasible is None:
            raise BudgetShortfall("deadline search incomplete on restore")
        if not result.feasible:
            raise UnsafeCohort("cannot satisfy the saved first-output commitments")
        return worker

    def admit(self, offers: Sequence[Offer], *, max_nodes: int | None = 10000,
              min_headroom: int = 0) -> Promises:
        """Accept all offers exactly when feasible is True.

        An empty sequence requests optional reoptimization. Relative
        deadlines of previously admitted jobs decrease across commits.
        A successful return covers all still waiting jobs in FCFS order.
        min_headroom requires the candidate plan to leave at least this
        much room beyond any existing reserve on the first step. It does
        not itself spend or bill the charge. Use reserve_time before issue.
        """
        return self._test(offers,promises,min_headroom,max_nodes=max_nodes)

    def admit_cohort(self, offers: Sequence[Offer], *, earliest: bool = False,
                     max_horizon: int | None = 4096,
                     max_rounds: int | None = 10000,
                     min_headroom: int = 0) -> CohortPlan:
        """Use propagation for a queue with short first-output deadlines.

        A new plan replaces the previous one only on a complete success.
        The default is the greatest fixed start vector. Use earliest=True
        to minimize the vector in queue order. Unknown leaves the previous
        plan untouched. A round limit and a search node limit are different
        resources. Neither bounds CPU time.
        """
        return self._test(offers,cohort_promises,min_headroom,earliest=earliest,
                          max_horizon=max_horizon,max_rounds=max_rounds)

    def _test(self,offers,planner,min_headroom,**options):
        _count("min_headroom",min_headroom)
        state=self.snapshot()
        s=state.worker
        entries=tuple(offers)
        keys=set()
        for o in entries:
            if not isinstance(o,Offer):
                raise TypeError("expected Offer records")
            if o.job.key in keys or o.job.key in self._core._jobs:
                raise ValueError("duplicate key")
            keys.add(o.job.key)
        jobs=s.queue+tuple(o.job for o in entries)
        limits=state.first_steps+tuple(o.first_steps for o in entries)
        times=state.first_ticks+tuple(o.first_ticks for o in entries)
        plan=planner(self._pacer,[r.stream(e) for r,e in s.active],
                      [r.stream() for r in jobs],
                      deadlines=[r.deadline for r,e in s.active],
                      targets=[r.deadline for r in jobs],
                      prefilled=s.prefilled,discard_limit=self._core._left(False),
                      first_steps=limits,first_ticks=times,**options)
        if not plan.feasible:
            return plan
        min_headroom+=self._reserved
        if min_headroom:
            # Candidate screening keeps the current plan intact. A different
            # feasible plan could have more room, so report unknown on failure.
            short=any(t is not None and j.worst_ticks+min_headroom>t
                      for t,j in zip(times,plan.jobs))
            if s.active:
                p=self._pacer
                gap=p.gap_ticks
                context=0
                for request,e in s.active:
                    gap=_smaller(gap,request.deadline)
                    context+=request.prompt+e-p.guard.lag
                cost=p.clock.cost(sum(plan.chunks(1)),context,len(s.active))
                short=short or (gap is not None and cost+min_headroom>gap)
            if short:
                if isinstance(plan,Promises):
                    return Promises(None,"headroom",plan.nodes)
                return CohortPlan(None,"headroom",plan.horizon,plan.rounds)
        for o in entries:
            self._core.enqueue(o.job)
            self._due[o.job.key]=(None if o.first_steps is None else self.step+o.first_steps,
                                  None if o.first_ticks is None else self._ticks+o.first_ticks)
        self._position=0
        self._trim=(jobs[0].key,plan.initial_drop) if plan.initial_drop else None
        self._program={r.key:j for r,j in zip(jobs,plan.jobs)}
        self._changed()
        return plan

    def cancel(self, key: str):
        """Cancel after actual release. Other clients keep their fixed chunks."""
        self._core.cancel(key)
        self._changed()
        if not self._core:
            self._reserved=0
        self._program.pop(key,None)
        self._due.pop(key,None)
        if self._trim and self._trim[0]==key:
            self._trim=None

    def _next_work(self,job,start):
        # With no surviving decoders, idle commits can be erased. This
        # only shortens first-output times. Search a monotone prefix.
        if isinstance(job,CohortJob):
            return job.next_work(start)
        if job.chunk(start):
            return start
        plan=job._plan
        previous=plan.prefix(max(0,start-job._offset-1))
        lo,hi=max(job._offset+1,start),job.first
        while lo<hi:
            mid=(lo+hi)//2
            if plan.prefix(mid-job._offset)>previous:
                hi=mid
            else:
                lo=mid+1
        return lo

    def prepare(self) -> Dispatch | None:
        """Issue the next nonempty commit in the current accepted plan."""
        ctl=self._core
        if ctl.fault or ctl._pending is not None:
            return ctl.prepare()
        if not ctl.queued:
            return self._with_reserve(ctl.prepare())
        g,c=self._pacer.guard,self._pacer.clock
        step=self._position+1
        if not ctl._live:
            step=self._next_work(self._program[ctl._queue[0].key],step)
        self._next_position=step
        decoders=tuple(ctl._live)
        gap=self._pacer.gap_ticks if decoders else None
        context=charge=work=0
        for key,e in ctl._live.items():
            r=ctl._jobs[key]
            gap=_smaller(gap,r.deadline)
            x=r.prompt+e-g.lag
            context+=x
            charge+=g.charge(x+1)
        low=charge
        launch=[]; chunks=[]; first=[]
        partial=0
        for i,r in enumerate(ctl._queue):
            job=self._program[r.key]
            before=0 if i else ctl._prefilled-(self._trim[1] if self._trim else 0)
            take=job.chunk(step)
            if take:
                if not before:
                    launch.append(r.key)
                chunks.append((r.key,take))
                work+=take
            held=before+take
            if step<job.first:
                if held:
                    low+=g.charge(held)
                    charge+=g.charge(r.prompt if g.reserve_prompt else held)
                    partial=1
                break
            if step!=job.first or held!=r.prompt or not take:
                ctl._fail("fixed first output out of sync")
            first.append(r.key)
            blocks=g.charge(r.prompt+1-g.lag)
            charge+=blocks
            low+=blocks
        ticks=c.cost(work,context,len(decoders))
        tokens=work+len(decoders)
        if (not 0<tokens<=g.slots or charge>g.blocks
                or len(decoders)+len(first)+partial>g.sequences
                or gap is not None and ticks>gap):
            ctl._fail("fixed step violates its resource limits")
        for key in first:
            h,t=self._due[key]
            if ((h is not None and self.step+1>h)
                    or (t is not None and self._ticks+ticks>t)):
                ctl._fail("first-output commitment exceeded")
        ctl._pending=Dispatch(self.step+1,decoders,tuple(launch),tuple(chunks),
                              tuple(first),tokens,charge,low,ticks,gap,context,trim=self._trim)
        return self._with_reserve(ctl._pending)

    def _with_reserve(self,cmd):
        if cmd is not None and self._reserved:
            cmd=replace(cmd,ticks=cmd.ticks+self._reserved,overhead_ticks=self._reserved)
            self._core._pending=cmd
            if cmd.gap_limit is not None and cmd.ticks>cmd.gap_limit:
                self._core._fail("reserved time exceeds a gap deadline")
            self.headroom(cmd)
        return cmd

    def headroom(self, dispatch: Dispatch) -> Headroom:
        """Extra ticks on this proposal that preserve all accepted deadlines.

        Keep the worker locked through issue, overhead reservation and
        commit. This is a fixed-schedule bound on the full continuation.
        It charges all future logical steps, including ones an idle worker
        might later skip. No wall clock is read.
        """
        ctl=self._core
        if ctl._pending is None or dispatch is not ctl._pending:
            raise ValueError("dispatch is not pending here")
        if ctl.fault:
            raise Drift(ctl.fault)
        gap=None if dispatch.gap_limit is None else dispatch.gap_limit-dispatch.ticks
        jobs=tuple(ctl._queue)
        if not jobs:
            return Headroom(gap,None,None)
        live=tuple(ctl._jobs[k].stream(e) for k,e in ctl._live.items())
        c=self._pacer.clock
        lag=self._pacer.guard.lag
        retained=ctl._prefilled-(dispatch.trim[1] if dispatch.trim else 0)
        first=[self._program[j.key].first for j in jobs]
        remaining=key=None
        i=0
        prompt=-retained
        while i<len(jobs):
            end=first[i]
            k=end-self._next_position+1
            r=i
            deadline=None
            while r<len(jobs) and first[r]==end:
                job=jobs[r]
                prompt+=job.prompt
                due=self._due[job.key][1]
                if due is not None and (deadline is None or due<deadline):
                    deadline=due
                    client=job.key
                r+=1
            if deadline is not None:
                # The next head may use part of this group's final commit.
                # It cannot have received any earlier prompt work.
                extra=self._program[jobs[r].key].chunk(end) if r<len(jobs) else 0
                ticks=_old_ticks(c,lag,live,0,k)+c.prefill*(prompt+extra)
                for j in range(i):
                    n=min(jobs[j].limit-1,end-first[j])
                    ticks+=n*c.decode+c.context*(n*(jobs[j].prompt+1-lag)+n*(n-1)//2)
                slack=deadline-self._ticks-ticks-dispatch.overhead_ticks
                if remaining is None or slack<remaining:
                    remaining=slack
                    key=client
            i=r
        if remaining is not None and remaining<0:
            ctl._fail("fixed continuation exceeds a first-output commitment")
        return Headroom(gap,remaining,key)

    def reserve_time(self, dispatch: Dispatch, extra_ticks: int) -> Dispatch:
        """Increase the permitted elapsed time of the pending commit.

        Call before submitting to the worker. Use the returned identity.
        A refused increase leaves the proposal unchanged. A reservation
        survives withdrawal, replanning and checkpoints until the next
        commit or cancellation of the last protected job. It is an upper
        bound, not a timer. Report the full interval from the preceding
        completion when committing. Missing telemetry charges the bound.
        """
        _count("extra_ticks",extra_ticks)
        bound=self.headroom(dispatch).limit
        if bound is not None and extra_ticks>bound:
            raise BudgetShortfall("extra time would consume a protected deadline")
        if extra_ticks:
            self._reserved+=extra_ticks
            dispatch=replace(dispatch,ticks=dispatch.ticks+extra_ticks,
                             overhead_ticks=dispatch.overhead_ticks+extra_ticks)
            self._core._pending=dispatch
        return dispatch

    def discard(self, dispatch: Dispatch):
        """Withdraw only before issue. Preserve any extra cost reservation."""
        self._core.discard(dispatch)

    def commit(self, dispatch: Dispatch, *, scheduled: Mapping[str,int],
               emitted: Iterable[str], finished: Iterable[str],
               preempted: Iterable[str] = (), observed_blocks: int | None = None,
               elapsed_ticks: int | None = None,
               discarded: Mapping[str,int] | None = None):
        """Apply verified observations. Missing elapsed time charges the full bound."""
        self._core.commit(dispatch,scheduled=scheduled,emitted=emitted,
                          finished=finished,preempted=preempted,observed_blocks=observed_blocks,
                          elapsed_ticks=elapsed_ticks,discarded=discarded)
        self._ticks+=dispatch.ticks if elapsed_ticks is None else elapsed_ticks
        self._reserved=0
        self._position=self._next_position
        self._trim=None
        for key in dispatch.first:
            self._program.pop(key)
            self._due.pop(key)
