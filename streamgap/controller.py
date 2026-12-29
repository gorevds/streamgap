"""One scheduling boundary at a time. The caller owns the worker lock."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Iterable, Mapping

from .calendar import Pacer, UnsafeCohort, _count, _smaller
from .guard import Stream, _positive
from .preview import preview


@dataclass(frozen=True, slots=True)
class Request:
    """A stable worker ID, prompt size, hard output cap and optional gap budget."""
    key: str
    prompt: int
    limit: int
    deadline: int | None = None

    def __post_init__(self):
        if type(self.key) is not str or not self.key:
            raise ValueError("key must be a nonempty string")
        _positive(prompt=self.prompt,limit=self.limit)
        if self.deadline is not None:
            _positive(deadline=self.deadline)

    def stream(self, emitted: int = 0):
        return Stream(self.prompt,self.limit,emitted)


class Unserviceable(ValueError):
    """The request cannot run even on an empty worker under these settings."""

    def __init__(self, request: Request, reason: str):
        self.request = request
        self.reason = reason
        super().__init__(f"{request.key}: {reason}")


class BudgetShortfall(RuntimeError):
    """No certified completion with this reduced step budget."""


class Drift(RuntimeError):
    """Observed execution no longer matches the certificate. Stop submission."""


@dataclass(frozen=True, slots=True)
class Dispatch:
    """Immutable proposed commit, valid only for its issuing controller.

    Submit only 'launch' requests to the engine. Existing unfinished
    prefills stay resident. Set the step token budget to 'token_budget'.
    Before execution, apply trim (key, tokens) to the unfinished prefix
    if present. A full trim releases that request. It will next appear
    in launch with the same logical key. Use fresh physical IDs as needed.
    Each decoder must get exactly one slot. Each listed prompt must get
    exactly its assigned chunk. The 'first' prompts must emit at this commit.
    """
    step: int
    decoders: tuple[str, ...]
    launch: tuple[str, ...]
    chunks: tuple[tuple[str,int], ...]
    first: tuple[str, ...]
    token_budget: int
    blocks: int
    minimum_blocks: int
    ticks: int
    gap_limit: int | None
    context: int
    overhead_ticks: int = 0
    provisional: bool = False
    trim: tuple[str,int] | None = None

    @property
    def scheduled(self) -> dict[str,int]:
        return {key:1 for key in self.decoders} | dict(self.chunks)

    @property
    def emissions(self) -> tuple[str,...]:
        return self.decoders+self.first


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Logical state at a boundary. The actual engine must match on restore."""
    step: int
    active: tuple[tuple[Request,int], ...]
    queue: tuple[Request, ...]
    prefilled: int
    discard_limit: int | None = 0
    discarded: int = 0
    share_extra: bool = True


class Controller:
    """Mutable rolling FCFS control for a worker with controllable prompt chunks.

    Hold the worker lock from prepare through commit. The controller never
    changes a limit or predicts a stop. A premature EOS invalidates the
    cached head schedule so the next decision can reclaim the freed space.
    Use Pacer.batch for a frozen whole-queue commitment. Rolling control
    certifies active gaps, not announced completion times for younger jobs.

    discard_limit controls optional reclamation of a single unfinished
    prompt. Zero retains all work. None allows unbounded recomputation.
    Nonzero limits require the steps objective and an engine that can
    remove the exact suffix requested. With full prompt reservation only
    whole-prefix removal is required. Report any such operation to commit
    using discarded={key: count}, never as an ordinary decoder eviction.
    share_extra=False suppresses additional risk on a shared completion.

    With overhead_bound>0, plan for this extra cost on every future step.
    prepare() returns a PROVISIONAL dispatch. Call tighten() with an upper
    bound on the actual current extra work before submitting it. Within the
    reserved bound some safe adjustment always exists. If the upper budget
    cannot be established, use the full overhead_bound.
    """

    def __init__(self, pacer: Pacer, *, objective: str = "steps",
                 overhead_bound: int = 0, discard_limit: int | None = 0,
                 share_extra: bool = True):
        if not isinstance(pacer,Pacer):
            raise TypeError("expected Pacer")
        if objective not in ("steps","ticks"):
            raise ValueError("objective must be steps or ticks")
        _count("overhead_bound",overhead_bound)
        if discard_limit is not None:
            _count("discard_limit",discard_limit)
        if discard_limit!=0 and objective!="steps":
            raise ValueError("disposable work requires the steps objective")
        if type(share_extra) is not bool:
            raise TypeError("share_extra must be boolean")
        self._allowance = discard_limit
        self._lost = 0
        self._share_extra = share_extra
        self._pacer = pacer
        self._reserve = overhead_bound
        self._planner = (replace(pacer,clock=replace(pacer.clock,
                         fixed=pacer.clock.fixed+overhead_bound))
                         if overhead_bound else pacer)
        self._objective = objective
        self._jobs: dict[str, Request] = {}
        self._live: dict[str, int] = {}
        self._queue: deque[Request] = deque()
        self._prefilled = self._step = 0
        self._fault = None
        self._pending = self._cache = self._next_cache = None
        self._checks = self._hits = 0
        self._issued_plans = []

    def __len__(self):
        return len(self._jobs)

    @property
    def step(self):
        return self._step

    @property
    def queued(self):
        return len(self._queue)

    @property
    def resident(self):
        return len(self._live)+int(bool(self._prefilled))

    @property
    def fault(self):
        return self._fault

    @property
    def plans(self):
        """Number of head calendar computations, including discarded proposals."""
        return self._checks

    @property
    def cache_hits(self):
        return self._hits

    def _boundary(self):
        if self._fault is not None:
            raise Drift(self._fault)
        if self._pending is not None:
            raise RuntimeError("an issued dispatch is still pending")

    def snapshot(self):
        self._boundary()
        live = tuple((self._jobs[key],e) for key,e in self._live.items())
        return Snapshot(self._step,live,tuple(self._queue),self._prefilled,
                        self._allowance,self._lost,self._share_extra)

    @classmethod
    def restore(cls, pacer: Pacer, state: Snapshot, *, objective: str = "steps",
                overhead_bound: int = 0):
        """Revalidate a snapshot against a matching engine, without a stale plan."""
        ctl = cls(pacer,objective=objective,overhead_bound=overhead_bound,
                  discard_limit=state.discard_limit,share_extra=state.share_extra)
        _count("discarded",state.discarded)
        if state.discarded and not state.queue:
            raise ValueError("a discard counter requires a queued request")
        if state.discard_limit is not None and state.discarded>state.discard_limit:
            raise ValueError("discard counter exceeds allowance")
        ctl._lost = state.discarded
        _count("step",state.step)
        _count("prefilled",state.prefilled)
        for job,e in state.active:
            _positive(emitted=e)
            job.stream(e)
            if job.key in ctl._jobs:
                raise ValueError("duplicate key")
            ctl._jobs[job.key] = job
            ctl._live[job.key] = e
        for request in state.queue:
            ctl.enqueue(request)
        if not ctl._queue and state.prefilled:
            raise ValueError("carried prefix requires a head request")
        ctl._prefilled = state.prefilled
        ctl._step = state.step
        live = [job.stream(e) for job,e in state.active]
        due = [job.deadline for job,e in state.active]
        if ctl._queue:
            head = ctl._queue[0]
            if ctl._allowance==0:
                plan = ctl._planner.plan(live,head.stream(),prefilled=state.prefilled,
                                         deadlines=due,deadline=head.deadline)
                if plan.feasible:
                    ctl._cache = head.key,plan,1
            else:
                plan = preview(ctl._planner,live,head.stream(),prefilled=state.prefilled,
                               deadlines=due,deadline=head.deadline,
                               discard_limit=ctl._left(False))
            if not plan.feasible:
                raise UnsafeCohort(plan.reason)
        else:
            ctl._planner.batch(live,[],deadlines=due)
        return ctl

    def enqueue(self, request: Request):
        """Reject an impossible request before insertion. No implicit bypass."""
        self._boundary()
        if not isinstance(request,Request):
            raise TypeError("expected Request")
        if request.key in self._jobs:
            raise ValueError("duplicate key")
        g,c = self._planner.guard,self._planner.clock
        if g.charge(request.prompt+request.limit-g.lag)>g.blocks:
            raise Unserviceable(request,"individual_memory")
        bound = _smaller(self._pacer.gap_ticks,request.deadline)
        if request.limit>1 and bound is not None:
            if c.cost(0,request.prompt+request.limit-1-g.lag,1)>bound:
                raise Unserviceable(request,"individual_time")
        self._jobs[request.key] = request
        self._queue.append(request)

    def cancel(self, key: str):
        """Remove a job at a boundary, after the engine has released its KV."""
        self._boundary()
        job = self._jobs[key]
        if key in self._live:
            del self._live[key]
            self._cache = None
        else:
            if self._queue[0].key==key:
                self._prefilled = self._lost = 0
                self._cache = None
            self._queue.remove(job)
        del self._jobs[key]

    def _fail(self, message):
        self._fault = f"step {self._step+1}: {message}"
        raise Drift(self._fault)

    def _left(self,shared):
        if shared and not self._share_extra:
            return 0
        if self._allowance is None:
            return None
        return self._allowance-(0 if shared else self._lost)

    def prepare(self) -> Dispatch | None:
        """Plan one commit. Repeated calls return the same pending dispatch."""
        if self._fault is not None:
            raise Drift(self._fault)
        if self._pending is not None:
            return self._pending
        if not self._jobs:
            return None
        return self._compose(self._reserve)

    def _compose(self,credit):
        p = self._pacer
        g,c = p.guard,p.clock
        trim = None
        flexible = self._allowance!=0
        live = self._live
        decoders = tuple(live)
        limit = p.gap_ticks if live else None
        context = blocks = 0
        for key,e in live.items():
            r = self._jobs[key]
            limit = _smaller(limit,r.deadline)
            x = r.prompt+e-g.lag
            context += x
            blocks += (x+g.block)//g.block
        first,launch,chunks = [],[],[]
        self._issued_plans = []
        used = 0
        bounds = cohort = None
        minimum = blocks
        self._next_cache = None
        for i,job in enumerate(self._queue):
            carry = self._prefilled if not i else 0
            if (not carry and
                (len(live)+used==g.slots or len(live)+len(first)==g.sequences)):
                break
            if (not flexible and not i and not self._reserve and self._cache is not None
                    and self._cache[0]==job.key):
                _,plan,at = self._cache
                self._hits += 1
            else:
                if cohort is None:
                    cohort = [self._jobs[k].stream(e) for k,e in live.items()]
                    bounds = [self._jobs[k].deadline for k in live]
                    for name in first:
                        cohort.append(self._jobs[name].stream())
                        bounds.append(self._jobs[name].deadline)
                self._checks += 1
                if flexible:
                    plan = preview(self._planner,cohort,job.stream(),prefilled=carry,
                                   spent=used,deadlines=bounds,deadline=job.deadline,
                                   first_credit=credit,discard_limit=self._left(bool(i)))
                else:
                    plan = self._planner.plan(
                        cohort,job.stream(),prefilled=carry,spent=used,
                        deadlines=bounds,deadline=job.deadline,first_credit=credit)
                if not plan.feasible:
                    self._fail(f"lost feasible continuation for {job.key}: {plan.reason}")
                at = 1
            if flexible:
                if plan.action.drop:
                    trim = job.key,plan.action.drop
                    carry -= plan.action.drop
                take = plan.action.chunk
            else:
                if plan.prefix(at-1)!=carry:
                    self._fail("retained prefix changed")
                take = plan.chunk(at)
            if take:
                if not carry:
                    launch.append(job.key)
                used += take
                chunks.append((job.key,take))
                self._issued_plans.append((plan,at))
            prefix = carry+take
            if prefix < job.prompt:
                if not flexible:
                    self._next_cache = job.key,plan,at+1
                if prefix:
                    minimum += g.charge(prefix)
                    blocks += g.charge(job.prompt if g.reserve_prompt else prefix)
                break
            extra = g.charge(job.prompt+1-g.lag)
            minimum += extra
            blocks += extra
            first.append(job.key)
            if self._objective=="ticks" and c.prefill:
                break
            if cohort is not None:
                cohort.append(job.stream())
                bounds.append(job.deadline)
        ticks = c.cost(used,context,len(live))
        total = len(live)+used
        if (not total or total>g.slots or blocks>g.blocks or
            self.resident+len(launch)>g.sequences or
            (limit is not None and ticks>limit)):
            self._fail("planned commit falls outside the resource envelope")
        self._pending = Dispatch(self._step+1,decoders,tuple(launch),tuple(chunks),
                                 tuple(first),total,blocks,minimum,ticks,limit,context,
                                 provisional=bool(self._reserve),trim=trim)
        return self._pending

    def tighten(self, dispatch: Dispatch, *, overhead_ticks: int) -> Dispatch:
        """Account once for extra work on this commit, before any submission.

        overhead_ticks is an upper allowance *outside* the configured Clock,
        for example already elapsed scheduling work plus remaining overhead.
        Leave all decodes untouched. Reduce only the trailing prompt work.
        BudgetShortfall leaves the old proposal pending but does not permit
        running it within the tighter budget. The caller must handle the
        failed guarantee explicitly. No worker state is mutated here.
        """
        _count("overhead_ticks",overhead_ticks)
        if self._fault is not None:
            raise Drift(self._fault)
        if self._pending is None or dispatch is not self._pending:
            raise ValueError("dispatch is not pending here")
        if dispatch.overhead_ticks or (self._reserve and not dispatch.provisional):
            raise ValueError("overhead was already set for this step")
        if not overhead_ticks and not dispatch.provisional:
            return dispatch
        c = self._pacer.clock
        g = self._pacer.guard
        limit = dispatch.gap_limit
        if limit is None or dispatch.ticks+overhead_ticks<=limit:
            self._pending = replace(dispatch,ticks=dispatch.ticks+overhead_ticks,
                                    overhead_ticks=overhead_ticks,provisional=False)
            return self._pending
        base = c.cost(0,dispatch.context,len(dispatch.decoders))+overhead_ticks
        if base>limit or not c.prefill:
            raise BudgetShortfall("decoders alone exceed the remaining time")
        if self._allowance!=0:
            if overhead_ticks>self._reserve:
                raise BudgetShortfall("extra cost exceeds the reserved planning bound")
            # With a disposable prefix the tighter step can require a
            # different release. Recompute before any engine-side action.
            revised = self._compose(self._reserve-overhead_ticks)
            if revised.ticks+overhead_ticks>limit:
                self._fail("recomputed step exceeds its budget")
            self._pending = replace(revised,ticks=revised.ticks+overhead_ticks,
                                    overhead_ticks=overhead_ticks,provisional=False)
            return self._pending
        remaining = (limit-base)//c.prefill
        chunks = []
        first = []
        launch = []
        for i,(key,tokens) in enumerate(dispatch.chunks):
            carry = self._prefilled if not i else 0
            if tokens>remaining:
                plan,at = self._issued_plans[i]
                adjusted = plan.adjust(at,remaining)
                if adjusted is None:
                    raise BudgetShortfall("no continuation with this retained prefix")
                if adjusted.chunk:
                    chunks.append((key,adjusted.chunk))
                    if not carry:
                        launch.append(key)
                break
            chunks.append((key,tokens))
            if not carry:
                launch.append(key)
            if tokens+carry==self._jobs[key].prompt:
                first.append(key)
            remaining -= tokens
        # Reconstruct the physical projection for the shortened commit.
        blocks = sum(g.charge(self._jobs[key].prompt+e+1-g.lag)
                     for key,e in self._live.items())
        blocks += sum(g.charge(self._jobs[key].prompt+1-g.lag) for key in first)
        minimum = blocks
        prefix = 0 if first else self._prefilled
        if len(chunks)>len(first):
            prefix += chunks[-1][1]
        if prefix:
            job = self._queue[len(first)]
            blocks += g.charge(job.prompt if g.reserve_prompt else prefix)
            minimum += g.charge(prefix)
        used = sum(n for k,n in chunks)
        new = replace(dispatch,launch=tuple(launch),chunks=tuple(chunks),
                      first=tuple(first),token_budget=len(dispatch.decoders)+used,
                      blocks=blocks,minimum_blocks=minimum,
                      ticks=base+c.prefill*used,overhead_ticks=overhead_ticks,provisional=False)
        if new.ticks>limit or new.blocks>dispatch.blocks:
            self._fail("invalid reduced commit")
        self._next_cache = None
        self._pending = new
        return new

    def discard(self, dispatch: Dispatch):
        """Withdraw only before any engine-side scheduling or submission."""
        if self._fault is not None:
            raise Drift(self._fault)
        if self._pending is None or dispatch is not self._pending:
            raise ValueError("dispatch is not pending here")
        self._pending = self._next_cache = None
        self._issued_plans = []

    def commit(self, dispatch: Dispatch, *, scheduled: Mapping[str,int],
               emitted: Iterable[str], finished: Iterable[str],
               preempted: Iterable[str] = (), observed_blocks: int | None = None,
               elapsed_ticks: int | None = None,
               discarded: Mapping[str,int] | None = None):
        """Reconcile actual engine results or latch a drift fault.

        Report ALL scheduled tokens, emissions, terminations and evictions.
        Optional observed blocks are sampled before release on the private
        pool. Optional elapsed ticks must include the complete step.
        discarded must match the requested pre-step suffix removal exactly.
        """
        if self._fault is not None:
            raise Drift(self._fault)
        if self._pending is None or dispatch is not self._pending:
            raise ValueError("dispatch is not pending here")
        if dispatch.provisional:
            self._fail("overhead was not finalized before the worker commit")
        # Once execution may have occurred, malformed telemetry is a
        # drift fault. Never reissue this proposal on a parse failure.
        def counts(report):
            if not isinstance(report,Mapping):
                raise TypeError("expected token counts by request")
            data=dict(report)
            if any(type(k) is not str or not k or type(v) is not int or v<1
                   for k,v in data.items()):
                raise ValueError("invalid reported token counts")
            return data

        def ids(report):
            if isinstance(report,(str,bytes,Mapping)):
                raise TypeError("expected a collection of request IDs")
            result=tuple(report)
            if any(type(k) is not str or not k for k in result):
                raise ValueError("invalid reported ID")
            return result

        try:
            removed = {} if discarded is None else counts(discarded)
            evictions = ids(preempted)
            tokens = counts(scheduled)
            actual,done = ids(emitted),ids(finished)
        except Exception as exc:
            self._fail(f"invalid worker observation ({type(exc).__name__})")
        expected = {} if dispatch.trim is None else dict((dispatch.trim,))
        if removed!=expected:
            self._fail("discarded prefix differs from dispatch")
        if evictions:
            self._fail("worker reported preemption")
        if tokens!=dispatch.scheduled:
            self._fail("scheduled tokens differ from requested chunks")
        if len(actual)!=len(dispatch.emissions) or set(actual)!=set(dispatch.emissions):
            self._fail("emissions differ from plan")
        ended = set(done)
        if len(done)!=len(ended) or not ended.issubset(actual):
            self._fail("invalid termination set")
        if observed_blocks is not None:
            if (type(observed_blocks) is not int or
                not dispatch.minimum_blocks<=observed_blocks<=dispatch.blocks):
                self._fail("observed KV charge outside projected range")
        if elapsed_ticks is not None:
            if type(elapsed_ticks) is not int or not 0<=elapsed_ticks<=dispatch.ticks:
                self._fail("observed time exceeds the declared clock envelope")
        early = False
        for name in actual:
            at_cap = self._live.get(name,0)+1==self._jobs[name].limit
            if at_cap and name not in ended:
                self._fail("worker did not stop at the output limit")
            if not at_cap and name in ended:
                early = True
        if dispatch.trim:
            count = dispatch.trim[1]
            self._prefilled -= count
            self._lost += count
        for name,n in dispatch.chunks:
            self._prefilled += n
            if self._prefilled == self._jobs[name].prompt:
                self._queue.popleft()
                self._prefilled = self._lost = 0
        for name in dispatch.emissions:
            if name in ended:
                self._live.pop(name,None)
                del self._jobs[name]
            else:
                self._live[name] = self._live.get(name,0)+1
        self._step += 1
        self._cache = None if early or self._reserve else self._next_cache
        self._pending = self._next_cache = None
        self._issued_plans = []
