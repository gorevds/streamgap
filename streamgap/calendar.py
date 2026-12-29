"""Robust first-token planning for an FCFS worker with controllable prompt chunks.

All time quantities are exact integer ticks. A step budget is a hard limit on
steps decoding at least one active stream. It does not constrain an isolated
prompt before its first output. The clock must upper-bound total step cost
including overhead if its promises are to describe elapsed time.
"""
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Sequence

from ._integer import Pages, ceildiv, floor_sum
from .guard import Guard, Stream, Window, UnsafeCohort, _positive
from .batch import Batch


def _count(name, x):
    if type(x) is not int:
        raise TypeError(f"{name} must be an integer")
    if x < 0:
        raise ValueError(f"{name} cannot be negative")


def _smaller(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


@dataclass(frozen=True, slots=True)
class Clock:
    """Upper bound in ticks: fixed + prefill*P + context*K + decode*N."""
    fixed: int = 1
    prefill: int = 0
    context: int = 0
    decode: int = 0

    def __post_init__(self):
        _positive(fixed=self.fixed)
        for k in ("prefill", "context", "decode"):
            _count(k, getattr(self, k))

    def cost(self, prefill_tokens, context_tokens, decoders):
        return (self.fixed + self.prefill * prefill_tokens
                + self.context * context_tokens + self.decode * decoders)


@dataclass(frozen=True, slots=True)
class _Budget:
    """Nonincreasing spare slots min(cap, floor((credit-rate*i)/price))."""
    cap: int
    credit: int = 0
    rate: int = 0
    price: int = 0

    @classmethod
    def make(cls, count, cap, credit, rate, price):
        if not cap or credit is None or not price or credit - rate*(count-1) >= cap*price:
            return cls(cap)
        if not rate:
            return cls(min(cap, credit // price))
        return cls(cap, credit, rate, price)

    def total(self, count):
        if not self.price:
            return self.cap * count
        full = min(count, max(0, 1 + (self.credit - self.cap*self.price)//self.rate))
        return self.cap * full + floor_sum(
            count-full, self.price, -self.rate, self.credit-full*self.rate)

    def positive(self, count):
        if not self.cap:
            return 0
        if not self.price:
            return count
        return min(count, max(0, 1 + (self.credit-self.price)//self.rate))

    def reach(self, amount, count):
        """First positive prefix length reaching amount, count+1 on failure."""
        if amount <= 0:
            return 1
        if not self.cap:
            return count + 1
        if not self.price:
            return min(count+1, ceildiv(amount, self.cap))
        lo, hi = 1, count+1
        while lo < hi:
            mid = (lo+hi)//2
            if self.total(mid) >= amount:
                hi = mid
            else:
                lo = mid+1
        return lo


@dataclass(frozen=True, slots=True)
class _Phase:
    first: int
    last: int
    budget: _Budget
    hold: int
    finish_by: int
    forbidden: tuple[int, int] | None

    @property
    def length(self):
        return self.last-self.first+1


@dataclass(frozen=True, slots=True)
class _Span:
    first: int
    initial: int
    hold: int
    budget: _Budget

    def cumulative(self, step):
        return min(self.hold, self.initial + self.budget.total(step-self.first+1))


@dataclass(frozen=True, slots=True)
class Adjustment:
    """A safe current chunk and its earliest reachable first emission."""
    chunk: int
    earliest: int


@dataclass(frozen=True, slots=True)
class Plan:
    """Feasible first-output windows and the earliest, front-loaded plan.

    The worst elapsed time starts at the snapshot. No younger work is
    included in the certified completion step. An empty set of windows
    means there is no feasible continuation of the specified kind.
    """
    reason: str
    windows: tuple[Window, ...]
    worst_ticks: int | None
    _prompt: int = field(repr=False)
    _prefilled: int = field(repr=False)
    _ends: tuple[int, ...] = field(repr=False)
    _spans: tuple[_Span, ...] = field(repr=False)
    _phases: tuple[_Phase, ...] = field(repr=False)

    @property
    def feasible(self):
        return bool(self.windows)

    @property
    def earliest(self):
        return self.windows[0].first if self.windows else None

    def prefix(self, step: int) -> int:
        """Prompt tokens computed through step, with step 0 the snapshot."""
        _count("step", step)
        if not self.feasible:
            raise ValueError(f"no feasible plan: {self.reason}")
        if step == 0:
            return self._prefilled
        if step >= self.earliest:
            return self._prompt
        return self._spans[bisect_left(self._ends, step)].cumulative(step)

    def chunk(self, step: int = 1) -> int:
        """Prefill tokens scheduled at a one-based step in the earliest plan."""
        _positive(step=step)
        return self.prefix(step) - self.prefix(step-1)

    def adjust(self, step: int, available: int) -> Adjustment | None:
        """Tighten one step before it commits, with all earlier chunks fixed.

        Older jobs must have followed the declared maximum-length path
        through step-1. Recompute the calendar on any observed earlier stop.
        available counts slots for this prompt alone. Return the earliest
        still possible first emission and a maximal safe current chunk, or
        None if even discarding the whole current chunk cannot save service.
        Replan from the next observed boundary after a reduction. Do not
        resume the old suffix. No future increase in capacity is assumed.
        """
        _positive(step=step)
        _count("available",available)
        if not self.feasible or step>self.earliest:
            raise ValueError("adjust an unfinished, feasible plan")
        planned = self.chunk(step)
        if available>=planned:
            return Adjustment(planned,self.earliest)
        prefix = self.prefix(step-1)
        need = self._prompt-prefix-available
        # Find the first horizon with enough remaining work after this step.
        threshold = step
        for phase in self._phases:
            if phase.last<=step:
                continue
            skipped = max(0,step-phase.first+1)
            offset = phase.budget.total(skipped)
            length = phase.length
            if phase is self._phases[-1]:
                # This final constant phase extends forever.
                length += need+1
            rest = phase.budget.total(length)-offset
            if rest>=need:
                threshold = phase.first+phase.budget.reach(offset+need,length)-1
                break
            need -= rest
        else:
            raise ArithmeticError("missing empty-worker tail")
        h = None
        for w in self.windows:
            if w.last is None or w.last>=threshold:
                h = max(w.first,threshold)
                break
        if h is None:
            return None
        # The phase containing h admits all prefixes up to p-1. Earlier
        # whole phases constrain the prefix by their right endpoints.
        cap = self._prompt-1
        for phase in self._phases:
            if phase.last>=h:
                break
            if phase.last>=step:
                cap = min(cap,phase.hold)
        if cap<prefix:
            return None
        return Adjustment(min(available,cap-prefix),h)

    def summary(self):
        return dict(reason=self.reason, earliest=self.earliest,
                    worst_ticks=self.worst_ticks,
                    first_chunk=self.chunk() if self.feasible else None,
                    windows=[[w.first, w.last] for w in self.windows])


def _windows(phases, p, prefilled, *, floor=None):
    """Intersect prefill opportunities with the complement of forbidden starts."""
    # floor counts the initial tokens that must survive every
    # intermediate hold. Missing progress still increases work below.
    if floor is None:
        floor = prefilled
    possible = []
    forbidden = []
    alive, spent, loss = True, 0, 0
    work = p - prefilled
    for phase in phases:
        if phase.forbidden:
            forbidden.append(phase.forbidden)
        if not alive:
            continue
        a, b = phase.first, phase.last
        positive = phase.budget.positive(phase.length)
        upper = min(phase.finish_by, a+positive-1)
        if a <= upper:
            steps = phase.budget.reach(work+loss-spent, upper-a+1)
            if a+steps-1 <= upper:
                possible.append((a+steps-1, upper))
        spent += phase.budget.total(phase.length)
        if phase.hold < floor:
            alive = False
        loss = max(loss, spent - (phase.hold-prefilled))

    # Each forbidden interval cuts a sorted list of disjoint possible ranges.
    forbidden.sort()
    result = []
    i = 0

    def add(a, b):
        if a > b:
            return
        if result and result[-1][1]+1 == a:
            result[-1] = (result[-1][0], b)
        else:
            result.append((a, b))

    for lo, hi in possible:
        while i < len(forbidden):
            a, b = forbidden[i]
            if a > hi:
                break
            if b >= lo:
                add(lo, a-1)
                lo = b+1
            if b > hi:
                break
            i += 1
        add(lo, hi)
    tail = phases[-1].last
    return tuple(Window(a, None if b == tail else b) for a,b in result)


def _schedule(phases, h, p, prefilled):
    # Prior to h, use the largest prefix that still fits at every later
    # prefill step. In a phase the tightest upper bound occurs at its end.
    spans = []
    cap = p-1
    for phase in reversed(phases):
        if phase.first >= h:
            continue
        if phase.last < h:
            cap = min(cap, phase.hold)
        spans.append((phase.first, min(h-1, phase.last), cap, phase.budget))
    ends, records, current = [], [], prefilled
    for a, b, hold, budget in reversed(spans):
        span = _Span(a, current, hold, budget)
        current = span.cumulative(b)
        records.append(span)
        ends.append(b)
    return tuple(ends), tuple(records)


@dataclass(frozen=True, slots=True)
class Pacer:
    """A single-head planner. It requires controllable prefill chunks and pauses.

    gap_ticks optionally bounds each decode step. Per-stream deadlines can
    tighten this limit. A clock without deadlines only converts work into
    ticks. The default counts steps. Use Guard.decide for a greedy engine.
    """
    guard: Guard
    clock: Clock = Clock()
    gap_ticks: int | None = None

    def __post_init__(self):
        if not isinstance(self.guard, Guard) or not isinstance(self.clock, Clock):
            raise TypeError("expected Guard and Clock")
        if self.gap_ticks is not None:
            _positive(gap_ticks=self.gap_ticks)

    def _phases(self, active, deadlines, candidate, deadline, spent, first_credit):
        g, clock = self.guard, self.clock
        p, o, eta = candidate.prompt, candidate.limit, g.lag
        # First-step emitters with no output history cost prompt slots.
        # From the next step onward they are ordinary decoders.
        pending = [s for s in active if not s.emitted]
        work = sum(s.prompt for s in pending)
        if spent is None:
            spent = work
        _count("spent", spent)
        if not len(pending) <= spent <= work:
            raise ValueError("spent must cover the prompts finishing now")
        if len(active)-len(pending)+spent > g.slots or len(active)>g.sequences:
            raise UnsafeCohort("prior work exceeds the slot or sequence budget")
        entries = [(s.limit-s.emitted, s.prompt+s.emitted-eta, i)
                   for i,s in enumerate(active)]
        entries.sort()
        times = [0,1] if pending or (entries and first_credit) else [0]
        for d,_,_ in entries:
            if d != times[-1]:
                times.append(d)
        pages = Pages(g.block, (x for _,x,_ in entries))
        stages = []
        n = context = 0
        due = None
        for k in range(len(times)-1,0,-1):
            a, b = times[k-1]+1, times[k]
            while entries and entries[-1][0] >= b:
                _,x,i = entries.pop()
                n += 1
                context += x
                due = _smaller(due, deadlines[i])
                pages.insert(x)
            left = g.blocks - pages.demand(b)
            if left < 0:
                raise UnsafeCohort(f"old KV demand exceeds capacity at step {b}")
            residual = g.block*left
            start = context+n*(a-1)
            base = clock.cost(0,start,n)
            slope = n*clock.context
            slots = g.slots-n
            old_due = due
            if a == 1 and pending:
                base = clock.cost(spent, context-work+eta*len(pending), n-len(pending))
                slots += len(pending)-spent
                old_due = None
                for i,s in enumerate(active):
                    if s.emitted:
                        old_due = _smaller(old_due, deadlines[i])
            if a==1:
                base -= first_credit
            credit = None if old_due is None else old_due-base
            if credit is not None and credit < slope*(b-a):
                raise UnsafeCohort(f"old decode time exceeds its bound at step {b}")
            seat = n < min(g.slots, g.sequences)
            budget = _Budget.make(b-a+1, slots if seat else 0,
                                  credit, slope, clock.prefill)
            hold = 0
            if n < g.sequences and (not g.reserve_prompt or residual >= p):
                hold = min(p-1, residual)
            finish_by = pages.through(g.blocks-g.charge(p+1-eta)) if seat else 0

            forbidden = None
            if b >= 2 and o >= 2:
                # For a proposed start h, at t>h the new decode has age t-h.
                # Test its last possible age o-1 to locate the first bad t.
                last_fit = pages.through(g.blocks-g.charge(p+o-eta))
                age = residual-p-1+eta
                both = _smaller(due, deadline)
                if both is not None:
                    # At b, older job cost plus a new decoder of age zero.
                    extra = clock.decode+clock.context*(p-eta)
                    margin = both - (base+slope*(b-a)) - extra
                    if slope:
                        last_fit = min(last_fit, b+(margin-clock.context*(o-1))//slope)
                    elif margin < 0:
                        last_fit = 0
                    if clock.context:
                        age = min(age, margin//clock.context)
                    elif margin < 0:
                        age = 0
                if not seat:
                    last_fit, age = 0, 0
                earliest_bad = max(2,a,last_fit+1)
                if earliest_bad <= b:
                    lo = max(1,earliest_bad-o+1)
                    hi = b-max(0,age)-1
                    if lo <= hi:
                        forbidden = lo, hi
            stages.append(_Phase(a,b,budget,hold,finish_by,forbidden))

        stages.reverse()
        # This endpoint covers all finite changes. All later starts work
        # once the empty-worker tail becomes feasible.
        last = times[-1]+ceildiv(p,g.slots)+1
        stages.append(_Phase(times[-1]+1,last,_Budget(g.slots),p-1,last,None))
        return stages, spent

    def plan(self, active: Sequence[Stream], candidate: Stream, *,
             prefilled: int = 0, deadlines: Sequence[int | None] | None = None,
             deadline: int | None = None, spent: int | None = None,
             first_credit: int = 0) -> Plan:
        """All feasible first-output windows against worst-case old lifetimes.

        active lists resident decoders plus earlier accepted prompts completing
        now. Their total prefill slots in this step default to full lengths and
        can be supplied as spent. Only the candidate may be partially computed
        at the snapshot. Its initial progress prefilled must be retained.
        first_credit subtracts known slack from the fixed clock term on
        this first step only. It must leave the fixed term positive.
        """
        g, c = self.guard, self.clock
        _count("first_credit",first_credit)
        if first_credit>=c.fixed:
            raise ValueError("first_credit must be less than clock.fixed")
        _count("prefilled", prefilled)
        if candidate.emitted or prefilled >= candidate.prompt:
            raise ValueError("candidate must still need prefill")
        if deadlines is None:
            deadlines = [None]*len(active)
        if len(deadlines) != len(active):
            raise ValueError("one deadline required per active stream")
        for dt in [*deadlines,deadline]:
            if dt is not None:
                _positive(deadline=dt)
        deadlines = [_smaller(self.gap_ticks, dt) for dt in deadlines]
        deadline = _smaller(self.gap_ticks,deadline)
        if prefilled:
            if any(not s.emitted for s in active):
                raise ValueError("a prior partial cannot follow a new prompt")
            if len(active) >= g.sequences:
                raise UnsafeCohort("no position for the carried prompt")
            held = sum(g.charge(s.prompt+s.emitted-g.lag) for s in active)
            if held+g.charge(candidate.prompt if g.reserve_prompt else prefilled)>g.blocks:
                raise UnsafeCohort("initial partial and decoders do not fit")
        stages, spent = self._phases(active,deadlines,candidate,deadline,spent,first_credit)
        p, o = candidate.prompt,candidate.limit

        def reject(reason):
            return Plan(reason,(),None,p,prefilled,(),(),tuple(stages))

        if g.charge(p+o-g.lag)>g.blocks:
            return reject("individual_memory")
        if o>1 and deadline is not None and c.cost(0,p+o-1-g.lag,1)>deadline:
            return reject("individual_time")
        windows = _windows(stages,p,prefilled)
        if not windows:
            return reject("carried_prefix")
        h = windows[0].first
        ends, spans = _schedule(stages,h,p,prefilled)
        # Every prefix token is processed exactly once. Earlier releases
        # can only decrease the decode contributions at the chosen h.
        ticks = c.fixed*h-first_credit+c.prefill*(spent+p-prefilled)
        for s in active:
            n = min(h,s.limit-s.emitted)
            x = s.prompt+s.emitted-g.lag
            ticks += n*c.decode+c.context*(n*x+n*(n-1)//2)
            if not s.emitted:
                ticks -= c.decode+c.context*x
        return Plan("feasible",windows,ticks,p,prefilled,ends,spans,tuple(stages))

    def batch(self, active: Sequence[Stream], waiting: Sequence[Stream], *,
              prefilled: int = 0, deadlines: Sequence[int | None] | None = None,
              targets: Sequence[int | None] | None = None,
              objective: str = "steps") -> "Batch":
        """Minimize the worst first outputs in FCFS lexicographic order.

        steps packs completion steps. ticks prioritizes the elapsed time of
        each older first token, leaving its final step unshared if prompt work
        has positive cost. Freeze all chunks for the full batch guarantee.
        targets and deadlines are per-stream decode-step bounds in ticks for
        waiting and active jobs respectively. Only the head may carry work.
        """
        from .batch import plan_batch
        return plan_batch(self,active,waiting,prefilled=prefilled,
                          deadlines=deadlines,targets=targets,objective=objective)
