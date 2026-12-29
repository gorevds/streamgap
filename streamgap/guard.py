"""FCFS admission with private fixed-size KV blocks, before a scheduling step."""
from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence

from ._integer import Pages, affine_through, ceildiv


def _positive(**values):
    for name, value in values.items():
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class Stream:
    """A prompt with a total output limit. emitted=0 for a new prompt."""
    prompt: int
    limit: int
    emitted: int = 0

    def __post_init__(self):
        _positive(prompt=self.prompt, limit=self.limit)
        if type(self.emitted) is not int or not 0 <= self.emitted < self.limit:
            raise ValueError("emitted must be an integer in [0,limit)")


@dataclass(frozen=True, slots=True)
class Window:
    """Inclusive relative commits. last=None denotes an unbounded interval."""
    first: int
    last: int | None

    def contains(self, step: int) -> bool:
        return self.first <= step and (self.last is None or step <= self.last)


class UnsafeCohort(ValueError):
    """The snapshot already fails a protection assumption before admission."""


@dataclass(frozen=True, slots=True)
class Decision:
    accepted: bool
    reason: str
    earliest: int | None = None
    latest: int | None = None
    peak_blocks: int | None = None
    peak_step: int | None = None


@dataclass(frozen=True, slots=True)
class Conflict:
    """One attainable first overload. Entries follow the supplied old order."""
    step: int
    older_lifetimes: tuple[int, ...]
    older_blocks: tuple[int, ...]
    prefilled: int
    first: int
    emitted: int
    candidate_blocks: int
    required_blocks: int
    usable_blocks: int
    shortfall: int


@dataclass(frozen=True, slots=True)
class Guard:
    """A stateless check, with KV capacity in token units.

    lag=0 includes the latest output at commit. lag=1 charges computed
    tokens only. Use lag=1 only if the engine really has that convention.
    Hold the queue lock across checking and submission. No partial prompt
    may be in flight when calling decide or ceiling.
    """
    memory: int
    slots: int
    sequences: int
    block: int = 1
    lag: int = 0
    reserve_prompt: bool = True

    def __post_init__(self):
        _positive(memory=self.memory, slots=self.slots,
                  sequences=self.sequences, block=self.block)
        if type(self.reserve_prompt) is not bool:
            raise TypeError("reserve_prompt must be a boolean")
        if self.block > self.memory:
            raise ValueError("no usable blocks")
        if type(self.lag) is not int or self.lag not in (0, 1):
            raise ValueError("lag must be 0 or 1")

    @property
    def blocks(self):
        return self.memory // self.block

    def charge(self, length: int) -> int:
        _positive(length=length)
        return (length+self.block-1)//self.block

    def _plan(self, active, candidate, spent=None):
        if candidate.emitted:
            raise ValueError("candidate must be a new prompt")
        if len(active) > self.sequences:
            raise ValueError("cohort exceeds sequence cap")
        # A zero count in the cohort means a prompt completing in this step.
        if spent is None:
            free = self.slots - sum(1 if s.emitted else s.prompt for s in active)
        else:
            pending = [s for s in active if not s.emitted]
            if type(spent) is not int or not len(pending)<=spent<=sum(s.prompt for s in pending):
                raise ValueError("spent must cover the prompts finishing now")
            free = self.slots-len(active)+len(pending)-spent
        if free < 0:
            raise ValueError("cohort exceeds step slots")
        if not free or len(active) == self.sequences:
            return None
        p = candidate.prompt
        need = p-free
        earliest = 1 + (max(0, need)+self.slots-1)//self.slots
        latest = 1
        if need > 0:
            # At step t+1 the protected decode load has fallen by the
            # number of streams whose remaining lifetime was exactly t.
            prev = 1
            spare = self.slots-len(active)
            for d in sorted(s.limit-s.emitted for s in active):
                if (d-prev)*spare >= need:
                    break
                need -= (d-prev)*spare
                prev = d
                spare += 1
            latest = prev+(need+spare-1)//spare
        return earliest, latest, free

    def _sweep(self, active, terminal=None):
        """Maximal intervals of constant survival, split after terminal."""
        entries = sorted((s.limit-s.emitted, s.prompt+s.emitted-self.lag)
                         for s in active)
        pages = Pages(self.block, (x for _,x in entries))
        while entries or terminal is not None:
            t = max(entries[-1][0] if entries else 0, terminal or 0)
            if t == terminal:
                terminal = None
            while entries and entries[-1][0] == t:
                pages.insert(entries.pop()[1])
            prev = max(entries[-1][0] if entries else 0, terminal or 0)
            yield prev+1, t, pages

    def _length(self, candidate, free, count, t):
        spare = self.slots-count
        first = 1+ceildiv(max(0,candidate.prompt-free), spare)
        if t < first:
            return candidate.prompt if self.reserve_prompt else free+(t-1)*spare
        return candidate.prompt+min(candidate.limit,t-first+1)-self.lag

    def decide(self, active: Sequence[Stream], candidate: Stream, *,
               spent: int | None = None) -> Decision:
        """Check release now. Steps are one-based relative to this decision.

        active lists protected decoders plus any earlier admissions completing
        their prompt in this same step. No younger work can take their slots.
        spent is the actual total prompt work assigned to first emitters
        this step, defaulting to their full prompt sizes.
        Peak is exact for the specified model over independent early stops.
        reserve_prompt charges the full prompt while partially computed.
        Use False only for a worker charging just the computed prefix.
        """
        plan = self._plan(active, candidate, spent)
        if plan is None:
            return Decision(False, "concurrency")
        lo, hi, free = plan
        last = hi + candidate.limit - 1
        peak, when = -1, 0
        for _, t, pages in self._sweep(active,last):
            blocks = pages.demand(t)
            if t <= last:
                length = self._length(candidate, free, pages.size, t)
                blocks += ceildiv(length, self.block)
            if blocks >= peak:
                peak, when = blocks, t
        fits = peak <= self.blocks
        return Decision(fits, "accept" if fits else "memory", lo, hi, peak, when)

    def ceiling(self, active: Sequence[Stream], prompt: int, limit: int, *,
                spent: int | None = None) -> int:
        """Largest admissible output cap up to limit, zero if none.

        One endpoint sweep and an order statistic, independent of the number
        of bits in limit in the integer-operation model. No request is edited.
        """
        plan = self._plan(active, Stream(prompt,limit), spent)
        if plan is None:
            return 0
        _, hi, free = plan
        cap = limit
        for _, t, pages in self._sweep(active):
            residual = self.block*(self.blocks-pages.demand(t))
            if residual < 0:
                return 0
            spare = self.slots-pages.size
            first = 1+ceildiv(max(0,prompt-free), spare)
            if t < first:
                length = prompt if self.reserve_prompt else free+(t-1)*spare
                if residual < length:
                    return 0
                continue
            available = residual-prompt+self.lag
            if available < t-first+1:
                # The candidate must either finish before t in every run
                # or fit at t even under the fastest conditional progress.
                cap = min(cap, max(t-hi, available))
                if cap < 1:
                    return 0
        # The remaining moving endpoint is hi+y-1, for output cap y.
        # If it moves back to a departure, that endpoint already passed.
        last = hi+cap-1
        bases = (s.prompt+s.emitted-self.lag+hi-1 for s in active
                 if s.limit-s.emitted >= last)
        through = affine_through(self.block, bases, prompt-self.lag, 1, self.blocks)
        return max(0, min(cap, through))

    def conflict(self, active: Sequence[Stream], candidate: Stream, *,
                 spent: int | None = None) -> Conflict | None:
        """Earliest possible block overflow and a realizable stop pattern.

        Return None on a memory-safe release. A concurrency rejection has no
        release trajectory and raises ValueError. An already unsafe older
        cohort may itself account for the conflict.
        """
        plan = self._plan(active, candidate, spent)
        if plan is None:
            raise ValueError("no slot or position for a release")
        _, hi, free = plan
        p,o = candidate.prompt,candidate.limit
        terminal = hi+o-1
        failed = None
        for a,t,pages in self._sweep(active,terminal):
            demand = pages.demand(t)
            if t <= terminal:
                demand += ceildiv(self._length(candidate,free,pages.size,t),self.block)
            if demand > self.blocks:
                failed = a,t,pages.size
        if failed is None:
            return None
        a,end,n = failed
        bases = [s.prompt+s.emitted-self.lag for s in active
                 if s.limit-s.emitted >= end]
        spare = self.slots-n
        fast = 1+ceildiv(max(0,p-free),spare)
        if end > terminal:
            pieces = [(a,end,0,0)]
        else:
            partial = (p,0) if self.reserve_prompt else (free-spare,spare)
            pieces = [(a,min(end,fast-1),*partial),
                      (max(a,fast),min(end,fast+o-1),p+1-self.lag-fast,1),
                      (max(a,fast+o),end,p+o-self.lag,0)]
        for l,r,x,rate in pieces:
            if l > r:
                continue
            if n or rate:
                step = max(l,1+affine_through(self.block,bases,x,rate,self.blocks))
                if step > r:
                    continue
            elif ceildiv(x,self.block) > self.blocks:
                step = l
            else:
                continue
            return self._witness(active,candidate,free,fast,terminal,step,spare)
        raise ArithmeticError("overflow endpoint has no witness")

    def _witness(self, active, candidate, free, fast, terminal, t, spare):
        p,o = candidate.prompt,candidate.limit
        maximum = [s.limit-s.emitted for s in active]
        lives = [d if d >= t or t > terminal else 1 for d in maximum]
        target = t-o+1
        if fast < target and t <= terminal:
            # Remove exactly enough early capacity to leave p-1 tokens
            # computed immediately before the desired first emission.
            extra = free+(target-2)*spare-(p-1)
            for i,d in enumerate(maximum):
                if d < t:
                    extend = min(extra,min(d,target-1)-1)
                    lives[i] += extend
                    extra -= extend
            if extra:
                raise ArithmeticError("missing stop pattern")
        cohort = [Stream(s.prompt,s.emitted+d,s.emitted)
                  for s,d in zip(active,lives)]
        first_work = self.slots-free-sum(1 for s in cohort if s.emitted)
        first = self._plan(cohort,candidate,first_work)[1]
        prefix = min(p,free+(t-1)*self.slots-sum(min(d,t)-1 for d in lives))
        emitted = min(o,max(0,t-first+1))
        if t >= first+o:
            length = 0
        elif t >= first:
            length = p+emitted-self.lag
        else:
            length = p if self.reserve_prompt else prefix
        old = tuple(ceildiv(s.prompt+s.emitted+t-self.lag,self.block)
                    if d>=t else 0 for s,d in zip(active,lives))
        new = ceildiv(length,self.block)
        total = sum(old)+new
        if total <= self.blocks:
            raise ArithmeticError("constructed stop pattern fits")
        return Conflict(t,tuple(lives),old,prefix,first,emitted,new,
                        total,self.blocks,total-self.blocks)

    def batch(self, decoders: Sequence[Stream],
              waiting: Sequence[Stream]) -> list[Decision]:
        """Test the FIFO prefix, stopping at a rejection or an unfinished prompt.

        Returns one decision per tested item in order, including a rejection
        when present. Untested requests must stay queued. If latest > 1 for
        an accepted proposal, do not call again until its first emission.
        """
        active = list(decoders)
        if any(s.emitted == 0 for s in active):
            raise ValueError("batch expects only resident decoders")
        result = []
        for candidate in waiting:
            d = self.decide(active,candidate)
            result.append(d)
            if not d.accepted or d.latest > 1:
                break
            active.append(candidate)
        return result

    def releases(self, active: Sequence[Stream], candidate: Stream) -> tuple[Window, ...]:
        """Safe one-based release steps along the all-maximum waiting path.

        Only resident decoders are accepted. Start the new prompt greedily
        at any listed step. From admission onward all independent early stops
        are covered. Before admission, RECOMPUTE on any unplanned departure
        or change of the cohort, pool or engine. With no change before the
        first window this skips all fruitless step-by-step retries.
        """
        if candidate.emitted or any(not s.emitted for s in active):
            raise ValueError("expected old decoders and an unstarted prompt")
        n = len(active)
        pos = min(self.slots,self.sequences)
        if n>pos:
            raise UnsafeCohort("older cohort exceeds concurrency")
        p,o = candidate.prompt,candidate.limit
        full = self.charge(p+o-self.lag)
        old = sorted(s.limit-s.emitted for s in active)
        z = self.slots-n
        # At a boundary k, avail[j] is the number of prompt slots on
        # step k+1 and totals[j] is the work available through step k.
        starts,avail,totals = [0],[z],[0]
        for t in old:
            if starts[-1]!=t:
                totals.append(totals[-1]+(t-starts[-1])*avail[-1])
                starts.append(t)
                avail.append(avail[-1])
            avail[-1] += 1

        def progress(t):
            if t<=0:
                return 0
            j = bisect_right(starts,t)-1
            return totals[j]+(t-starts[j])*avail[j]

        def after(work):
            if work<0:
                return 0
            j = bisect_right(totals,work)-1
            return starts[j]+1+(work-totals[j])//avail[j]

        def latest(d, spare, due, target):
            # Last k<d with z(k)+(due-1-k)*spare >= target. The left
            # side is nonincreasing. Search only changes of z, then divide.
            lo,hi = -1,bisect_right(starts,d-1)
            while lo+1<hi:
                j = (lo+hi)//2
                if avail[j]+(due-1-starts[j])*spare >= target:
                    lo = j
                else:
                    hi = j
            if lo<0:
                return -1
            return min(starts[lo+1]-1,due-1+(avail[lo]-target)//spare)

        excluded = []
        first = old[0] if n==pos else 0
        for a,d,pages in self._sweep(active):
            residual = self.block*(self.blocks-pages.demand(d))
            if residual<0:
                raise UnsafeCohort(f"old KV demand exceeds capacity at step {d}")
            if d<=first or residual>=p+o-self.lag:
                continue
            spare = self.slots-pages.size
            start = max(a,pages.through(self.blocks-full)+1)
            lower = max(first,after(progress(start-o)-p))
            if residual<p:
                upper = d-1 if self.reserve_prompt else latest(d,spare,d,residual+1)
            else:
                upper = latest(d,spare,d-(residual-p+self.lag),p)
            if lower<=upper:
                excluded.append((lower,upper))
        if full>self.blocks:
            return ()
        result = []
        for lo,hi in sorted(excluded):
            if lo>first:
                result.append(Window(first+1,lo))
            first = max(first,hi+1)
        result.append(Window(first+1,None))
        return tuple(result)
