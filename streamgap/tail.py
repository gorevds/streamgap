"""Event-driven replay of FCFS tail eviction with private blocks."""

from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence

from ._integer import Pages, ceildiv
from .calendar import Clock, _count
from .controller import BudgetShortfall
from .guard import Guard, Stream, _positive
from .replay import Arrival, Replay, Service, _reach


@dataclass(frozen=True, slots=True)
class Segment:
    """One scheduling decision, or consecutive decode-only commits.

    IDs are zero-based input indices. step is the first one-based commit.
    scheduled and emitted are per commit. finishers leave on the last.
    ticks covers the segment. blocks counts the last pre-release total.
    budget is the first commit's ceiling only. It can decrease within
    a compressed segment. Use compress=False for per-step ceilings.
    """
    step: int
    count: int
    at: int
    ticks: int
    blocks: int
    budget: int
    scheduled: tuple[tuple[int,int], ...]
    emitted: tuple[int,...]
    finished: tuple[int,...]
    evicted: tuple[int,...]


@dataclass(frozen=True, slots=True)
class Interruption:
    """Exactly one multi-step gap with the snapshot before it began.

    The selected stream is the last index. previous is its earlier
    emission step. No future lengths are included in prefix.
    """
    previous: int
    indices: tuple[int,...]
    prefix: tuple[Stream,...]
    steps: int
    ticks: int
    decode_ticks: int | None


@dataclass(frozen=True, slots=True)
class TailReplay(Replay):
    """Time and work accounting with separate step and tick maxima."""
    slots_used: int
    extra_slots: int
    evictions: int
    interruptions: int
    affected: int
    worst_steps: tuple[int,...]
    single_ticks: tuple[int,...]
    interrupted_ticks: tuple[int,...]

    def summary(self, *, gap_ticks=None, first_ticks=None):
        out = Replay.summary(self, gap_ticks=gap_ticks, first_ticks=first_ticks)
        out.update(slots_used=self.slots_used, extra_slots=self.extra_slots,
                   evictions=self.evictions, interruptions=self.interruptions,
                   affected=self.affected, gap_step_max=max(self.worst_steps,default=0))
        if gap_ticks is not None:
            out["late_single"] = sum(x>gap_ticks for x in self.single_ticks)
            out["late_interrupted"] = sum(x>gap_ticks for x in self.interrupted_ticks)
            out["late_both_types"] = (out["late_single"]+out["late_interrupted"]
                                      - out["gap_misses"])
        return out


def _budget(guard,clock,target,n,context):
    if not n:
        return guard.slots
    available=target-clock.cost(0,context,n)
    if available<0:
        raise BudgetShortfall("decoders alone exceed the mixed step budget")
    if not clock.prefill:
        return guard.slots
    return min(guard.slots,n+available//clock.prefill)


def mixed_budget(guard: Guard, clock: Clock, decode_ticks: int, *,
                 decoders: int, context_tokens: int) -> int:
    """Maximum total scheduled slots when these decoders must emit.

    Give one slot to each decoder first. Remaining slots may be used for
    prompts, including reconstruction. Count every scheduled decoder's
    context under the worker's lag convention. If a decoder is preempted,
    skip new admissions that step or recompute for the actual subset.
    This limits one mixed step and cannot prevent eviction.
    """
    if not isinstance(guard,Guard) or not isinstance(clock,Clock):
        raise TypeError("expected Guard and Clock")
    _positive(decode_ticks=decode_ticks)
    _count("decoders",decoders)
    _count("context_tokens",context_tokens)
    if decoders > min(guard.slots,guard.sequences,guard.blocks):
        raise ValueError("too many decoders for this worker")
    if (context_tokens > guard.blocks*guard.block or context_tokens<decoders*(2-guard.lag)
            or not decoders and context_tokens):
        raise ValueError("inconsistent context total")
    return _budget(guard,clock,decode_ticks,decoders,context_tokens)


def tail_replay(
    arrivals: Sequence[Arrival], guard: Guard, clock: Clock = Clock(), *,
    cached: bool = False, wait_after_eviction: bool = True, compress: bool = True,
    decode_ticks: int | None = None,
    observe: Callable[[Segment], None] | None = None,
    interrupted: Callable[[Interruption], None] | None = None,
) -> TailReplay:
    """Greedy unprotected replay under the private-block convention.

    Only the stopping mechanism sees actual output lengths. Each contract
    gives a total output cap. There is no admission gate. reserve_prompt
    checks whole current input space on admission, including reconstruction.
    wait_after_eviction suppresses the waiting scan after any eviction.
    With cached=True private prompts are restored free after an emission.

    decode_ticks limits prefill during decoder steps. It protects only
    consecutive emissions. A held partial input can receive zero slots.
    The fixed-slot exposure bound does not apply to this adaptive mode.

    Callbacks run synchronously. An observer gets compressed segments unless
    compress=False. interrupted receives one record at each recovery, even
    when a partial reconstruction was itself evicted several times.
    """
    if not isinstance(guard,Guard) or not isinstance(clock,Clock):
        raise TypeError("expected Guard and Clock")
    if any(type(x) is not bool for x in (cached,wait_after_eviction,compress)):
        raise TypeError("worker switches must be booleans")
    if any(x is not None and not callable(x) for x in (observe,interrupted)):
        raise TypeError("observers must be callable")
    g = guard
    if decode_ticks is not None:
        _positive(decode_ticks=decode_ticks)
        if clock.cost(0,g.blocks*g.block,min(g.slots,g.sequences,g.blocks))>decode_ticks:
            raise ValueError("decode_ticks must cover a full decoder pool")
    rows = tuple(arrivals)
    n = len(rows)
    b = g.block
    for i,r in enumerate(rows):
        if not isinstance(r,Arrival):
            raise TypeError("expected Arrival records")
        if i and rows[i-1].at > r.at:
            raise ValueError("arrivals must be sorted")
        if ceildiv(r.prompt+r.limit-g.lag,b)>g.blocks:
            raise ValueError(f"row {i}: individual memory")
    launch = [None]*n
    first = [0]*n
    starts = [0]*n
    recent = [0]*n
    latest = [0]*n
    gaps = [0]*n
    distances = [0]*n
    single = [0]*n
    paused = [0]*n
    counts = [0]*n
    outstanding = {}
    ready = deque()
    live = []
    pos = step = t = busy = peak = intervals = checks = 0
    slots_used = evictions = pauses = 0
    partial = None
    held = 0
    while live or partial is not None or ready or pos<n:
        if not live and partial is None and not ready:
            t = max(t,rows[pos].at)
        while pos<n and rows[pos].at<=t:
            ready.append(pos)
            pos+=1
        intervals+=1
        pages = context = work = 0
        used = []
        out = []
        for i in live:
            before = rows[i].prompt + counts[i] - g.lag
            cost = ceildiv(before+1,b)
            checks+=1
            if pages+cost>g.blocks:
                break
            context+=before
            pages+=cost
            out.append(i)
        decoders = len(out)
        limit = (g.slots if decode_ticks is None else
                 _budget(g,clock,decode_ticks,decoders,context))
        lost = live[decoders:]
        if partial is not None:
            i = partial
            p = rows[i].prompt + counts[i]
            chunk = min(p-held, limit-decoders)
            done = held+chunk==p
            charge = ceildiv(held+chunk+int(done)*(1-g.lag),b)
            checks+=1
            if lost or pages+charge>g.blocks:
                lost.append(i)
                held = 0
                partial = None
            else:
                pages+=charge
                work+=chunk
                if chunk:
                    used.append((i,chunk))
                if done:
                    out.append(i)
                    partial = None
                    held = 0
                else:
                    held+=chunk
        if lost:
            evictions+=len(lost)
            if interrupted is not None and decoders<len(live):
                snapshots = tuple(Stream(rows[j].prompt,rows[j].limit,counts[j]) for j in live)
                for k in range(decoders,len(live)):
                    outstanding[live[k]] = (tuple(live[:k+1]), snapshots[:k+1])
            ready.extendleft(reversed(lost))

        if not (lost and wait_after_eviction):
            while (ready and partial is None and len(out)<g.sequences and
                   work+decoders<limit):
                i = ready[0]
                r = rows[i]
                target = r.prompt+counts[i]
                restored = r.prompt if cached and counts[i] else 0
                chunk = min(target-restored,limit-decoders-work)
                done = restored+chunk==target
                new = restored+chunk + int(done)*(1-g.lag)
                need = ceildiv(max(new,target) if g.reserve_prompt else new,b)
                checks+=1
                if pages+need>g.blocks:
                    break
                ready.popleft()
                if launch[i] is None:
                    launch[i]=t-r.at
                work+=chunk
                used.append((i,chunk))
                pages+=ceildiv(new,b)
                if done:
                    out.append(i)
                else:
                    partial=i
                    held=new

        count=1
        base=clock.cost(work,context,decoders)
        slope=clock.context*decoders
        # With a decreasing prefill budget, a smaller partial chunk
        # can become affordable before any release. Full input fit and
        # computed-token lag rule out that possibility.
        stable = (decode_ticks is None or not ready or limit==decoders
                  or g.reserve_prompt and g.lag==1)
        if compress and not lost and not work and decoders and partial is None and stable:
            # Until the first departure the waiting head cannot improve
            # its slot or memory test. Stop at the first new arrival if
            # it could change an empty waiting queue.
            count=min(rows[i].outputs-counts[i] for i in out)
            if not ready and pos<n:
                count=min(count,_reach(base,slope,rows[pos].at-t))
            if count>1:
                lengths=[rows[i].prompt+counts[i]-g.lag for i in out]
                profile=Pages(b,lengths)
                for x in lengths:
                    profile.insert(x)
                count=min(count,profile.through(g.blocks))
                pages=profile.demand(count)
        if (count<1 or work+decoders<1 or pages>g.blocks or
                len(out)+int(partial is not None)>g.sequences or work+decoders>limit):
            raise ArithmeticError("invalid physical replay step")
        duration=base*count+slope*count*(count-1)//2
        largest=base+slope*(count-1)
        if decode_ticks is not None and decoders and largest>decode_ticks:
            raise ArithmeticError("mixed step exceeds its budget")
        slots_used+=(work+decoders)*count
        peak=max(peak,pages)
        finish=[]
        nxt=[]
        for i in out:
            if not counts[i]:
                first[i]=t+base-rows[i].at
                starts[i]=step+1
            else:
                gap=step+1-latest[i]
                elapsed=t+base-recent[i]
                distances[i]=max(distances[i],gap)
                gaps[i]=max(gaps[i],largest,elapsed)
                if gap==1:
                    single[i]=max(single[i],largest)
                else:
                    paused[i]=max(paused[i],elapsed)
                    pauses+=1
                    if interrupted is not None:
                        indices,prefix=outstanding.pop(i)
                        interrupted(Interruption(latest[i],indices,prefix,gap,elapsed,decode_ticks))
            counts[i]+=count
            recent[i]=t+duration
            latest[i]=step+count
            if counts[i]==rows[i].outputs:
                finish.append(i)
            else:
                nxt.append(i)
        if observe is not None:
            scheduled=tuple((i,1) for i in live[:decoders])+tuple(used)
            observe(Segment(step+1,count,t,duration,pages,limit,scheduled,tuple(out),
                            tuple(finish),tuple(reversed(lost))))
        busy+=duration
        t+=duration
        step+=count
        live=nxt
    if outstanding or any(x is None for x in launch):
        raise ArithmeticError("incomplete replay")
    services=tuple(Service(launch[i],first[i],recent[i]-r.at,gaps[i],starts[i])
                   for i,r in enumerate(rows))
    extra=slots_used-sum(r.prompt+r.outputs-1 for r in rows)
    return TailReplay("tail" if decode_ticks is None else "mixed",step,busy,t,peak,checks,intervals,services,
                      slots_used,extra,evictions,pauses,sum(d>1 for d in distances),
                      tuple(distances),tuple(single),tuple(paused))
