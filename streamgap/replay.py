"""Reproducible, integer-tick, open-loop queue replay for a private KV worker.

No client data or runtime dependency is needed. The scheduler sees arrival
times, prompt lengths and hard caps. Only the stop mechanism sees outputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import Sequence

from .calendar import Clock, Pacer, _count
from .guard import Guard, Stream, _positive


@dataclass(frozen=True, slots=True)
class Arrival:
    at: int
    prompt: int
    limit: int
    outputs: int

    def __post_init__(self):
        _count("at",self.at)
        _positive(prompt=self.prompt,limit=self.limit,outputs=self.outputs)
        if self.outputs>self.limit:
            raise ValueError("actual outputs exceed the declared hard limit")


@dataclass(frozen=True, slots=True)
class Service:
    """Relative delays in ticks, absolute one-based step of first output."""
    start: int
    first: int
    last: int
    worst_gap: int
    first_step: int


@dataclass(frozen=True, slots=True)
class Replay:
    policy: str
    steps: int
    busy_ticks: int
    end_ticks: int
    peak_blocks: int
    checks: int
    intervals: int
    services: tuple[Service,...]

    def summary(self, *, gap_ticks: int | None = None, first_ticks: int | None = None):
        """Nearest-rank quantiles. Gap percentiles exclude single-token jobs."""
        if gap_ticks is not None:
            _positive(gap_ticks=gap_ticks)
        if first_ticks is not None:
            _positive(first_ticks=first_ticks)
        first = sorted(s.first for s in self.services)
        gaps = sorted(s.worst_gap for s in self.services if s.worst_gap)
        n = len(first)

        def pct(values,p):
            return values[(len(values)*p+99)//100-1] if values else None

        out = dict(policy=self.policy,n=n,steps=self.steps,busy_ticks=self.busy_ticks,
                   end_ticks=self.end_ticks,peak_blocks=self.peak_blocks,checks=self.checks,
                   intervals=self.intervals,first_p50=pct(first,50),first_p95=pct(first,95),
                   first_p99=pct(first,99),first_max=pct(first,100),
                   gap_eligible=len(gaps),gap_p99=pct(gaps,99),gap_max=pct(gaps,100))
        if gap_ticks is not None:
            out["gap_misses"] = sum(x>gap_ticks for x in gaps)
        if first_ticks is not None:
            out["first_misses"] = sum(x>first_ticks for x in first)
        if gap_ticks is not None and first_ticks is not None:
            out["met_both"] = sum(s.worst_gap<=gap_ticks and s.first<=first_ticks
                                  for s in self.services)
        return out


def _reach(base, slope, target):
    """First k>=1 with k*base+slope*k*(k-1)/2 >= target, for target>0."""
    if not slope:
        return (target+base-1)//base
    b = 2*base-slope
    k = (isqrt(b*b+8*slope*target)-b)//(2*slope)
    return k+int(k*(2*base+slope*(k-1))<2*target)


def _until_chunk(plan,at):
    """Steps until the next positive chunk, given a zero at step at."""
    retained = plan.prefix(at)
    l,r = at+1,plan.earliest
    while l<r:
        m = (l+r)//2
        if plan.prefix(m)>retained:
            r = m
        else:
            l = m+1
    return l-at


def replay(rows: Sequence[Arrival], guard: Guard, clock: Clock = Clock(), *,
           policy: str = "pace", gap_ticks: int | None = None,
           compress: bool = True) -> Replay:
    """Compare reservation, greedy admission and paced policies.

    reserve protects memory by allocating the full prompt and output cap.
    fixed and adaptive also cap mixed prompt work using respectively the
    full pool and the current decode context. These two comparators require
    a gap budget safe for any decode-only cohort. guard uses exact greedy
    admission. pace and pace_ticks use the calendar, optionally time-limited.

    Input order breaks timestamp ties. Arrival is open-loop. A worker that
    drains jumps to the next arrival. Use Replay.summary for evaluation.
    compress skips pure-decode runs exactly. False is a slower reference.
    """
    if policy not in ("reserve","fixed","adaptive","guard","pace","pace_ticks"):
        raise ValueError("unknown policy")
    paced = policy in ("pace","pace_ticks")
    throttle = policy in ("fixed","adaptive")
    if throttle and gap_ticks is None:
        raise ValueError("fixed and adaptive require gap_ticks")
    if not (paced or throttle) and gap_ticks is not None:
        raise ValueError("this policy has no enforced gap budget")
    if type(compress) is not bool:
        raise TypeError("compress must be boolean")
    g,c = guard,clock
    planner = Pacer(g,c,gap_ticks)
    invariant = c.cost(0,g.blocks*g.block,min(g.slots,g.sequences))
    if throttle and invariant>gap_ticks:
        raise ValueError("deadline too small for the full-pool comparator")
    share = policy!="pace_ticks" or not c.prefill
    n = len(rows)
    for i,r in enumerate(rows):
        if i and rows[i-1].at>r.at:
            raise ValueError("rows must be sorted by arrival")
        if g.charge(r.prompt+r.limit-g.lag)>g.blocks:
            raise ValueError(f"row {i}: individual memory")
        if (gap_ticks is not None and r.limit>1 and
            c.cost(0,r.prompt+r.limit-1-g.lag,1)>gap_ticks):
            raise ValueError(f"row {i}: individual time")
    # Output lengths do not enter any admission or pacing call.
    queue = [Stream(r.prompt,r.limit) for r in rows]
    launch = [0]*n
    first = [0]*n
    last = [0]*n
    gaps = [0]*n
    starts = [0]*n
    live = {}
    t = step = pos = carry = peak = checks = busy = intervals = 0
    cache = None
    while live or pos<n:
        if not live and not carry:
            t = max(t,rows[pos].at)
        intervals += 1
        context = sum(rows[i].prompt+e-g.lag for i,e in live.items())
        base = c.cost(0,context,len(live))
        slope = c.context*len(live)
        allowance = g.slots-len(live)
        if live and throttle and c.prefill:
            overhead = invariant if policy=="fixed" else base
            allowance = min(allowance,(gap_ticks-overhead)//c.prefill)
        count = 1
        # A long run of identical membership ends at the next actual
        # stop, even if a controller would look much farther ahead.
        finish = min((rows[i].outputs-e for i,e in live.items()),default=1)
        if compress and (pos==n or rows[pos].at>t):
            count = finish
            if pos<n:
                count = min(count,_reach(base,slope,rows[pos].at-t))
        before = pos
        used = 0
        cohort = None
        while pos<n and rows[pos].at<=t:
            if used==allowance or len(live)+pos-before==g.sequences:
                if not used and compress:
                    count = finish
                break
            j = queue[pos]
            if paced and cache is not None:
                plan,at = cache
            elif paced or not carry:
                if cohort is None:
                    cohort = [Stream(rows[i].prompt,rows[i].limit,e)
                              for i,e in live.items()]
                    cohort.extend(queue[before:pos])
                checks += 1
                if paced:
                    plan = planner.plan(cohort,j,prefilled=carry,spent=used)
                    if not plan.feasible:
                        raise ArithmeticError(f"lost carried job {pos}: {plan.reason}")
                    at = 1
                elif policy=="reserve" or throttle:
                    blocks = sum(g.charge(s.prompt+s.limit-g.lag) for s in cohort)
                    if blocks+g.charge(j.prompt+j.limit-g.lag)>g.blocks:
                        if not used and compress:
                            count = finish
                        break
                elif not g.decide(cohort,j,spent=used).accepted:
                    if not used and compress:
                        count = min(finish,g.releases(cohort,j)[0].first-1)
                    break
            if paced:
                take = plan.chunk(at)
                if not take and not used and compress:
                    count = min(finish,_until_chunk(plan,at))
                cache = plan,at+count
            else:
                take = min(allowance-used,j.prompt-carry)
            if take and not carry:
                launch[pos] = t-rows[pos].at
            carry += take
            used += take
            if carry<j.prompt:
                break
            if cohort is not None:
                cohort.append(j)
            pos += 1
            cache = None
            carry = 0
            if not share:
                break
        if count<=0 or (not used and not live) or (used and count!=1):
            raise ArithmeticError("invalid replay progress")
        # No request starts or leaves strictly inside a compressed run.
        # Both cost and charge are nondecreasing. Count finishers first.
        largest = base+slope*(count-1)+c.prefill*used
        duration = count*base+slope*count*(count-1)//2+c.prefill*used
        if live and gap_ticks is not None and largest>gap_ticks:
            raise ArithmeticError(f"deadline exceeded at step {step+count}")
        t += duration
        busy += duration
        step += count
        active = {}
        blocks = 0
        positions = len(live)+pos-before+int(bool(carry))
        for i,e in live.items():
            r = rows[i]
            blocks += (r.prompt+e+count-g.lag+g.block-1)//g.block
            gaps[i] = max(gaps[i],largest)
            e += count
            if e==r.outputs:
                last[i] = t-r.at
                if e<r.limit:
                    cache = None
            else:
                active[i] = e
        for i in range(before,pos):
            r = rows[i]
            blocks += g.charge(r.prompt+1-g.lag)
            first[i] = t-r.at
            starts[i] = step
            if r.outputs==1:
                last[i] = first[i]
                if r.limit>1:
                    cache = None
            else:
                active[i] = 1
        if carry:
            blocks += g.charge(rows[pos].prompt if g.reserve_prompt else carry)
        if blocks>g.blocks or positions>g.sequences or used+len(live)>g.slots:
            raise ArithmeticError(f"resource error at step {step}")
        peak = max(peak,blocks)
        live = active
    services = tuple(Service(*values) for values in zip(launch,first,last,gaps,starts))
    return Replay(policy,step,busy,t,peak,checks,intervals,services)
