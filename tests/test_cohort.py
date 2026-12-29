"""Brute-force prompt allocations. The direct simulator does not use calendars."""
from itertools import product
from random import Random
import unittest

from streamgap import Clock,Guard,Pacer,Stream,UnsafeCohort,cohort_promises


def enumerate_plans(pacer,active,waiting,*,prefilled,discard_limit,first_steps,
                    first_ticks,deadlines,targets,frozen=None,actual=None):
    """Use literal FCFS allocations, retaining each partial until completion."""
    g,c=pacer.guard,pacer.clock
    jobs=tuple(active)+tuple(waiting)
    n=len(jobs)
    m=len(active)
    due=tuple(deadlines)+tuple(targets)
    limits=actual if actual is not None else tuple(job.limit for job in jobs)
    held=sum(g.charge(job.prompt+job.emitted-g.lag) for job in active)
    if prefilled:
        held+=g.charge(waiting[0].prompt if g.reserve_prompt else prefilled)
    if held>g.blocks or len(active)+bool(prefilled)>g.sequences:
        return

    def visit(t,before,carry,spent,starts,times,path):
        old=[i for i in range(n) if 0<before[i]<limits[i]]
        head=next((i for i in range(m,n) if not before[i]),n)
        if not old and head==n:
            yield starts,times,path
            return
        if head<n and any(h is not None and h<t for h in first_steps[head-m:]):
            return
        bound=[due[i] for i in old if due[i] is not None]
        if old and pacer.gap_ticks is not None:
            bound.append(pacer.gap_ticks)
        contexts=sum(jobs[i].prompt+before[i]-g.lag for i in old)
        full=sum(g.charge(jobs[i].prompt+before[i]+1-g.lag) for i in old)
        possible=min(g.slots-len(old),sum(s.prompt for s in jobs[head:])-carry)
        for size in (range(possible+1) if frozen is None else (sum(frozen.chunks(t)),)):
            if size>possible:
                continue
            ticks=c.fixed+c.prefill*size+c.decode*len(old)+c.context*contexts
            if bound and ticks>min(bound):
                continue
            pages=full
            out=list(before)
            for i in old:
                out[i]+=1
            rest=carry+size
            stream=head
            pos=len(old)
            chunks=[0]*len(waiting)
            while rest:
                job=jobs[stream]
                pos+=1
                chunks[stream-m]=min(rest,job.prompt)-(carry if stream==head else 0)
                if rest<job.prompt:
                    pages+=g.charge(job.prompt if g.reserve_prompt else rest)
                    break
                out[stream]=1
                pages+=g.charge(job.prompt+1-g.lag)
                rest-=job.prompt
                stream+=1
            if frozen is not None:
                assert frozen.chunks(t)==tuple(chunks)
            if pages>g.blocks or pos>g.sequences:
                continue
            if any(k is not None and k<spent+ticks for k in first_ticks[head-m:stream-m]):
                continue
            cnt=stream-head
            yield from visit(t+1,out,rest,spent+ticks,starts+(t,)*cnt,times+(spent+ticks,)*cnt,
                             path+(size,) if stream<n or head<n else path)

    loss=prefilled if discard_limit is None else min(discard_limit,prefilled)
    for drop in (range(loss+1) if frozen is None else (frozen.initial_drop,)):
        assert drop<=loss
        yield from visit(1,[s.emitted for s in jobs],prefilled-drop,0,(),(),(prefilled-drop,))


def sample(rng):
    a=rng.randrange(3)
    q=rng.randint(1,3)
    h=rng.randint(1,5)
    active=[Stream(rng.randint(1,5),e+rng.randint(1,6),e) for e in rng.choices((1,2),k=a)]
    waiting=[Stream(rng.randint(1,5),n) for n in sorted(rng.randint(h,h+2) for _ in range(q))]
    g=Guard(rng.randint(8,50),rng.randint(1,5),rng.randint(1,5),rng.randint(1,6),
            rng.randrange(2),rng.choice((True,False)))
    c=Clock(rng.randint(1,4),rng.randint(0,6),rng.randint(0,3),rng.randint(0,4))
    def due():
        return rng.choice((None,None,rng.randint(6,70)))
    d=[due() for _ in active]
    target=[due() for _ in waiting]
    steps=[rng.choice((h,h,rng.randint(1,h))) for _ in waiting]
    times=[rng.choice((None,rng.randint(1,190),rng.randint(20,300))) for _ in waiting]
    carry=rng.randrange(waiting[0].prompt)
    return dict(pacer=Pacer(g,c,due()),active=active,waiting=waiting,prefilled=carry,
                discard_limit=rng.choice((0,1,2,None)),first_steps=steps,
                first_ticks=times,deadlines=d,targets=target)


def case(rng,stop=False):
    a=sample(rng)
    try:
        late=cohort_promises(**a)
    except UnsafeCohort:
        assert not list(enumerate_plans(**a))
        return "unsafe",0,0,0,0
    early=cohort_promises(**a,earliest=True)
    records=list(enumerate_plans(**a))
    assert late.feasible is bool(records) and early.feasible is late.feasible,(a,early,late,records[:1])
    if not records:
        return "infeasible",0,0,0,late.rounds
    greatest=tuple(map(max,zip(*(r[0] for r in records))))
    least=min(r[0] for r in records)
    assert late.first==greatest==late.latest==early.latest and early.first==least,(a,early,late)
    count=0
    for plan in (late,early):
        direct=list(enumerate_plans(**a,frozen=plan))
        assert len(direct)==1,(a,plan)
        assert direct[0][0]==plan.first
        ticks=tuple(x.worst_ticks for x in plan.jobs)
        assert direct[0][1]==ticks
        for job in plan.jobs:
            for t in range(1,job.first+1):
                assert job.next_work(t)==next(k for k in range(t,job.first+1) if job.chunk(k))
        if stop:
            jobs=a["active"]+a["waiting"]
            paths=product(*(range(s.emitted+1,s.limit+1) for s in jobs))
            for actual in paths:
                seen=list(enumerate_plans(**a,frozen=plan,actual=actual))
                assert len(seen)==1 and seen[0][0]==plan.first
                assert all(x<=y for x,y in zip(seen[0][1],ticks))
                count+=1
    return "feasible",len(records),count,late.initial_drop,late.rounds


class CohortTests(unittest.TestCase):
    def test_compare(self):
        r=Random(3112)
        for i in range(320):
            case(r,i<25)

    def test_domain_and_effort(self):
        p=Pacer(Guard(100,5,5))
        q=[Stream(4,4),Stream(2,5)]
        for extra,reason in ((dict(max_horizon=1),"horizon_limit"),(dict(max_rounds=0),"round_limit")):
            plan=cohort_promises(p,(),q,first_steps=(None,4),**extra)
            self.assertIsNone(plan.feasible)
            self.assertEqual(plan.reason,reason)
            with self.assertRaises(ValueError):
                plan.chunks()
        self.assertEqual(cohort_promises(p,(),q[::-1],first_steps=(None,4)).reason,"unordered_limits")
        self.assertEqual(cohort_promises(p,(),q).reason,"late_horizon")
        self.assertEqual(cohort_promises(p,(),q,first_steps=(None,5)).reason,"late_horizon")
        self.assertTrue(cohort_promises(p,(),q,first_ticks=(None,4)).feasible)
        self.assertTrue(cohort_promises(p,(),()).feasible)

    def test_boundaries(self):
        p=Pacer(Guard(100,5,5))
        q=[Stream(4,4),Stream(2,5)]
        for kw in (dict(first_steps=[1]),dict(prefilled=4),dict(max_rounds=-1)):
            with self.assertRaises(ValueError):
                cohort_promises(p,(),q,**kw)
        for kw in (dict(max_horizon=True),dict(first_ticks=(False,5)),dict(earliest=1)):
            with self.assertRaises(TypeError):
                cohort_promises(p,(),q,**kw)

    def test_large_numbers(self):
        m=10**30
        p=Pacer(Guard(m*10,m,10,16,1),Clock(m,1,3,7))
        q=[Stream(m,2*m),Stream(m,3*m)]
        late=cohort_promises(p,(),q,first_steps=(None,12))
        self.assertTrue(late.feasible)
        self.assertEqual(late.first,(11,12))
        self.assertEqual(late.chunks(11),(m-1,1))
        self.assertEqual(late.chunks(12),(0,m-1))
