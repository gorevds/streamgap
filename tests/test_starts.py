"""Enumerate independent schedules with every coordinate bounded."""
from itertools import combinations_with_replacement,product
from random import Random
import unittest

from streamgap import Clock,Guard,Pacer,Stream,UnsafeCohort,ordered_starts
from test_batch import generate
from test_promises import solve


def direct(pacer,active,waiting,deadlines,targets,steps,lifetimes=None):
    """Check a concrete unit schedule on each commit, including idle steps."""
    g,c=pacer.guard,pacer.clock
    jobs=tuple(active)+tuple(waiting)
    due=tuple(deadlines)+tuple(targets)
    starts=tuple(1-s.emitted for s in active)+steps
    if lifetimes is None:
        lifetimes=tuple(s.limit for s in jobs)
    end=max((h+o-1 for h,o in zip(starts,lifetimes)),default=0)
    elapsed=0
    times=[]
    for t in range(1,end+1):
        count=pages=contexts=new=0
        bounds=[]
        for i,s in enumerate(jobs):
            age=t-starts[i]
            if 0<=age<lifetimes[i]:
                count+=1
                pages+=(s.prompt+age+1-g.lag+g.block-1)//g.block
                if age:
                    contexts+=s.prompt+age-g.lag
                    bounds.extend(x for x in (due[i],pacer.gap_ticks) if x is not None)
                else:
                    new+=1
        if count>min(g.slots,g.sequences) or pages>g.blocks:
            return None
        ticks=c.fixed+c.prefill*new+c.decode*(count-new)+c.context*contexts
        if bounds and ticks>min(bounds):
            return None
        elapsed+=ticks
        times.extend([elapsed]*new)
    return tuple(times)


def compare_ordered(rng,early=False):
    p,live,input_jobs,_,d,t=generate(rng)
    waiting=[Stream(1,o) for o in sorted(x.limit for x in input_jobs)]
    g,c=p.guard,p.clock
    p=Pacer(g,Clock(c.fixed,min(c.prefill,c.decode+c.context*(2-g.lag)),
                    c.context,c.decode),p.gap_ticks)
    h=rng.randint(1,7)
    due=[rng.choice((h,h,rng.randint(1,h))) for _ in waiting]
    args=(p,live,waiting,d,t)
    try:
        result=ordered_starts(p,live,waiting,last_step=h,first_steps=due,
                              deadlines=d,targets=t)
    except UnsafeCohort:
        assert direct(p,live,(),d,(),()) is None
        return "unsafe",0,0,0
    schedules={}
    for steps in combinations_with_replacement(range(1,h+1),len(waiting)):
        if any(s>u for s,u in zip(steps,due)):
            continue
        ticks=direct(*args,steps)
        if ticks is not None:
            schedules[steps]=ticks
    assert result.feasible is bool(schedules),(args,due,result,schedules)
    if not schedules:
        return "infeasible",0,0,0
    assert result.first==min(schedules) and result.worst_ticks==schedules[result.first]
    assert result.latest==tuple(map(max,zip(*schedules))) and result.latest in schedules
    split=0
    for i,windows in enumerate(result.windows):
        valid={s[i] for s in schedules if s[:i]==result.first[:i]}
        actual={k for w in windows for k in range(w.first,w.last+1)}
        assert valid==actual,(args,due,result,schedules)
        split+=int(len(windows)>1)
    replays=0
    if early:
        for limits in product(*(range(s.emitted+1,s.limit+1) for s in live+waiting)):
            seen=direct(*args,result.first,limits)
            assert seen is not None and all(x<=y for x,y in zip(seen,result.worst_ticks))
            replays+=1
    return "feasible",len(schedules),split,replays


def compare_general(rng):
    p,active,waiting,carry,d,t=generate(rng)
    h=rng.randint(1,8)
    steps=[rng.choice((h,rng.randint(1,h))) for _ in waiting]
    labels=[None]*len(waiting)
    expected=solve(p,active,waiting,carry,d,t,steps,labels,carry)
    try:
        r=ordered_starts(p,active,waiting,last_step=h,first_steps=steps,
                         deadlines=d,targets=t,prefilled=carry)
    except UnsafeCohort:
        assert expected is None
        return "unsafe"
    if expected is not None:
        assert r.feasible is not False and all(i<=j for i,j in zip(expected[0],r.latest))
    if r.feasible:
        assert expected==(r.first,r.worst_ticks)
    return ("yes" if expected else "no")+str(r.feasible)


class StartsTests(unittest.TestCase):
    def test_exact(self):
        r=Random(13969)
        for i in range(280):
            compare_ordered(r,i<120)

    def test_relaxed(self):
        r=Random(33456)
        for i in range(220):
            compare_general(r)

    def test_very_large(self):
        d=10**30
        for q in (3,6,12):
            length=(q-1)*d
            active=[Stream(1,d+1,1)]
            jobs=[Stream(1,length)]*q
            for extra in (0,1):
                p=Pacer(Guard((q-1)*length+q-2+extra,q+1,q+1,1,1))
                r=ordered_starts(p,active,jobs,last_step=d)
                self.assertEqual(r.feasible,bool(extra))
                if extra:
                    self.assertEqual(r.first,(1,)+(d,)*(q-1))
                    self.assertEqual(r.first,r.latest)
            p=Pacer(Guard(100*q*q*d,q+1,q+1,1,1),Clock(1,0,1),1+(q-1)*(length-1))
            self.assertFalse(ordered_starts(p,active,jobs,last_step=d).feasible)

    def test_bounds_are_not_approval(self):
        p=Pacer(Guard(20,4,4))
        for jobs in ([Stream(2,3)],[Stream(1,3),Stream(1,2)]):
            r=ordered_starts(p,(),jobs,last_step=4)
            self.assertIsNone(r.feasible)
            with self.assertRaises(ValueError):
                r.chunks()

    def test_arguments(self):
        p=Pacer(Guard(20,4,4))
        self.assertEqual(ordered_starts(p,(),(),last_step=3).chunks(),())
        with self.assertRaises(TypeError):
            ordered_starts(p,(),(),last_step=True)
        for kw in (dict(first_steps=[]),dict(prefilled=1),dict(targets=[-3])):
            with self.assertRaises(ValueError):
                ordered_starts(p,(),[Stream(1,1)],last_step=3,**kw)
