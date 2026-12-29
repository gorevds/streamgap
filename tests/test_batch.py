"""Small independent queue simulator and optimal action search."""
from functools import lru_cache
from itertools import product
from random import Random
import unittest

from streamgap import Clock, Guard, Pacer, Stream, UnsafeCohort


def solve(pacer, active, pending, carry, deadlines, targets, objective,
          frozen=None, lifetimes=None):
    """Enumerate the number of prompt tokens on each step.

    The state lists committed outputs, including terminal ones, and the head
    prefix. New prompt tokens are always assigned in queue order. For an
    optional frozen plan replay just that plan and check each constraint.
    """
    g,c = pacer.guard,pacer.clock
    jobs = tuple(active)+tuple(pending)
    bounds = tuple(deadlines)+tuple(targets)
    n = len(jobs)
    if lifetimes is None:
        limits = tuple(s.limit for s in jobs)
    else:
        limits = tuple(s.emitted+d for s,d in zip(jobs,lifetimes))
    output0 = tuple(s.emitted for s in jobs)
    ages = sum(g.charge(s.prompt+s.emitted-g.lag) for s in active)
    if len(active)+bool(carry)>g.sequences:
        return None
    if carry:
        ages += g.charge(pending[0].prompt if g.reserve_prompt else carry)
    if ages>g.blocks:
        return None

    @lru_cache(None)
    def visit(output, held, step):
        live = [i for i in range(n) if 0<output[i]<limits[i]]
        head = next((i for i in range(n) if output[i]==0),n)
        if not live and head==n:
            return ()
        if len(live)>g.slots:
            return None
        context = sum(jobs[i].prompt+output[i]-g.lag for i in live)
        limits_now = [bounds[i] for i in live if bounds[i] is not None]
        if live and pacer.gap_ticks is not None:
            limits_now.append(pacer.gap_ticks)
        resident = sum(g.charge(jobs[i].prompt+output[i]+1-g.lag) for i in live)
        free = min(g.slots-len(live),sum(s.prompt for s in jobs[head:])-held)
        choices = range(0 if live else 1,free+1)
        if frozen is not None:
            cmd = frozen.chunks(step)
            choices = (sum(cmd),)
        best = None
        for use in choices:
            if use>free:
                continue
            ticks = c.fixed+c.prefill*use+c.context*context+c.decode*len(live)
            if limits_now and ticks>min(limits_now):
                continue
            after = list(output)
            for i in live:
                after[i] += 1
            rest,positions,pages = held+use,len(live),resident
            started = 0
            allocation = [0]*len(pending)
            for i in range(head,n):
                if not rest:
                    break
                positions += 1
                request = jobs[i]
                allocation[i-len(active)] = min(rest,request.prompt)-(held if i==head else 0)
                if rest<request.prompt:
                    pages += g.charge(request.prompt if g.reserve_prompt else rest)
                    break
                rest -= request.prompt
                pages += g.charge(request.prompt+1-g.lag)
                after[i] = 1
                started += 1
            if frozen is not None:
                assert tuple(allocation)==cmd
            if pages>g.blocks or positions>g.sequences:
                continue
            later = visit(tuple(after),rest,step+1 if frozen is not None else 0)
            if later is None:
                continue
            dt = 1 if objective=="steps" else ticks
            value = (dt,)*started+tuple(dt+v for v in later)
            best = value if best is None else min(best,value)
        return best
    return visit(output0,carry,1 if frozen is not None else 0)


def generate(rng):
    a = rng.randrange(3)
    m = rng.randint(1,4)
    active = [Stream(rng.randint(1,5),e+rng.randint(1,4),e)
              for e in rng.choices((1,2),k=a)]
    pending = [Stream(rng.randint(1,5),rng.randint(1,4)) for i in range(m)]
    block = rng.choice((1,2,3,4))
    g = Guard(rng.randint(7,40),rng.randint(max(a,1),6),
              rng.randint(max(a,1),5),block,rng.randrange(2),rng.choice((True,False)))
    c = Clock(rng.randint(1,4),rng.randint(0,4),rng.randint(0,2),rng.randint(0,3))
    def budget():
        return rng.choice((None,None,rng.randint(6,48)))
    deadlines = [budget() for _ in active]
    targets = [budget() for _ in pending]
    carry = rng.randrange(pending[0].prompt) if rng.randrange(3)==0 else 0
    return Pacer(g,c,budget()),active,pending,carry,deadlines,targets


def compare(case, full_eos=False):
    p,active,waiting,carry,deadlines,targets = case
    eos_count = 0
    results = []
    for mode in ('steps','ticks'):
        expected = solve(*case,mode)
        try:
            batch = p.batch(active,waiting,prefilled=carry,deadlines=deadlines,
                            targets=targets,objective=mode)
        except UnsafeCohort:
            if expected is not None:
                raise AssertionError(('unsafe',case,expected))
            results.append('unsafe')
            continue
        if not batch.feasible:
            assert expected is None, (case,batch,expected)
            results.append(batch.blocked_reason)
            if batch.jobs:
                k = len(batch.jobs)
                prefix = p,active,waiting[:k],carry,deadlines,targets[:k]
                assert solve(*prefix,mode,frozen=batch)==solve(*prefix,mode)
            continue
        times = tuple(j.worst_ticks for j in batch.jobs)
        steps = tuple(j.first for j in batch.jobs)
        if expected != (steps if mode=='steps' else times):
            raise AssertionError(('objective',case,mode,batch,expected))
        ticks = solve(*case,'ticks',frozen=batch)
        assert times==ticks, ('cost',case,mode,batch,ticks)
        assert steps==solve(*case,'steps',frozen=batch)
        results.append('ok')
        if full_eos:
            for lives in product(*(range(1,s.limit-s.emitted+1) for s in active+waiting)):
                t = solve(*case,'ticks',frozen=batch,lifetimes=lives)
                assert t is not None and all(a<=b for a,b in zip(t,times)), (case,lives,batch,t)
                eos_count += 1
    assert results[0]==results[1],(case,results)
    return results[0],eos_count


class BatchTests(unittest.TestCase):
    def test_exact(self):
        rng = Random(3124)
        for i in range(260):
            compare(generate(rng),full_eos=i<12)

    def test_elapsed_versus_steps(self):
        p = Pacer(Guard(100,6,6),Clock(10,4,1,1),80)
        waiting = [Stream(2,2),Stream(2,1),Stream(3,3),Stream(3,2)]
        a = p.batch([],waiting)
        self.assertEqual(a.chunks(),(2,2,2,0))
        self.assertEqual(a.summary()['first'],[1,1,2,2])
        self.assertEqual(a.summary()['worst_ticks'],[34,34,64,64])
        b = p.batch([],waiting,objective="ticks")
        self.assertEqual(b.chunks(),(2,0,0,0))
        self.assertEqual(b.summary()['first'],[1,2,3,4])
        self.assertEqual(b.summary()['worst_ticks'],[18,40,62,89])

    def test_empty_and_blocked(self):
        p = Pacer(Guard(10,4,4))
        self.assertEqual(p.batch([],[]).chunks(),())
        with self.assertRaises(UnsafeCohort):
            p.batch([Stream(10,2,1)],[])
        with self.assertRaises(ValueError):
            p.batch([],[],prefilled=1)
        with self.assertRaises(ValueError):
            p.batch([],[],objective="cost")
        b = p.batch([], [Stream(1,1),Stream(9,2),Stream(3,2)])
        self.assertFalse(b.feasible)
        self.assertEqual(b.blocked_index,1)
        self.assertEqual(b.blocked_reason,'individual_memory')
        self.assertEqual(b.chunks(),(1,))

    def test_huge(self):
        length = 10**60
        p = Pacer(Guard(length+5,4,2))
        jobs = p.batch([], [Stream(length,5),Stream(3,2)])
        self.assertEqual(jobs.jobs[0].first,length//4)
        self.assertEqual(jobs.jobs[1].first,length//4+5)


if __name__ == '__main__':
    unittest.main()
