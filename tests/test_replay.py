"""Compare compressed runs against single commits and the rolling controller."""
from random import Random
import unittest

from streamgap import (Arrival, Clock, Controller, Guard, Pacer, Request, Service,
                       replay)
from streamgap.replay import _reach


def on_worker(rows,g,c,policy,gap):
    ctl = Controller(Pacer(g,c,gap),objective="ticks" if policy=="pace_ticks" else "steps")
    t = pos = peak = 0
    data = [[0]*5 for _ in rows]
    emitted = [0]*len(rows)
    while ctl or pos<len(rows):
        if not ctl:
            t = max(t,rows[pos].at)
        while pos<len(rows) and rows[pos].at<=t:
            r = rows[pos]
            ctl.enqueue(Request(str(pos),r.prompt,r.limit))
            pos += 1
        dispatch = ctl.prepare()
        for k in dispatch.launch:
            i = int(k)
            data[i][0] = t-rows[i].at
        t += dispatch.ticks
        peak = max(peak,dispatch.blocks)
        finished = []
        for k in dispatch.emissions:
            i = int(k)
            if emitted[i]:
                data[i][3] = max(data[i][3],dispatch.ticks)
            else:
                data[i][1] = t-rows[i].at
                data[i][4] = dispatch.step
            emitted[i] += 1
            if emitted[i]==rows[i].outputs:
                data[i][2] = t-rows[i].at
                finished.append(k)
        ctl.commit(dispatch,scheduled=dispatch.scheduled,
                   emitted=dispatch.emissions,finished=finished)
    return t,peak,tuple(Service(*r) for r in data)


def compare(seed):
    rng = Random(seed)
    g = Guard(rng.randint(35,170),rng.randint(1,12),rng.randint(1,8),
              rng.randint(1,8),rng.randrange(2),rng.choice((False,True)))
    c = Clock(rng.randint(1,12),rng.randint(0,8),rng.randint(0,4),rng.randint(0,6))
    rows = []
    t = 0
    for _ in range(rng.randint(1,14)):
        t += rng.choice((0,0,rng.randint(0,900)))
        p,cap = rng.randint(1,14),rng.randint(1,12)
        rows.append(Arrival(t,p,cap,rng.choice([cap,rng.randint(1,cap)])))
    target = c.cost(0,24,1)+rng.randint(0,40)
    steps = runs = 0
    for policy in ('guard','reserve','pace','pace_ticks'):
        gap = target if policy.startswith("pace") else None
        a = replay(rows,g,c,policy=policy,gap_ticks=gap)
        b = replay(rows,g,c,policy=policy,gap_ticks=gap,compress=False)
        assert a.steps==b.steps and a.busy_ticks==b.busy_ticks
        assert a.end_ticks==b.end_ticks and a.peak_blocks==b.peak_blocks
        assert a.services==b.services, (seed,policy,a,b)
        assert a.intervals<=a.steps==b.intervals
        assert sum(c.prefill*j.prompt+(j.outputs-1)*c.decode+
                   c.context*((j.outputs-1)*(j.prompt+1-g.lag)+(j.outputs-1)*(j.outputs-2)//2)
                   for j in rows)+a.steps*c.fixed==a.busy_ticks
        steps += a.steps
        runs += a.intervals
        if gap is not None:
            ctrl = on_worker(rows,g,c,policy,gap)
            assert ctrl==(a.end_ticks,a.peak_blocks,a.services),(seed,policy,ctrl,a)
    return steps,runs


class ReplayTests(unittest.TestCase):
    def test_queue(self):
        for seed in range(70):
            compare(seed+160)

    def test_reach(self):
        for a in range(1,10):
            for d in range(16):
                for v in (1,3,7,9,10,35,100,10**70):
                    k = _reach(a,d,v)
                    self.assertLess((k-1)*a+d*(k-1)*(k-2)//2,v)
                    self.assertGreaterEqual(k*a+d*k*(k-1)//2,v)

    def test_comparators(self):
        for seed in range(50):
            rng = Random(88000+seed)
            g = Guard(96,12,8,4,1)
            c = Clock(10,4,1,1)
            budget = c.cost(0,96,8)+rng.randint(0,22)
            rows = [Arrival(0,rng.randint(1,31),15,rng.randint(1,15)) for _ in range(12)]
            for policy in ("fixed","adaptive"):
                a = replay(rows,g,c,policy=policy,gap_ticks=budget)
                b = replay(rows,g,c,policy=policy,gap_ticks=budget,compress=False)
                self.assertEqual(a.services,b.services)
                self.assertEqual(a.steps,b.steps)
                self.assertEqual(a.summary(gap_ticks=budget)["gap_misses"],0)

    def test_validation(self):
        g = Guard(15,4,4)
        self.assertIsNone(replay([],g).summary()['gap_p99'])
        self.assertEqual(replay([Arrival(123,1,1,1)],g).summary()['gap_eligible'],0)
        with self.assertRaises(ValueError):
            replay([Arrival(2,2,2,2),Arrival(0,3,2,1)],g)
        with self.assertRaises(ValueError):
            replay([Arrival(0,10,6,2)],g)
        with self.assertRaises(ValueError):
            replay([],g,policy='guard',gap_ticks=1)
        with self.assertRaises(ValueError):
            Arrival(0,1,1,2)


if __name__=='__main__':
    unittest.main()
