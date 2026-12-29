"""Cross-check rolling decisions against independent state and fresh plans."""
from random import Random
import unittest

from streamgap import (Clock, Controller, Drift, Guard, Pacer, Request, Snapshot,
                       UnsafeCohort, Unserviceable)


def run(seed, early=True, cancel=False, restore=False):
    rng = Random(seed)
    block = rng.choice((1,2,4,8))
    g = Guard(rng.randint(28,78),rng.randint(1,9),rng.randint(1,6),block,
              rng.randrange(2),rng.choice((True,False)))
    c = Clock(rng.randint(1,4),rng.randint(0,6),rng.randint(0,2),rng.randint(0,3))
    gap = rng.choice([None,c.cost(0,20,1)+rng.randint(0,20)])
    pacer = Pacer(g,c,gap)
    objective = rng.choice(["steps","ticks"])
    ctl = Controller(pacer,objective=objective)
    queue, live, done, stops = [],{}, {}, {}
    admitted = prefix = cache = plans = cancellations = elapsed = 0
    count = rng.randint(4,17)
    batch = []
    while admitted<count or ctl:
        if admitted<count and (not ctl or not early or rng.random()<0.45):
            add = rng.randint(1,3) if early else count
            for _ in range(min(add,count-admitted)):
                key = str(admitted)
                p,o = rng.randint(1,11),rng.randint(1,8)
                limit = rng.choice([None,c.cost(0,p+o-1-g.lag,1)+rng.randint(0,25)])
                r = Request(key,p,o,limit)
                queue.append(r)
                ctl.enqueue(r)
                stops[key] = rng.randint(1,o) if early else o
                admitted += 1
            if not early:
                b = pacer.batch([], [r.stream() for r in queue],
                                targets=[r.deadline for r in queue],objective=objective)
                assert b.feasible
                batch = list(b.jobs)
        if cancel and rng.random()<0.05 and len(ctl)>1:
            selected = rng.choice([r.key for r in queue]+list(live))
            if selected in live:
                del live[selected]
            else:
                if queue[0].key==selected:
                    prefix = 0
                queue = [r for r in queue if r.key!=selected]
            ctl.cancel(selected)
            cancellations += 1
        before = ctl.snapshot()
        assert tuple(queue)==before.queue and prefix==before.prefilled
        assert tuple(live.values())==before.active
        assert len(ctl)==len(live)+len(queue)
        if restore and rng.random()<0.15:
            cache += ctl.cache_hits
            plans += ctl.plans
            ctl = Controller.restore(pacer,before,objective=objective)
        d = ctl.prepare()
        assert d is ctl.prepare()
        assert d.step==ctl.step+1 and d.decoders==tuple(live)
        assert d.token_budget<=g.slots
        if not early:
            expected = {str(k):job.chunk(d.step) for k,job in enumerate(batch) if job.chunk(d.step)}
            assert dict(d.chunks)==expected,(seed,d,expected)
        charge = minimum = context = 0
        actual = []
        launched = []
        produced = []
        newlive = {}
        for key,(r,e) in live.items():
            context += r.prompt+e-g.lag
            actual.append(key)
            charge += g.charge(r.prompt+e+1-g.lag)
            if r.deadline:
                assert d.ticks<=r.deadline
            newlive[key] = (r,e+1)
        if live and gap:
            assert d.ticks<=gap
        minimum = charge
        for key,tokens in d.chunks:
            assert key==queue[0].key
            if not prefix:
                launched.append(key)
            prefix += tokens
            assert prefix<=queue[0].prompt
            if prefix==queue[0].prompt:
                r = queue.pop(0)
                newlive[key] = (r,1)
                actual.append(key)
                produced.append(key)
                charge += g.charge(prefix+1-g.lag)
                minimum += g.charge(prefix+1-g.lag)
                prefix = 0
        if prefix:
            charge += g.charge(queue[0].prompt if g.reserve_prompt else prefix)
            minimum += g.charge(prefix)
        assert d.blocks==charge<=g.blocks and d.minimum_blocks==minimum
        assert d.launch==tuple(launched) and d.first==tuple(produced)
        assert len(newlive)+bool(prefix)<=g.sequences
        assert d.context==context
        assert d.ticks==c.cost(sum(t for k,t in d.chunks),context,len(live))
        assert d.token_budget==sum(d.scheduled.values())>0
        elapsed += d.ticks
        for name in produced:
            if not early:
                assert elapsed==batch[int(name)].worst_ticks
        ended = [k for k,(job,e) in newlive.items() if stops[k]==e]
        for k in ended:
            done[k] = newlive.pop(k)
        live = newlive
        ctl.commit(d,scheduled=d.scheduled,emitted=actual,finished=ended,
                   observed_blocks=minimum,elapsed_ticks=d.ticks)
        assert ctl.step<=20*count
    assert len(done)+cancellations==count
    assert ctl.prepare() is None
    return count,ctl.step,cache+ctl.cache_hits,plans+ctl.plans,cancellations


class ControllerTests(unittest.TestCase):
    def test_bad_telemetry_latches_drift(self):
        def bad_source():
            yield "a"
            raise OSError("collector offline")

        for key,value in (("scheduled",None),("scheduled",{"a":True}),
                          ("scheduled",[("a",1)]),("emitted",[[]]),
                          ("emitted","a"),("emitted",bad_source()),
                          ("finished",None),("finished",{}),("preempted",None),
                          ("discarded",[[1]])):
            q=Controller(Pacer(Guard(8,1,1)))
            q.enqueue(Request("a",1,1))
            d=q.prepare()
            data=dict(scheduled=d.scheduled,emitted=d.emissions,finished=["a"])
            data[key]=value
            with self.assertRaises(Drift):
                q.commit(d,**data)
            self.assertEqual(q.step,0)
            self.assertIsNotNone(q.fault)
            with self.assertRaises(Drift):
                q.prepare()
            with self.assertRaises(Drift):
                q.discard(d)

    def test_reference(self):
        for i in range(72):
            run(93+i,early=False)
            run(288+i,early=True,cancel=True,restore=True)

    def test_reject(self):
        ctl = Controller(Pacer(Guard(8,3,2),Clock(context=1),5))
        with self.assertRaises(Unserviceable):
            ctl.enqueue(Request('s',6,3))
        with self.assertRaises(Unserviceable):
            ctl.enqueue(Request('t',5,2))
        ctl.enqueue(Request('a',1,2))
        with self.assertRaises(ValueError):
            ctl.enqueue(Request('a',1,2))
        self.assertEqual(len(ctl),1)
        with self.assertRaises(UnsafeCohort):
            Controller.restore(Pacer(Guard(4,2,3)),
                               Snapshot(0,((Request('a',3,2),1),),(),0))

    def test_pending_boundary(self):
        ctl = Controller(Pacer(Guard(8,3,2)))
        ctl.enqueue(Request('a',2,1))
        d = ctl.prepare()
        self.assertIs(d,ctl.prepare())
        with self.assertRaises(RuntimeError):
            ctl.snapshot()
        with self.assertRaises(RuntimeError):
            ctl.cancel('a')
        ctl.discard(d)
        row = ctl.prepare()
        self.assertIsNot(row,d)
        with self.assertRaises(ValueError):
            ctl.commit(d,scheduled={},emitted=[],finished=[])
        ctl.commit(row,scheduled={'a':2},emitted=['a'],finished=['a'])
        self.assertFalse(ctl)

    def test_faults(self):
        for wrong in [dict(scheduled={'a':True}),dict(emitted=[]),dict(finished=[]),
                      dict(preempted=['a']),dict(elapsed_ticks=8),
                      dict(observed_blocks=0),dict(finished=['x'])]:
            ctl = Controller(Pacer(Guard(8,3,2)))
            ctl.enqueue(Request('a',1,1))
            d = ctl.prepare()
            kw = dict(scheduled={'a':1},emitted=['a'],finished=['a'])
            with self.assertRaises(Drift):
                ctl.commit(d,**(kw|wrong))
            self.assertTrue(ctl.fault)
            with self.assertRaises(Drift):
                ctl.prepare()
            with self.assertRaises(Drift):
                ctl.discard(d)
            with self.assertRaises(Drift):
                ctl.enqueue(Request('b',2,2))
            self.assertEqual(ctl.step,0)

    def test_paused(self):
        state = Snapshot(20,((Request('a',1,2),1),),(Request('b',2,1),),1)
        ctl = Controller.restore(Pacer(Guard(10,1,2)),state)
        d = ctl.prepare()
        self.assertEqual((d.chunks,d.blocks,d.minimum_blocks),((),5,4))
        ctl.commit(d,scheduled={'a':1},emitted=['a'],finished=['a'])
        d = ctl.prepare()
        self.assertEqual((d.launch,d.chunks),((),(('b',1),)))


if __name__ == '__main__':
    unittest.main()
