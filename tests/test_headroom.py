"""One-step extra cost, checked against explicit maximum paths."""
from collections import Counter
import copy
from random import Random
import unittest

from streamgap import (BudgetShortfall,Clock,DeadlineQueue,Drift,Guard,
                       Headroom,Offer,Pacer,Request)


def future(queue,issued):
    """Simulate all remaining first deadlines with the actual queue API."""
    q=copy.deepcopy(queue)
    current=q.prepare()
    assert current==issued
    gap=None if current.gap_limit is None else current.gap_limit-current.ticks
    first=client=None
    skipped=0
    while q.queued:
        x=q.prepare()
        for key in x.first:
            deadline=q._due[key][1]
            if deadline is not None:
                slack=deadline-q.ticks-x.ticks-skipped
                if first is None or slack<first:
                    first=slack
                    client=key
        ctl=q._core
        ended=[k for k in x.emissions if ctl._live.get(k,0)+1==ctl._jobs[k].limit]
        q.commit(x,scheduled=x.scheduled,emitted=x.emissions,finished=ended,
                 discarded=dict([x.trim]) if x.trim else None)
        if q.queued:
            previous=q._position
            q.prepare()
            skipped+=(q._next_position-previous-1)*q._pacer.clock.fixed
    return Headroom(gap,first,client)


def case(rng,cohort):
    c=Clock(rng.randint(1,8),rng.randrange(6),rng.randrange(4),rng.randrange(3))
    g=Guard(rng.randint(19,80),rng.randint(2,12),rng.randint(2,7),rng.choice((1,2,4,8)),
            rng.randrange(2),rng.choice((True,False)))
    p=Pacer(g,c,rng.choice((None,rng.randint(20,110))))
    q=DeadlineQueue(p,discard_limit=rng.choice((None,0,3)))
    stats=Counter()
    i=0
    while i<10 or q:
        if i<10 and (not q or rng.random()<0.45):
            entries=[]
            for _ in range(rng.randint(1,3)):
                x=Request(str(i),rng.randint(1,12),rng.randint(2,10) if not cohort else 10,
                          rng.choice((None,None,rng.randint(12,120))))
                entries.append(Offer(x,first_steps=9 if cohort else rng.choice((None,14)),
                                     first_ticks=rng.choice((None,rng.randint(30,300)))))
                i+=1
            old=q.snapshot()
            reserve=rng.randint(0,12)
            if cohort:
                d=q.admit_cohort(entries,earliest=rng.choice((True,False)),min_headroom=reserve)
            else:
                d=q.admit(entries,max_nodes=24,min_headroom=reserve)
            if d.feasible:
                stats["admissions"]+=1
                cmd=q.prepare()
                limit=q.headroom(cmd).limit
                assert limit is None or limit>=reserve
                q.discard(cmd)
            else:
                assert q.snapshot()==old
                stats["screened"]+=int(d.reason=="headroom")
        if not q:
            continue
        if rng.random()<0.12 and len(q)>1:
            q.cancel(rng.choice(tuple(q._core._jobs)))
            stats["cancellations"]+=1
        cmd=q.prepare()
        room=q.headroom(cmd)
        assert future(q,cmd)==room
        stats["proposals"]+=1
        stats["later"]+=int(room.first_key is not None and room.first_key not in cmd.first)
        if room.limit is not None:
            try:
                q.reserve_time(cmd,room.limit+1)
            except BudgetShortfall:
                assert q.prepare() is cmd
            else:
                raise AssertionError("excess reserve accepted")
        amount=(rng.randint(0,12) if room.limit is None else
                rng.choice((room.limit,rng.randint(0,room.limit))))
        if amount:
            stats["charged"]+=1
            updated=q.reserve_time(cmd,amount)
            assert q.prepare() is updated
            assert updated.overhead_ticks==amount
            assert q.headroom(updated)==future(q,updated)
            cmd=updated
        elapsed=rng.choice((cmd.ticks,cmd.ticks,rng.randint(1,cmd.ticks)))
        ctl=q._core
        ended=[k for k in cmd.emissions if ctl._live.get(k,0)+1==ctl._jobs[k].limit
               or rng.random()<0.17]
        q.commit(cmd,scheduled=cmd.scheduled,emitted=cmd.emissions,
                 finished=ended,elapsed_ticks=elapsed,discarded=dict([cmd.trim]) if cmd.trim else None)
    return stats


def sample():
    p=Pacer(Guard(100,4,4),Clock(10,4,1,1),50)
    a=Offer(Request("a",2,3),first_steps=1,first_ticks=45)
    b=Offer(Request("b",3,3),first_steps=2,first_ticks=49)
    return DeadlineQueue(p),a,b


class HeadroomTests(unittest.TestCase):
    def test_exact(self):
        q,a,b=sample()
        self.assertTrue(q.admit([a,b],min_headroom=5).feasible)
        x=q.prepare()
        self.assertEqual(q.headroom(x),Headroom(None,5,"b"))
        with self.assertRaises(BudgetShortfall):
            q.reserve_time(x,6)
        y=q.reserve_time(x,3)
        z=q.reserve_time(y,2)
        self.assertEqual(q.headroom(z).limit,0)
        with self.assertRaises(ValueError):
            q.headroom(y)
        with self.assertRaises(ValueError):
            q.commit(x,scheduled=x.scheduled,emitted=x.emissions,finished=[])
        q.commit(z,scheduled=z.scheduled,emitted=z.emissions,finished=[],elapsed_ticks=31)
        y=q.prepare()
        self.assertEqual(q.headroom(y),Headroom(32,0,"b"))

    def test_screen(self):
        q,a,b=sample()
        self.assertTrue(q.admit([a]).feasible)
        initial=q.snapshot()
        for method in (q.admit,q.admit_cohort):
            result=method([b],min_headroom=6)
            self.assertIsNone(result.feasible)
            self.assertEqual(result.reason,"headroom")
            self.assertEqual(initial,q.snapshot())
        self.assertEqual(q.headroom(q.prepare()).limit,27)

    def test_no_refund(self):
        q,a,b=sample()
        self.assertTrue(q.admit([a,b]).feasible)
        x=q.reserve_time(q.prepare(),5)
        q.discard(x)
        before=q.snapshot()
        self.assertEqual(before.reserved_ticks,5)
        self.assertIsNone(q.admit([],min_headroom=1).feasible)
        self.assertEqual(q.snapshot(),before)
        self.assertTrue(q.admit([]).feasible)
        self.assertEqual(q.reserved_ticks,5)
        q=DeadlineQueue.restore(Pacer(Guard(100,4,4),Clock(10,4,1,1),50),q.snapshot())
        y=q.prepare()
        self.assertEqual(y.ticks,31)
        self.assertEqual(q.headroom(y).limit,0)
        q.commit(y,scheduled=y.scheduled,emitted=y.emissions,finished=[])
        self.assertEqual((q.ticks,q.reserved_ticks),(31,0))
        q.cancel("b")
        z=q.reserve_time(q.prepare(),4)
        q.discard(z)
        self.assertEqual(q.prepare().overhead_ticks,4)
        q.discard(q.prepare())
        q.cancel("a")
        self.assertFalse(q)
        self.assertEqual(q.reserved_ticks,0)

    def test_drift(self):
        q,a,b=sample()
        q.admit([a,b])
        x=q.reserve_time(q.prepare(),5)
        with self.assertRaises(Drift):
            q.commit(x,scheduled=x.scheduled,emitted=x.emissions,finished=[],elapsed_ticks=32)
        with self.assertRaises(Drift):
            q.prepare()

    def test_random(self):
        r=Random(1703)
        for i in range(50):
            case(r,i%2)
