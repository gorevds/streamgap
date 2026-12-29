"""One-step changes against a full prefix search and rolling execution."""
from random import Random
import unittest

from streamgap import (Adjustment, BudgetShortfall, Clock, Controller, Guard,
                       Pacer, Request, Snapshot, Stream, UnsafeCohort)
from test_calendar import brute,sample


def compare(case):
    pacer,live,new,options = case
    try:
        plan = pacer.plan(live,new,**options)
    except UnsafeCohort:
        return 0,0
    if not plan.feasible:
        return 0,0
    decisions = impossible = 0
    past = []
    for t in range(1,plan.earliest+1):
        for available in range(plan.chunk(t)+1):
            oracle = brute(pacer,live,new,**options,fix=(past,available))
            best = min(oracle) if oracle else None
            expected = Adjustment(oracle[best][0][t-1],best) if best is not None else None
            got = plan.adjust(t,available)
            if got!=expected:
                raise AssertionError((case,plan,past,t,available,got,expected))
            decisions += 1
            impossible += not bool(got)
        past.append(plan.chunk(t))
    return decisions,impossible


def roll(seed):
    rng = Random(seed)
    g = Guard(rng.randint(30,80),rng.randint(2,8),rng.randint(2,7),
              rng.randint(1,5),rng.randrange(2),rng.choice((True,False)))
    p = Pacer(g,Clock(8,3,1,1),rng.randint(30,65))
    ctl = Controller(p)
    lengths = {}
    for i in range(15):
        p0,limit = rng.randint(1,13),rng.randint(1,7)
        ctl.enqueue(Request(str(i),p0,limit))
        lengths[str(i)] = rng.randint(1,limit)
    counts = dict.fromkeys(lengths,0)
    changed = refused = 0
    while ctl:
        if ctl.step>500:
            raise AssertionError("queue did not drain")
        d = ctl.prepare()
        overhead = rng.randint(0,20)
        try:
            proposal = ctl.tighten(d,overhead_ticks=overhead)
        except BudgetShortfall:
            refused += 1
            # This is an offline what-if evaluation. The base step is
            # still run at its original cost on this simulated branch.
            proposal = d
        if d.chunks!=proposal.chunks:
            changed += 1
        assert d.decoders==proposal.decoders
        assert proposal.gap_limit is None or proposal.ticks<=proposal.gap_limit
        assert proposal.token_budget<=d.token_budget
        assert proposal.minimum_blocks<=proposal.blocks<=d.blocks
        assert proposal is ctl.prepare()
        end = []
        for k in proposal.emissions:
            counts[k] += 1
            if counts[k]==lengths[k]:
                end.append(k)
        ctl.commit(proposal,scheduled=proposal.scheduled,emitted=proposal.emissions,
                   finished=end,elapsed_ticks=proposal.ticks,observed_blocks=proposal.blocks)
        if proposal.chunks!=d.chunks:
            # Snapshot revalidation checks that a completion still exists.
            Controller.restore(p,ctl.snapshot())
    assert counts==lengths
    return changed,refused,ctl.step


class TightenTests(unittest.TestCase):
    def test_calendar(self):
        rng = Random(400200)
        for _ in range(350):
            compare(sample(rng))

    def test_rolling(self):
        for i in range(70):
            roll(2000+i)

    def test_lost_window(self):
        pacer = Pacer(Guard(64,4,4,16,1),Clock(1,1),3)
        active = ((Request('a',1,16),1),(Request('d',2,63),1),(Request('x',1,15),1))
        state = Snapshot(1,active,(Request('new',16,16),),0)
        ctl = Controller.restore(pacer,state)
        d = ctl.prepare()
        self.assertEqual(d.chunks,(('new',1),))
        shortened = ctl.tighten(d,overhead_ticks=2)
        self.assertEqual(shortened.chunks,())
        self.assertEqual(shortened.launch,())
        with self.assertRaises(ValueError):
            ctl.tighten(shortened,overhead_ticks=1)
        ctl.discard(shortened)
        d = ctl.prepare()
        ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=[])
        d = ctl.prepare()
        with self.assertRaises(BudgetShortfall):
            ctl.tighten(d,overhead_ticks=2)
        self.assertIs(d,ctl.prepare())
        with self.assertRaises(BudgetShortfall):
            ctl.tighten(d,overhead_ticks=3)

    def test_observed_departure_changes_feasibility(self):
        for full in (False,True):
            p = Pacer(Guard(64,4,4,16,1,full))
            active = [Stream(1,16,1),Stream(2,63,1),Stream(1,15,1)]
            job = Stream(16,16)
            self.assertIsNone(p.plan(active,job).adjust(2,0))
            observed = [Stream(1,16,2),Stream(2,63,2)]
            fresh = p.plan(observed,job,prefilled=1)
            self.assertEqual(fresh.adjust(1,0),Adjustment(0,14))
            invalid = [Stream(s.prompt,s.limit,3) for s in active]
            self.assertFalse(p.plan(invalid,job,prefilled=1).feasible)

    def test_tail_reduction(self):
        p = Pacer(Guard(60,8,6),Clock(1,2),15)
        s = Snapshot(1,((Request('old',1,4),1),),
                     (Request('a',2,2),Request('b',2,3),Request('c',5,4)),0)
        ctl = Controller.restore(p,s)
        d = ctl.prepare()
        self.assertEqual(d.chunks,(('a',2),('b',2),('c',3)))
        small = ctl.tighten(d,overhead_ticks=8)
        self.assertEqual(small.chunks,(('a',2),('b',1)))
        self.assertEqual(small.first,('a',))
        self.assertEqual(small.launch,('a','b'))
        self.assertEqual(small.ticks,15)
        self.assertEqual((small.minimum_blocks,small.blocks),(7,8))

    def test_huge_deferral(self):
        m = 10**52
        g = Guard(32*m+32,4,4,16,1)
        active = [Stream(32*m-31,16,1),Stream(2,32*m+31,1),Stream(1,15,1)]
        plan = Pacer(g).plan(active,Stream(16,16*m))
        self.assertEqual(plan.adjust(1,0),Adjustment(0,32*m+34))
        self.assertIsNone(plan.adjust(15,1))


if __name__=='__main__':
    unittest.main()
