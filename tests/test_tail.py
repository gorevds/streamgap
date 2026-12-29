"""Tail interruption diagnostics and mixed-budget checks."""
import unittest

from streamgap import (Arrival, BudgetShortfall, Clock, Guard, Stream, block_exposure,
                       mixed_budget, probe, tail_replay)


class TailTests(unittest.TestCase):
    def setUp(self):
        self.guard=Guard(64,8,3,16,1)
        self.rows=[Arrival(0,27,7,7),Arrival(0,1,3,2),Arrival(4,13,5,5)]

    def test_interruption(self):
        events=[]
        segments=[]
        r=tail_replay(self.rows,self.guard,observe=segments.append,interrupted=events.append)
        self.assertEqual(r.summary(gap_ticks=1)['late_interrupted'],1)
        self.assertEqual(r.extra_slots,16)
        self.assertEqual(r.interruptions,1)
        self.assertEqual(r.worst_steps,(1,1,4))
        self.assertEqual(events[0].steps,4)
        self.assertEqual(events[0].indices,(0,2))
        prefix=events[0].prefix
        self.assertEqual(prefix[-1].prompt,13)
        self.assertLessEqual(events[0].steps,block_exposure(prefix,self.guard).steps)
        self.assertFalse(probe(prefix,self.guard,3).meets)
        self.assertEqual(sum(s.ticks for s in segments),r.busy_ticks)
        self.assertEqual(sum(s.count*sum(k for i,k in s.scheduled) for s in segments),r.slots_used)
        self.assertEqual(r.services,tail_replay(self.rows,self.guard,compress=False).services)

    def test_mixed(self):
        g,c=self.guard,Clock(8,3,1,1)
        for target in (75,80,200):
            self.assertEqual(mixed_budget(g,c,target,decoders=0,context_tokens=0),g.slots)
            for k in (3,17,50):
                limit=mixed_budget(g,c,target,decoders=3,context_tokens=k)
                self.assertLessEqual(c.cost(limit-3,k,3),target)
                if limit<g.slots:
                    self.assertGreater(c.cost(limit-2,k,3),target)
        self.assertRaises(BudgetShortfall,mixed_budget,g,c,10,decoders=3,context_tokens=4)
        r=tail_replay(self.rows,g,c,decode_ticks=75)
        self.assertEqual(r.summary(gap_ticks=75)["late_single"],0)

    def test_rejections(self):
        g=self.guard
        for n,k in [(0,2),(4,5),(3,2),(3,65)]:
            with self.assertRaises(ValueError):
                mixed_budget(g,Clock(),2,decoders=n,context_tokens=k)
        with self.assertRaises(ValueError):
            tail_replay(self.rows,g,Clock(10),decode_ticks=9)
        with self.assertRaises(ValueError):
            tail_replay(self.rows[::-1],g)
        with self.assertRaises(TypeError):
            tail_replay(self.rows,g,observe=12)
        with self.assertRaises(ValueError):
            tail_replay([Arrival(0,64,2,1)],g)
        self.assertEqual(tail_replay([],g).summary()["affected"],0)


if __name__=="__main__":
    unittest.main()
