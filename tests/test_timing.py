import unittest

from streamgap import (Clock, CompletionTimer, Controller, Guard, Pacer,
                       Request, Sample, audit, fit_clock)


class TimingTests(unittest.TestCase):
    def test_completion_interval(self):
        ctl = Controller(Pacer(Guard(8,3,2)))
        ctl.enqueue(Request("x",2,3))
        ticks = iter([100,127,148,220])
        timer = CompletionTimer(10,now_ns=lambda:next(ticks))
        d = ctl.prepare()
        self.assertEqual(timer.complete(d),Sample(2,0,0,3))
        ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=[])
        d = ctl.prepare()
        self.assertEqual(timer.complete(d),Sample(0,3,1,3))
        ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=[])
        self.assertEqual(timer.complete(ctl.prepare()),Sample(0,4,1,8))

    def test_out_of_sample(self):
        rows = [Sample(1,0,0,3),Sample(2,3,1,8),Sample(0,5,1,6)]
        c = fit_clock(rows,[Clock(),Clock(1,2,1)])
        self.assertEqual(c,Clock(1,2,1))
        self.assertEqual(audit(c,rows).clock_misses,0)
        self.assertEqual(fit_clock(rows,[c],margin=2).fixed,3)
        check = audit(c,[Sample(3,0,0,9),Sample(1,3,1,10),Sample(0,7,1,8)],gap_ticks=9)
        self.assertEqual((check.steps,check.clock_misses,check.first_miss),(3,2,1))
        self.assertEqual((check.worst_excess,check.gap_misses),(4,1))
        self.assertEqual((check.worst_gap,check.worst_mixed_gap),(10,10))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            fit_clock([], [Clock()])
        with self.assertRaises(ValueError):
            fit_clock([Sample(1,0,0,1)], [])
        with self.assertRaises(ValueError):
            Sample(0,1,0,1)
        with self.assertRaises(TypeError):
            CompletionTimer(True)
        with self.assertRaises(ValueError):
            audit(Clock(),[],gap_ticks=0)
        self.assertIsNone(audit(Clock(),[]).worst_gap)


if __name__=='__main__':
    unittest.main()
