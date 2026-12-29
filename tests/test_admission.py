"""Offered-client accounting, arrivals and reconsideration after EOS."""
import unittest
from random import Random

from streamgap import Arrival, Clock, Guard, admission_replay


class AdmissionTests(unittest.TestCase):
    def test_wait_for_departure(self):
        rows=[Arrival(0,4,50,2),Arrival(0,2,50,4),Arrival(1,3,50,1)]
        g=Guard(128,4,1,16,1)
        args=dict(first_ticks=5,gap_ticks=1)
        fast=admission_replay(rows,g,defer=False,**args)
        hold=admission_replay(rows,g,**args)
        self.assertEqual(fast.summary()["served"],1)
        self.assertEqual(hold.summary()["served"],2)
        self.assertEqual(hold.summary()["deferred"],2)
        self.assertEqual(hold.summary()["rescued"],1)
        self.assertEqual(hold.offers[1].admitted_after,2)
        self.assertEqual(hold.offers[1].service.first,3)
        self.assertEqual(hold.offers[2].status,"expired")
        self.assertIsNone(hold.offers[2].service)
        self.assertEqual(hold.summary()["max_tries"],2)
        unknown=admission_replay(rows,g,max_nodes=0,**args)
        self.assertEqual(unknown.summary()["unknown"],3)

    def test_wait_inside_commit(self):
        rows=[Arrival(0,8,2,1),Arrival(2,7,2,1)]
        g=Guard(30,8,2)
        result=admission_replay(rows,g,Clock(1,1),first_ticks=9,gap_ticks=12)
        self.assertEqual(result.offers[0].service.first,9)
        self.assertEqual(result.offers[1].status,"expired")
        self.assertEqual(result.offers[1].attempts,0)

    def test_random(self):
        rng=Random(5133012)
        for _ in range(140):
            g=Guard(rng.randint(24,60),rng.randint(2,9),rng.randint(1,4),
                    rng.randint(1,4),rng.randint(0,1),rng.choice((False,True)))
            c=Clock(rng.randint(1,8),rng.randrange(4),rng.randrange(3),rng.randrange(2))
            gap=c.cost(0,20,1)+rng.randint(0,15)
            first=rng.randint(1,200)
            rows=[]
            t=0
            for i in range(14):
                t+=rng.choice((0,3,31))
                rows.append(Arrival(t,rng.randint(1,10),10,rng.randint(1,10)))
            for defer in (False,True):
                r=admission_replay(rows,g,c,first_ticks=first,gap_ticks=gap,
                                   max_nodes=rng.randint(1,10),defer=defer)
                s=r.summary()
                self.assertEqual(s["served"]+s["expired"]+s["unknown"]+s["infeasible"],len(rows))
                self.assertGreaterEqual(r.end_ticks,r.busy_ticks)
                self.assertEqual(r.outputs,sum(row.outputs for row,a in zip(rows,r.offers) if a.service))
                starts=[]
                for row,a in zip(rows,r.offers):
                    if a.service:
                        v=a.service
                        self.assertTrue(a.admitted_after<=v.start<v.first<=first)
                        self.assertLessEqual(v.worst_gap,gap)
                        self.assertGreaterEqual(v.last,v.first)
                        starts.append(row.at+v.first)
                self.assertEqual(starts,sorted(starts))

    def test_validation(self):
        g=Guard(8,3,1)
        args=dict(first_ticks=20,gap_ticks=2)
        self.assertIsNone(admission_replay([],g,**args).summary()["first_p99"])
        with self.assertRaises(ValueError):
            admission_replay([Arrival(0,8,2,1)],g,**args)
        with self.assertRaises(ValueError):
            admission_replay([Arrival(1,1,1,1),Arrival(0,1,1,1)],g,**args)
        with self.assertRaises(TypeError):
            admission_replay([],g,defer=1,**args)


if __name__=="__main__":
    unittest.main()
