"""Event replay versus the transactional queue, including expiry inside runs."""
from random import Random
import unittest

from streamgap import (Arrival,Clock,Guard,admission_replay,cohort_promises,
                       Pacer,Stream,DeadlineQueue,Request,Offer,BudgetShortfall)


def compare(rng,index):
    g=Guard(rng.randint(18,115),rng.randint(2,13),rng.randint(1,7),
            rng.choice((1,2,4,8)),rng.randrange(2),rng.choice((False,True)))
    c=Clock(rng.randint(1,5),rng.randrange(5),rng.randrange(3),rng.randrange(2))
    cap=rng.randint(4,16)
    gap=c.cost(0,cap+12,1)+rng.randint(0,30)
    first=rng.randint(1,200)
    rows=[]
    t=0
    for _ in range(rng.randint(2,18)):
        t+=rng.choice((0,0,3,7,31,42))
        p=rng.randint(1,min(11,g.blocks*g.block-cap+g.lag)) if g.blocks*g.block>cap else 1
        limit=min(cap,g.blocks*g.block+g.lag-p)
        rows.append(Arrival(t,p,limit,rng.randint(1,limit)))
    kwargs=dict(first_ticks=first,gap_ticks=gap,max_nodes=rng.choice((0,1,2,4,16)),
                defer=bool(index%2),cohort_rounds=rng.choice((0,0,1,3,100,None)))
    if kwargs["cohort_rounds"] and index%3==1:
        kwargs["cohort_earliest"]=True
    slow=admission_replay(rows,g,c,**kwargs)
    fast=admission_replay(rows,g,c,compress=True,**kwargs)
    assert slow==fast,(rows,g,c,kwargs,slow,fast)
    return slow


class EventTests(unittest.TestCase):
    def test_compare(self):
        r=Random(5199)
        for i in range(220):
            compare(r,i)

    def test_early_departure(self):
        p=Pacer(Guard(100,4,3),Clock(1,1),20)
        a,b=Offer(Request("a",3,12),first_ticks=15),Offer(Request("b",5,12),first_ticks=18)
        q=DeadlineQueue(p)
        plan=q.admit_cohort([a,b])
        self.assertTrue(plan.feasible)
        saved=q.snapshot()
        self.assertIsNone(q.admit_cohort([],max_rounds=0).feasible)
        self.assertEqual(q.snapshot(),saved)
        with self.assertRaises(BudgetShortfall):
            DeadlineQueue.restore(p,saved,use_cohort=True,max_rounds=0)
        q=DeadlineQueue.restore(p,saved,use_cohort=True)
        while q:
            d=q.prepare()
            q.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=d.emissions)
        self.assertLessEqual(q.ticks,18)

    def test_scale_and_budget(self):
        for h in (2,3,8,90):
            p=Pacer(Guard(3*h+5,2,2,1,1),Clock(1,1),1)
            jobs=[Stream(1,h),Stream(2,h)]
            r=cohort_promises(p,(),jobs,first_steps=(None,h),max_rounds=h-1)
            self.assertIsNone(r.feasible)
            r=cohort_promises(p,(),jobs,first_steps=(None,h),max_rounds=h)
            self.assertIs(r.feasible,False)
            self.assertEqual(r.rounds,h)

    def test_high_cost_outside_domain(self):
        p=Pacer(Guard(3,2,2,1,1))
        r=cohort_promises(p,(),[Stream(1,4),Stream(1,1)],first_steps=(1,1))
        self.assertFalse(r.feasible)
        self.assertEqual(r.reason,"individual_memory")
