"""When nonmonotone output limits do and do not force departure order."""
import unittest
from random import Random
from streamgap import Clock,Guard,Pacer,Stream,UnsafeCohort,cohort_promises
from test_cohort import sample,enumerate_plans


def decrease(rng):
    a=sample(rng)
    last=a["first_steps"][-1]
    if len(a["waiting"])<2 or last<2:
        return None
    a["waiting"]=[Stream(x.prompt,rng.randint(1,last+2)) for x in a["waiting"]]
    a["waiting"][0]=Stream(a["waiting"][0].prompt,last+rng.randrange(3))
    if all(x.limit<=y.limit for x,y in zip(a["waiting"],a["waiting"][1:])):
        return None
    records=list(enumerate_plans(**a))
    try:
        plan=cohort_promises(**a)
    except UnsafeCohort:
        assert not records
        return "unsafe"
    if plan.feasible is None:
        return "unknown_feasible" if records else "unknown_empty"
    assert plan.feasible is bool(records),(a,plan,records[:1])
    if not records:
        return "infeasible"
    assert plan.latest==tuple(map(max,zip(*(r[0] for r in records))))
    assert tuple(j.worst_ticks for j in plan.jobs)==next(enumerate_plans(**a,frozen=plan))[1]
    early=cohort_promises(**a,earliest=True)
    assert early.first==min(r[0] for r in records)
    return "feasible"


class LimitTests(unittest.TestCase):
    def test_strict(self):
        p=Pacer(Guard(4,2,2,1,1),Clock(1,1),1)
        plan=cohort_promises(p,(),[Stream(1,3),Stream(1,2)],first_steps=(1,3))
        self.assertIsNone(plan.feasible)
        self.assertEqual(plan.reason,"unordered_limits")
        p=Pacer(Guard(14,2,2,1,1),Clock(1,1),3)
        plan=cohort_promises(p,(),[Stream(1,3),Stream(2,2)],first_steps=(1,3))
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.first,(1,3))

    def test_late_order(self):
        p=Pacer(Guard(3,3,3,1,1))
        plan=cohort_promises(p,(),[Stream(1,3),Stream(1,2)],first_steps=(1,3))
        self.assertFalse(plan.feasible)
        self.assertNotEqual(plan.reason,"unordered_limits")

    def test_random(self):
        rng=Random(8900)
        for i in range(600):
            decrease(rng)

    def test_three_prompts(self):
        for h in (2,3,7,55):
            p=Pacer(Guard(4*h+4,3,3,1,1),Clock(1,1),1)
            jobs=[Stream(k,h) for k in (1,1,2)]
            d=cohort_promises(p,(),jobs,first_steps=(None,None,h))
            self.assertEqual(d.rounds,h)
            self.assertFalse(d.feasible)
