"""Variable pre-submission work and conservative future budgets."""
from dataclasses import replace
from random import Random
import unittest

from streamgap import (Clock, Controller, Drift, Guard, Pacer, Request,
                       Snapshot, Unserviceable)
from test_calendar import sample,compare


def direct(p, state, credit, objective):
    """Solve with the current cost known from the outset."""
    cohort = [job.stream(e) for job,e in state.active]
    deadlines = [job.deadline for job,e in state.active]
    spent = 0
    chosen = []
    for i,job in enumerate(state.queue):
        carry = state.prefilled if not i else 0
        answer = p.plan(cohort,job.stream(),prefilled=carry,spent=spent,
                        deadlines=deadlines,deadline=job.deadline,first_credit=credit)
        assert answer.feasible
        if answer.chunk():
            chosen.append((job.key,answer.chunk()))
            spent += answer.chunk()
        if answer.earliest!=1 or (objective=="ticks" and p.clock.prefill):
            break
        cohort.append(job.stream())
        deadlines.append(job.deadline)
    return tuple(chosen)


def run(seed, crosscheck=True):
    rng = Random(seed)
    g = Guard(rng.randint(35,128),rng.randint(2,9),rng.randint(1,6),
              rng.choice((1,2,4,8)),rng.randrange(2),rng.choice((True,False)))
    c = Clock(rng.randint(1,7),rng.randint(0,7),rng.randint(0,2),rng.randint(0,5))
    reserve = rng.randint(1,18)
    worst = replace(c,fixed=c.fixed+reserve)
    deadline = worst.cost(0,19,1)+rng.randint(0,10)
    objective = rng.choice(("ticks","steps"))
    nominal = Pacer(g,c,deadline)
    conservative = Pacer(g,worst,deadline)
    ctl = Controller(nominal,overhead_bound=reserve,objective=objective)
    lengths = {}
    counts = {}
    for i in range(12):
        p,o = rng.randint(1,12),rng.randint(1,8)
        due = rng.choice((None,worst.cost(0,p+o-1-g.lag,1)+rng.randint(0,8)))
        ctl.enqueue(Request(str(i),p,o,due))
        lengths[str(i)] = rng.randint(1,o)
        counts[str(i)] = 0
    clipped = 0
    while ctl:
        if ctl.step>300:
            raise AssertionError("queue did not drain")
        state = ctl.snapshot()
        if rng.randrange(8)==0:
            ctl = Controller.restore(nominal,state,overhead_bound=reserve,objective=objective)
        proposal = ctl.prepare()
        overhead = rng.choice((0,reserve,reserve,rng.randint(0,reserve)))
        final = ctl.tighten(proposal,overhead_ticks=overhead)
        assert proposal.provisional and not final.provisional
        assert final.decoders==proposal.decoders
        assert final.gap_limit is None or final.ticks<=final.gap_limit
        if crosscheck:
            expected = direct(conservative,state,reserve-overhead,objective)
            assert final.chunks==expected,(seed,state,nominal,proposal,final,expected,overhead)
        clipped += int(final.chunks!=proposal.chunks)
        done = []
        for k in final.emissions:
            counts[k] += 1
            if counts[k]==lengths[k]:
                done.append(k)
        ctl.commit(final,scheduled=final.scheduled,emitted=final.emissions,
                   finished=done,elapsed_ticks=final.ticks,observed_blocks=final.blocks)
    assert counts==lengths
    return ctl.step,clipped


class OverheadTests(unittest.TestCase):
    def test_calendar(self):
        rng = Random(887123)
        for _ in range(400):
            case = sample(rng)
            case[3]['first_credit'] = rng.randrange(case[0].clock.fixed)
            compare(case)

    def test_steps(self):
        for i in range(100):
            run(1760+i)

    def test_required(self):
        ctl = Controller(Pacer(Guard(40,8,2),Clock(5,1,1),20),overhead_bound=5)
        with self.assertRaises(Unserviceable):
            ctl.enqueue(Request("x",10,2))
        ctl.enqueue(Request("x",8,2))
        action = ctl.prepare()
        with self.assertRaises(Drift):
            ctl.commit(action,scheduled=action.scheduled,emitted=action.emissions,finished=[])

    def test_bad_credit(self):
        p = Pacer(Guard(20,1,1))
        with self.assertRaises(ValueError):
            p.plan([],Request("x",2,3).stream(),first_credit=1)
        with self.assertRaises(ValueError):
            Controller.restore(p,Snapshot(0,(),(),0),overhead_bound=-1)


if __name__=='__main__':
    unittest.main()
