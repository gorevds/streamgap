"""Interleavings of trusted planning copies with the real worker."""
import copy
import pickle
import unittest

from streamgap import (Clock,DeadlineQueue,Drift,Guard,Offer,Pacer,Request)


def send(q,early=(),charge=0,elapsed=None):
    cmd=q.prepare()
    if charge:
        cmd=q.reserve_time(cmd,charge)
    done=[k for k in cmd.emissions
          if k in early or q._core._live.get(k,0)+1==q._core._jobs[k].limit]
    q.commit(cmd,scheduled=cmd.scheduled,emitted=cmd.emissions,finished=done,
             elapsed_ticks=elapsed,discarded=dict([cmd.trim]) if cmd.trim else {})
    return cmd


def stand():
    p=Pacer(Guard(1000,8,6),Clock(10,1,1,1),50)
    q=DeadlineQueue(p)
    assert q.admit([Offer(Request("a",2,4),first_ticks=22)]).feasible
    return q


def offer(t=50,h=4):
    return Offer(Request("b",5,8),first_ticks=t,first_steps=h)


class ForecastTest(unittest.TestCase):
    def test_identity_and_boundaries(self):
        for cohort in (True,False):
            q=stand()
            before=q.snapshot()
            draft=q.forecast((offer(),))
            # Trusted copies may be transferred between local processes.
            result=pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(draft)).solve(use_cohort=cohort)))
            self.assertTrue(result.ready)
            self.assertEqual(q.snapshot(),before)
            self.assertEqual(q.install(result).reason,"early")
            self.assertEqual(stand().install(result).reason,"stale")
            send(q)
            self.assertTrue(q.install(result).installed)
            self.assertEqual(q.install(result).reason,"stale")
            self.assertEqual(q.snapshot().first_ticks,(38,))
            self.assertEqual(q.snapshot().first_steps,(3,))
            while q:
                send(q)

    def test_missed_and_aborted(self):
        q=stand()
        cand=q.forecast([offer()]).solve()
        send(q)
        send(q)
        b=q.snapshot()
        self.assertEqual(q.install(cand).reason,"late")
        self.assertEqual(q.snapshot(),b)
        q=stand()
        task=q.forecast([offer()])
        q.cancel("a")
        q.admit([Offer(Request("a",2,4),first_ticks=22)])
        send(q)
        self.assertEqual(q.install(task.solve()).reason,"stale")

    def test_sibling(self):
        q=stand()
        a=q.forecast([offer()],after=0)
        b=q.forecast([offer()],after=0)
        self.assertTrue(q.install(a.solve()).installed)
        self.assertEqual(q.install(b.solve()).reason,"stale")
        self.assertEqual(q.queued,2)

    def test_full_path_only(self):
        q=stand()
        self.assertEqual(q.forecast([offer(12)]).solve().reason,"projected_expiry")
        self.assertEqual(q.forecast([offer(h=1)]).solve().reason,"projected_expiry")
        self.assertEqual(q.forecast([offer()],after=5).solve().reason,"drained")
        result=q.forecast([offer()]).solve(max_nodes=0)
        self.assertFalse(result.ready)
        self.assertEqual(q.install(result).reason,"no_plan")
        result=q.forecast([offer()]).solve()
        send(q,early=["a"])
        self.assertFalse(q)
        self.assertTrue(q.install(result).installed)
        self.assertEqual(send(q).decoders,())
        self.assertEqual(q.ticks,27)

    def test_extra_charge_and_slower_step(self):
        q=stand()
        a=q.forecast([offer(32)]).solve()
        self.assertTrue(a.ready)
        send(q,charge=2)
        b=q.snapshot()
        self.assertEqual(q.install(a).reason,"first_deadline")
        self.assertEqual(q.snapshot(),b)
        q=stand()
        a=q.forecast([offer(35)]).solve()
        send(q)
        d=q.reserve_time(q.prepare(),3)
        q.discard(d)
        self.assertEqual(q.install(a,extra_ticks=2).reason,"first_deadline")
        self.assertEqual(q.reserved_ticks,3)
        self.assertTrue(q.install(a,extra_ticks=1).installed)
        self.assertEqual(q.reserved_ticks,4)
        self.assertEqual(send(q).ticks,23)
        self.assertEqual(q.ticks,35)

    def test_gap_budget(self):
        q=stand()
        a=q.forecast([offer(1000)]).solve()
        send(q)
        self.assertEqual(q.install(a,extra_ticks=32).reason,"gap_deadline")
        self.assertTrue(q.install(a,extra_ticks=31).installed)
        self.assertEqual(send(q).ticks,50)

    def test_projected_idle_erasure(self):
        # The old cohort solver postpones b to step three. After a stops,
        # the worker erases an empty step. An earlier first emission
        # cannot be treated as an absent decoder on the new schedule.
        q=DeadlineQueue(Pacer(Guard(100,4,4)))
        q.admit([Offer(Request("a",1,5))])
        send(q)
        self.assertTrue(q.admit_cohort([Offer(Request("b",1,5),first_steps=3)]).feasible)
        a=q.forecast([Offer(Request("c",1,5),first_steps=6)],after=2).solve()
        self.assertTrue(a.ready)
        send(q,early=["a"])
        self.assertEqual(send(q).first,("b",))
        self.assertEqual(q.install(a).reason,"different_prefix")

    def test_pending_and_drift(self):
        q=stand()
        a=q.forecast([offer()],after=0).solve()
        d=q.prepare()
        with self.assertRaises(RuntimeError):
            q.install(a)
        with self.assertRaises(RuntimeError):
            q.forecast([offer()])
        with self.assertRaises(Drift):
            q.commit(d,scheduled={},emitted=[],finished=[])
        with self.assertRaises(Drift):
            q.install(a)

    def test_emptied(self):
        q=stand()
        x=q.forecast([offer(65,h=5)],after=3).solve()
        self.assertTrue(x.ready)
        self.assertEqual(q.install_idle(x,idle_ticks=0).reason,"busy")
        send(q,early=["a"])
        self.assertEqual(q.install(x).reason,"early")
        # Compare two distinct timelines from the same boundary.
        later=copy.deepcopy(q)
        self.assertEqual(later.install_idle(x,idle_ticks=36).reason,"first_deadline")
        self.assertFalse(later)
        self.assertFalse(q)
        self.assertTrue(q.install_idle(x,idle_ticks=9,extra_ticks=3).installed)
        self.assertEqual(q.reserved_ticks,12)
        self.assertEqual(send(q).ticks,27)
        self.assertEqual(q.ticks,39)

    def test_idle_remove_projected_queue(self):
        q=DeadlineQueue(Pacer(Guard(100,4,4)))
        q.admit([Offer(Request("a",1,5))])
        send(q)
        q.admit_cohort([Offer(Request("b",1,5),first_steps=4)])
        x=q.forecast([Offer(Request("c",1,5),first_steps=7)],after=3).solve()
        self.assertTrue(x.ready)
        self.assertEqual(len(x._worker.queue),1)
        send(q,early=["a"])
        send(q,early=["b"])
        self.assertFalse(q)
        self.assertTrue(q.install_idle(x,idle_ticks=0).installed)
        self.assertEqual(send(q).first,("c",))

    def test_input(self):
        q=stand()
        for bad in (-1,True,1.0):
            with self.assertRaises((ValueError,TypeError)):
                q.forecast([],after=bad)
        with self.assertRaises(ValueError):
            q.forecast([offer(),offer()])
        with self.assertRaises(ValueError):
            q.forecast([Offer(Request("a",1,1))])
        with self.assertRaises(TypeError):
            q.forecast(["b"])
        with self.assertRaises(ValueError):
            q.forecast([]).solve(earliest=True)
        with self.assertRaises(TypeError):
            q.install(object())


if __name__=="__main__":
    unittest.main()
