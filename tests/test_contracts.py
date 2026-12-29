"""Dynamic arrivals, refusals, withdrawals, cancellations and checkpoints."""
from dataclasses import replace
from random import Random
import unittest

from streamgap import (BudgetShortfall, Clock, DeadlineQueue, DeadlineState, Drift, Guard,
                       Offer, Pacer, Request, Snapshot, UnsafeCohort)


def trial(rng):
    g=Guard(rng.randrange(16,54),rng.randint(2,10),rng.randint(1,6),
            rng.choice((1,2,4)),rng.randrange(2),rng.choice((True,False)))
    c=Clock(rng.randint(1,8),rng.randrange(5),rng.randrange(4),rng.randrange(5))
    p=Pacer(g,c,rng.choice((None,rng.randint(10,140))))
    q=DeadlineQueue(p,discard_limit=rng.choice((0,1,6,None)))
    ids=[str(i) for i in range(rng.randint(5,18))]
    due={}
    caps={}
    eos={}
    counts={}
    removed={}
    live={}
    queued=[]
    h=t=prefix=admits=no=maybe=abort=restores=trim=0
    while ids or q:
        if ids and (not q or rng.random()<0.34):
            candidates=[]
            for _ in range(min(len(ids),rng.randint(1,3))):
                job=Request(ids.pop(),rng.randint(1,10),rng.randint(1,9),
                            rng.choice((None,None,rng.randint(10,105))))
                candidates.append(Offer(job,rng.choice((None,rng.randint(1,14))),
                                         rng.choice((None,rng.randint(5,240)))))
            old=q.snapshot()
            plan=q.admit(candidates,max_nodes=rng.choice((1,12,100)))
            if plan.feasible:
                for x in candidates:
                    key=x.job.key
                    due[key]=(h+x.first_steps if x.first_steps else None,
                              t+x.first_ticks if x.first_ticks else None)
                    caps[key]=x.job
                    eos[key]=rng.randint(1,x.job.limit)
                    counts[key]=removed[key]=0
                    queued.append(key)
                    admits+=1
            else:
                assert old==q.snapshot()
                no+=int(plan.feasible is False)
                maybe+=int(plan.feasible is None)
        if not q:
            continue
        if rng.random()<0.1 and len(q)>1:
            key=rng.choice(list(live)+queued)
            if key in live:
                del live[key]
            else:
                if key==queued[0]:
                    prefix=0
                queued.remove(key)
            q.cancel(key)
            abort+=1
        before=q.snapshot()
        assert tuple(r.key for r in before.worker.queue)==tuple(queued)
        assert before.worker.active==tuple((caps[k],live[k]) for k in live)
        assert q.ticks==t and q.step==h and prefix==before.worker.prefilled
        assert before.worker.discarded==(removed[queued[0]] if queued else 0)
        for k,r,s in zip(queued,before.first_steps,before.first_ticks):
            assert (None if r is None else h+r,None if s is None else t+s)==due[k]
        if rng.random()<0.1:
            q=DeadlineQueue.restore(p,before,max_nodes=None)
            assert q.snapshot()==before
            restores+=1
        d=q.prepare()
        assert d is q.prepare() and d.decoders==tuple(live)
        if rng.randrange(6)==0:
            q.discard(d)
            assert q.snapshot()==before
            assert d==q.prepare()
            d=q.prepare()
        ack={}
        if d.trim:
            key,n=d.trim
            assert key==queued[0] and 0<n<=prefix
            prefix-=n
            ack[key]=n
            removed[key]+=n
            trim+=1
            assert before.worker.discard_limit is None or removed[key]<=before.worker.discard_limit
        cost=c.cost(sum(k for _,k in d.chunks),
                    sum(caps[k].prompt+e-g.lag for k,e in live.items()),len(live))
        assert cost==d.ticks
        assert not live or p.gap_ticks is None or cost<=p.gap_ticks
        assert all(caps[k].deadline is None or cost<=caps[k].deadline for k in live)
        h+=1
        charged=sum(g.charge(caps[k].prompt+e+1-g.lag) for k,e in live.items())
        launches=[]; first=[]
        for key,n in d.chunks:
            assert key==queued[0]
            if not prefix:
                launches.append(key)
            prefix+=n
            assert 0<prefix<=caps[key].prompt
            if prefix==caps[key].prompt:
                prefix=0
                first.append(queued.pop(0))
                step,ticks=due[key]
                assert (step is None or h<=step) and (ticks is None or t+cost<=ticks)
                charged+=g.charge(caps[key].prompt+1-g.lag)
        assert d.launch==tuple(launches) and d.first==tuple(first)
        if prefix:
            charged+=g.charge(caps[queued[0]].prompt if g.reserve_prompt else prefix)
        assert charged==d.blocks<=g.blocks and d.token_budget<=g.slots
        assert len(live)+len(first)+int(bool(prefix))<=g.sequences
        elapsed=rng.randint(1,cost)
        t+=elapsed
        ended=[]
        for key in list(live)+first:
            counts[key]+=1
            if counts[key]==eos[key]:
                ended.append(key)
                live.pop(key,None)
            else:
                live[key]=counts[key]
        q.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=ended,
                 observed_blocks=charged,discarded=ack,elapsed_ticks=elapsed)
    assert not queued and not live and q.prepare() is None
    return dict(steps=h,admitted=admits,rejected_groups=no,unknown_groups=maybe,
                cancelled=abort,restored=restores,trimmed=trim)


class ContractTests(unittest.TestCase):
    def test_dynamic(self):
        rng=Random(6012)
        for _ in range(75):
            trial(rng)

    def test_checkpoint(self):
        p=Pacer(Guard(32784,16384,3,16,1))
        state=DeadlineState(Snapshot(2,((Request("X",1,8192),2),),
                    (Request("A",16384,8193),Request("B",16382,1)),1,1),
                    2,(None,2),(None,None))
        with self.assertRaises(BudgetShortfall):
            DeadlineQueue.restore(p,state,max_nodes=2)
        with self.assertRaises(UnsafeCohort):
            DeadlineQueue.restore(p,replace(state,first_steps=(1,2)))
        q=DeadlineQueue.restore(p,state)
        self.assertEqual(q.prepare().chunks,(('A',16382),))
        d=q.prepare()
        q.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=[])
        self.assertEqual(q.prepare().chunks,(('A',1),('B',16382)))

    def test_atomic(self):
        p=Pacer(Guard(100,6,6),Clock(10,4,1,1),80)
        q=DeadlineQueue(p)
        yes=q.admit([Offer(Request("a",2,3),1,18)])
        self.assertTrue(yes.feasible)
        before=q.snapshot()
        for limit in (0,100):
            no=q.admit([Offer(Request("b",2,2),1)],max_nodes=limit)
            self.assertIs(no.feasible,None if limit==0 else False)
            self.assertEqual(before,q.snapshot())
        self.assertEqual(q.prepare().ticks,18)
        with self.assertRaises(RuntimeError):
            q.admit([])
        with self.assertRaises(Drift):
            q.commit(q.prepare(),scheduled={},emitted=[],finished=[])

    def test_trim_before_relaunch(self):
        p=Pacer(Guard(3,3,2,1,1,False))
        x,y=Request("x",1,3),Request("y",2,1)
        state=DeadlineState(Snapshot(1,((x,1),),(y,),1,1),
                            1,(4,),(4,))
        q=DeadlineQueue.restore(p,state)
        q.cancel("x")
        d=q.prepare()
        self.assertEqual(d.trim,("y",1))
        self.assertEqual(d.launch,("y",))
        self.assertEqual(d.first,("y",))
        q.commit(d,scheduled={"y":2},emitted=["y"],finished=["y"],discarded={"y":1})
        self.assertEqual(q.ticks,2)
        self.assertFalse(q)

    def test_idle_jump(self):
        d=10**30
        q=DeadlineQueue(Pacer(Guard(d+1,1,1)))
        self.assertTrue(q.admit([Offer(Request("x",1,d)),Offer(Request("z",1,1))]).feasible)
        x=q.prepare()
        q.commit(x,scheduled=x.scheduled,emitted=x.emissions,finished=["x"])
        self.assertEqual(q.prepare().first,("z",))
        self.assertEqual(q.prepare().step,2)


if __name__=="__main__":
    unittest.main()
