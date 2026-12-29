"""Reconcile checkpointed rolling control with the event-driven queue."""
from dataclasses import replace
from random import Random
import unittest

from streamgap import (Arrival, Clock, Controller, Drift, Guard, Pacer, Request,
                       Service, Stream, preview, reclaim_replay, replay)


def source(k,early):
    d=8*k+4
    g=Guard(16*(k+4),16*k+1,4,16,1)
    data=[Arrival(0,15,d+1,d+1),Arrival(0,13,d+1,d+1),
          Arrival(0,16,3,3-int(early)),Arrival(1,16*k,2,2)]
    return g,data


def worker(rows,g,c,gap,quota,share,*,overhead=0,seed=50):
    rng=Random(seed)
    pacer=Pacer(g,c,gap)
    ctl=Controller(pacer,discard_limit=quota,share_extra=share,overhead_bound=overhead)
    idx=peak=now=drops=work=changes=0
    count=[0]*len(rows)
    history=[[None,0,0,0,0] for r in rows]
    removed=[0]*len(rows)
    while idx<len(rows) or ctl:
        if not ctl:
            now=max(now,rows[idx].at)
        while idx<len(rows) and rows[idx].at<=now:
            r=rows[idx]
            ctl.enqueue(Request(str(idx),r.prompt,r.limit))
            idx+=1
        state=ctl.snapshot()
        assert state.discard_limit==quota and state.share_extra==share
        assert state.discarded==(removed[int(state.queue[0].key)] if state.queue else 0)
        if state.discarded or rng.randrange(8)==0:
            ctl=Controller.restore(pacer,state,overhead_bound=overhead)
            assert ctl.snapshot()==state
        d=ctl.prepare()
        if rng.randrange(10)==0:
            ctl.discard(d)
            assert state==ctl.snapshot()
            assert d==ctl.prepare()
            d=ctl.prepare()
        if overhead:
            amt=rng.randrange(1+overhead)
            old=d
            d=ctl.tighten(d,overhead_ticks=amt)
            assert old.provisional and not d.provisional
            assert d.overhead_ticks==amt
            changes+=int(d.chunks!=old.chunks)
        ack={}
        if d.trim:
            key,amount=d.trim
            assert not count[int(key)]
            assert key==state.queue[0].key and 0<amount<=state.prefilled
            assert not g.reserve_prompt or amount==state.prefilled
            drops+=1
            ack[key]=amount
            removed[int(key)]+=amount
        for key in d.launch:
            i=int(key)
            if history[i][0] is None:
                history[i][0]=now-rows[i].at
        peak=max(peak,d.blocks)
        work+=d.token_budget
        now+=d.ticks
        if gap and d.decoders:
            assert d.ticks<=gap
        ended=[]
        for key in d.emissions:
            i=int(key)
            h=history[i]
            if count[i]:
                h[3]=max(h[3],d.ticks)
            else:
                h[1]=now-rows[i].at
                h[4]=d.step
            count[i]+=1
            if count[i]==rows[i].outputs:
                h[2]=now-rows[i].at
                ended.append(key)
        ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=ended,
                   discarded=ack,elapsed_ticks=d.ticks,observed_blocks=d.minimum_blocks)
    assert count==[r.outputs for r in rows]
    assert quota is None or all(x<=quota for x in removed)
    if not overhead:
        x=reclaim_replay(rows,g,c,gap_ticks=gap,discard_limit=quota,share_extra=share)
        assert tuple(Service(*one) for one in history)==x.services
        assert tuple(removed)==x.discarded
        assert (now,ctl.step,peak,work,drops)==(x.end_ticks,x.steps,x.peak_blocks,x.slots_used,x.drops)
    return (ctl.step,drops,sum(removed),changes)


class ReclaimTests(unittest.TestCase):
    def test_one_token(self):
        for k in (4,16,1024,10**18):
            for early in (False,True):
                g,data=source(k,early)
                for whole in (False,True):
                    guard=replace(g,reserve_prompt=whole)
                    x=reclaim_replay(data,guard,discard_limit=1)
                    self.assertEqual(x.services[-1].first,2 if early else 8*k+5)
                    self.assertEqual(x.discarded[-1],1-int(early))
                    self.assertEqual(replay(data,guard).services[-1].first,8*k+5)
                    self.assertLess(x.intervals,10)

    def test_trim_acknowledgement(self):
        g,rows=source(4,False)
        p=Pacer(g)
        ctl=Controller(p,discard_limit=1)
        for i,r in enumerate(rows):
            ctl.enqueue(Request(str(i),r.prompt,r.limit))
        for _ in range(2):
            d=ctl.prepare()
            ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=[])
        old=ctl.snapshot()
        self.assertEqual(old.prefilled,1)
        ctl=Controller.restore(p,old)
        d=ctl.prepare()
        self.assertEqual(d.trim,("3",1))
        with self.assertRaises(Drift):
            ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=["2"])
        ctl=Controller.restore(p,old)
        d=ctl.prepare()
        ctl.commit(d,scheduled=d.scheduled,emitted=d.emissions,finished=["2"],discarded={"3":1})
        state=ctl.snapshot()
        self.assertEqual(state.discarded,1)
        self.assertEqual(state.prefilled,0)
        with self.assertRaises(ValueError):
            Controller.restore(p,replace(state,discarded=2))
        ctl.cancel("3")
        self.assertEqual(ctl.snapshot().discarded,0)

    def test_bounded_clock(self):
        g,rows=source(4,True)
        c=Clock(10,4,1,1)
        for quota in (0,1,16,None):
            for flag in (True,False):
                worker(rows,g,c,450,quota,flag)
                worker(rows,g,c,450,quota,flag,overhead=110)

    def test_time_projection(self):
        g,rows=source(4,True)
        active=[Stream(r.prompt,r.limit,1) for r in rows[:-1]]
        clock=Clock(10,4)
        head=Stream(64,2)
        p=Pacer(g,clock)
        unlimited=preview(p,active,head,discard_limit=None)
        best=unlimited.best_ticks
        self.assertIsNone(preview(p,active,head,first_ticks=best-1).action)
        for tokens in (0,1,15,32):
            plan=preview(p,active,head,first_ticks=best+4*tokens,discard_limit=None)
            self.assertEqual(plan.action.chunk,tokens)
            self.assertEqual(plan.fixed_chunk(),0)
        self.assertLessEqual(unlimited.action.chunk,g.slots)

    def test_options(self):
        g=Guard(15,4,3)
        with self.assertRaises(ValueError):
            Controller(Pacer(g),objective="ticks",discard_limit=None)
        with self.assertRaises(TypeError):
            reclaim_replay([],g,share_extra=1)
        with self.assertRaises(ValueError):
            reclaim_replay([],g,discard_limit=-1)
        self.assertEqual(reclaim_replay([],g).summary()['discarded'],0)


if __name__=="__main__":
    unittest.main()
