"""Brute-force independent end times and compare against the endpoint test."""
import itertools
import random
import unittest

from streamgap import Guard, Stream


def oracle(g, active, new):
    # No capacity checks here. Measure the physical demand of uninterrupted service.
    peak = 0
    witnesses = set()
    starts = set()
    for lengths in itertools.product(*(range(1,s.limit-s.emitted+1) for s in active)):
        done = progress = 0
        for t in range(1, max(lengths, default=0)+new.prompt+new.limit+1):
            slots = g.slots
            blocks = 0
            for s, life in zip(active, lengths):
                if life >= t:
                    slots -= s.prompt if t==1 and not s.emitted else 1
                    blocks += g.charge(s.prompt+s.emitted+t-g.lag)
            if done < new.limit:
                progress = min(new.prompt,progress+slots)
                if progress == new.prompt:
                    if not done:
                        starts.add(t)
                    done += 1
                    length = new.prompt+done-g.lag
                else:
                    length = new.prompt if g.reserve_prompt else progress
                blocks += g.charge(length)
            if not blocks:
                break
            if blocks > peak:
                peak = blocks
                witnesses.clear()
            if blocks == peak:
                witnesses.add(t)
    return peak, witnesses, min(starts), max(starts)


class GuardTests(unittest.TestCase):
    def test_exact_oracle(self):
        rng = random.Random(180)
        for n in range(5):
            for _ in range(110):
                active = [Stream(rng.randint(1,7),e+rng.randint(1,5),e)
                          for e in rng.choices([0,1,2],k=n)]
                c = sum(s.prompt if not s.emitted else 1 for s in active)+rng.randint(1,4)
                cand = Stream(rng.randint(1,28),rng.randint(1,8))
                for lag,full in itertools.product((0,1),(False,True)):
                    g = Guard(rng.randint(12,75),c,n+1,rng.randint(1,6),lag,full)
                    peak,steps,lo,hi = oracle(g,active,cand)
                    d = g.decide(active,cand)
                    self.assertEqual((peak,lo,hi),(d.peak_blocks,d.earliest,d.latest))
                    self.assertIn(d.peak_step,steps)
                    self.assertEqual(d.accepted,peak<=g.blocks)
                    ok = [g.decide(active,Stream(cand.prompt,j)).accepted
                          for j in range(1,cand.limit+1)]
                    self.assertEqual(ok,sorted(ok, reverse=True))
                    self.assertEqual(sum(ok),g.ceiling(active,cand.prompt,cand.limit))

    def test_boundaries(self):
        g=Guard(15,4,3,4)
        self.assertEqual(g.blocks,3)
        self.assertEqual(g.ceiling([],3,20),9)
        self.assertFalse(g.decide([Stream(4,2)],Stream(2,3)).accepted)
        self.assertEqual(g.ceiling([Stream(1,2,1)]*3,2,4),0)
        self.assertEqual(Guard(8,2,3,4,1).ceiling([],8,1),1)
        self.assertEqual(Guard(8,2,3,4,0).ceiling([],8,1),0)
        with self.assertRaises(ValueError):
            g.decide([Stream(5,2)],Stream(1,1))
        with self.assertRaises(ValueError):
            g.decide([],Stream(1,2,1))
        with self.assertRaises(ValueError):
            Stream(4,1,1)
        for keyword in ('memory','slots','block','sequences'):
            config=dict(memory=16,slots=4,block=4,sequences=3)
            config[keyword]=False
            with self.assertRaises(TypeError):
                Guard(**config)

    def test_large_numbers(self):
        n=10**30
        d=Guard(4*n,4,3).decide([Stream(1,n,1)],Stream(3*n,1))
        self.assertFalse(d.accepted)
        self.assertEqual(d.peak_blocks,4*n+1)
        self.assertEqual(d.latest,n)

    def test_early_eos_page_crossing(self):
        old = [Stream(27,7,1),Stream(1,3,1)]
        g=Guard(64,8,3,16,1)
        d=g.decide(old,Stream(13,5))
        self.assertEqual((d.earliest,d.latest,d.peak_blocks,d.peak_step),(2,3,5,6))
        self.assertFalse(d.accepted)
        self.assertEqual(g.ceiling(old,13,5),4)
        self.assertTrue(g.decide(old,Stream(13,4)).accepted)

    def test_batch(self):
        g=Guard(100,5,4)
        self.assertEqual(len(g.batch([], [Stream(2,2)]*5)),3)
        decisions=g.batch([Stream(1,2,1)], [Stream(4,2),Stream(2,1),Stream(1,1)])
        self.assertEqual([d.reason for d in decisions],['accept','concurrency'])
        with self.assertRaises(ValueError):
            g.batch([Stream(4,2)], [Stream(1,2)])
        from streamgap.__main__ import evaluate
        snap={"guard":{"memory":64,"slots":8,"sequences":3,"block":16,"lag":1},
              "active":[{"prompt":27,"limit":7,"emitted":1},
                        {"prompt":1,"limit":3,"emitted":1}],
              "waiting":[{"prompt":13,"limit":5}]}
        result=evaluate(snap)
        self.assertEqual(result["release_count"],0)
        self.assertEqual(result["limit_if_renegotiated"],4)
        self.assertEqual(snap["waiting"][0]["limit"],5)
