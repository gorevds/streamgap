"""Controls for the output ceiling and earliest block-overflow witness."""
from itertools import product
from random import Random
import unittest

from streamgap import Guard, Stream
from streamgap._integer import affine_through


def simulate(g, active, new, stops):
    prefix = emitted = first = 0
    for t in range(1, max(stops, default=0)+new.prompt+new.limit+1):
        slots = g.slots
        old = []
        for s, life in zip(active, stops):
            size = 0
            if t <= life:
                slots -= s.prompt if t==1 and not s.emitted else 1
                size = g.charge(s.prompt+s.emitted+t-g.lag)
            old.append(size)
        pages = 0
        if emitted < new.limit:
            prefix = min(new.prompt, prefix+slots)
            if prefix < new.prompt:
                pages = g.charge(new.prompt if g.reserve_prompt else prefix)
            else:
                first = first or t
                emitted += 1
                pages = g.charge(new.prompt+emitted-g.lag)
        total = pages+sum(old)
        if total > g.blocks:
            return t,tuple(old),prefix,first,emitted,pages,total
    return None


def check(g, active, new, full=True):
    witness = g.conflict(active,new)
    accept = g.decide(active,new).accepted
    assert (witness is None)==accept, (g,active,new,witness)
    cap = g.ceiling(active,new.prompt,new.limit)
    assert (cap==new.limit)==accept
    for k in (cap,cap+1):
        if 1<=k<=new.limit:
            assert g.decide(active,Stream(new.prompt,k)).accepted==(k==cap)
    if full:
        first = None
        for lives in product(*(range(1,s.limit-s.emitted+1) for s in active)):
            row = simulate(g,active,new,lives)
            if row:
                first = row[0] if first is None else min(first,row[0])
        assert (witness.step if witness else None)==first, (g,active,new,witness,first)
    if not witness:
        return 'fit'
    assert all(1<=k<=s.limit-s.emitted for k,s in zip(witness.older_lifetimes,active))
    row = simulate(g,active,new,witness.older_lifetimes)
    w = witness
    assert row==(w.step,w.older_blocks,w.prefilled,w.first if w.emitted else 0,
                 w.emitted,w.candidate_blocks,w.required_blocks), (g,active,new,w,row)
    assert w.shortfall == w.required_blocks-g.blocks > 0
    if w.step < w.first:
        return 'partial'
    if w.candidate_blocks == 0:
        return 'old-only'
    return 'joint'


def generate(rng,large=False):
    a = rng.randrange(16 if large else 5)
    b = rng.randint(1,128 if large else 6)
    r = 2000 if large else 8
    active = []
    for _ in range(a):
        e = rng.choice([0,1,1,rng.randint(1,r)])
        active.append(Stream(rng.randint(1,r),e+rng.randint(1,r if large else 4),e))
    slots = sum(s.prompt if not s.emitted else 1 for s in active)+rng.randint(1,r)
    new = Stream(rng.randint(1,4*r),rng.randint(1,r))
    pool = b*rng.randint(1, 1+(a+3)*(r+b)//b*2)
    g = Guard(pool,slots,a+1,b,rng.randrange(2),rng.choice([True,False]))
    return g,active,new


class DiagnosticTests(unittest.TestCase):
    def test_inversion(self):
        rng = Random(442)
        for _ in range(4000):
            b = rng.randint(1,70)
            a = [rng.randrange(100) for _ in range(rng.randrange(16))]
            x = rng.randint(-200,200)
            rate = rng.randint(0 if a else 1,140)
            f = rng.randint(0,800)
            end = affine_through(b,a,x,rate,f)
            for t,ok in ((end,True),(end+1,False)):
                cost = sum((k+t+b-1)//b for k in a)+(x+rate*t+b-1)//b
                self.assertEqual(cost <= f,ok)

    def test_all_stops(self):
        rng = Random(177)
        for _ in range(800):
            check(*generate(rng))

    def test_large_numbers(self):
        n = 10**80
        g = Guard(n+4,2,2,1,0,False)
        s = Stream(1,n,1)
        new = Stream(n+1,3)
        w = g.conflict([s],new)
        self.assertEqual(w.step,(n+2)//2+1)
        self.assertEqual(g.ceiling([s],new.prompt,n),0)
        self.assertEqual(Guard(n,3,3).ceiling([],1,n*n),n-1)
        with self.assertRaises(ValueError):
            Guard(100,1,1).conflict([s],new)

    def test_concrete(self):
        g = Guard(64,8,3,16,1)
        old = [Stream(27,7,1),Stream(1,3,1)]
        w = g.conflict(old,Stream(13,5))
        self.assertEqual((w.step,w.older_lifetimes,w.older_blocks,w.emitted,
                          w.candidate_blocks,w.shortfall),(6,(6,1),(3,0),5,2,1))


if __name__ == '__main__':
    unittest.main()
