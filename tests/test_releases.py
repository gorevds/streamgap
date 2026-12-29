"""Check all possible waiting times against independent old-stop enumeration."""
from random import Random
import unittest

from streamgap import Guard, Stream, Window, UnsafeCohort
from test_guard import oracle


def compare(rng,brute):
    n = rng.randint(0,4 if brute else 12)
    slots = max(1,n+rng.randint(0,6))
    seq = max(1,n+rng.randint(0,4))
    b = rng.randint(1,8)
    g = Guard(b*rng.randint(1,4+10*n),slots,seq,b,rng.randrange(2),
              rng.choice([False,True]))
    old = [Stream(rng.randint(1,12),e+rng.randint(1,4 if brute else 24),e)
           for e in rng.choices((1,2,3,7),k=n)]
    new = Stream(rng.randint(1,22),rng.randint(1,18))
    end = max((s.limit-s.emitted for s in old),default=0)+2
    unsafe = any(sum(g.charge(s.prompt+s.emitted+t-g.lag) for s in old
                     if s.limit-s.emitted>=t)>g.blocks for t in range(1,end+1))
    try:
        windows = g.releases(old,new)
    except UnsafeCohort:
        assert unsafe
        return 'unsafe'
    assert not unsafe
    assert len(windows)<=n+1
    assert all(w.last is not None and w.last+1<v.first for w,v in zip(windows,windows[1:]))
    if windows:
        assert windows[-1].last is None and windows[-1].first<end
    observed = [k for k in range(1,end+1) if any(w.contains(k) for w in windows)]
    expected = []
    for delay in range(end):
        cohort = [Stream(s.prompt,s.limit,s.emitted+delay)
                  for s in old if s.limit-s.emitted>delay]
        if len(cohort)==min(g.slots,g.sequences):
            continue
        if brute:
            fit = oracle(g,cohort,new)[0] <= g.blocks
        else:
            fit = g.decide(cohort,new).accepted
        if fit:
            expected.append(delay+1)
    if observed!=expected:
        raise AssertionError((g,old,new,windows,expected))
    return 'empty' if not windows else 'multiple' if len(windows)>1 else 'single'


class ReleaseTests(unittest.TestCase):
    def test_explicit(self):
        for lag in (0,1):
            g = Guard(7 if not lag else 5,2,2,1,lag)
            self.assertEqual(g.releases([Stream(1,4,1)],Stream(1,2)),
                             (Window(1,1),Window(3,None)))
        with self.assertRaises(ValueError):
            Guard(10,4,4).releases([Stream(2,2)],Stream(1,1))

    def test_random(self):
        rng = Random(14772)
        for i in range(1500):
            compare(rng,i<200)

    def test_growing(self):
        for n in (1,3,5,50,500):
            d = [4]
            for i in range(1,n):
                d.append(d[-1]+max(4,(d[-1]+1)//(n-i)+1))
            x = [(n-i-1)*(d[i+1]-d[i])-d[i] for i in range(n-1)]+[2]
            g = Guard(d[-1]+4,max(n+1,sum(x)-n),n+1)
            old = [Stream(xi-1,di+1,1) for xi,di in zip(x,d)]
            windows = g.releases(old,Stream(1,2))
            self.assertEqual(len(windows),n+1)
            self.assertEqual([w.last for w in windows],[t-2 for t in d]+[None])

    def test_separation_and_spent(self):
        n = 10**60
        g = Guard(32*n+32,4,4,16,1)
        active = [Stream(32*n-31,16,1),Stream(2,32*n+31,1),Stream(1,15,1)]
        self.assertEqual(g.releases(active,Stream(16,16*n)),(Window(32*n+31,None),))
        g = Guard(35,4,2)
        first = Stream(20,7)
        self.assertTrue(g.decide([first],Stream(2,4),spent=2).accepted)
        self.assertEqual(g.ceiling([first],2,10,spent=2),6)
        self.assertIsNone(g.conflict([first],Stream(2,6),spent=2))
        self.assertIsNotNone(g.conflict([first],Stream(2,7),spent=2))
        with self.assertRaises(ValueError):
            g.decide([first],Stream(3,3),spent=0)


if __name__=='__main__':
    unittest.main()
