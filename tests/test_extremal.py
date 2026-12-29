"""Attainment of the component bounds and the waiting separation."""
import unittest

from streamgap import Clock, Guard, Pacer, Stream, Window


def components(n, timed):
    d = [4]
    for i in range(1,n):
        d.append(d[-1]+max(4, (d[-1]+1)//(n-i)+1))
    x = [(n-i-1)*(d[i+1]-d[i])-d[i]+int(timed) for i in range(n-1)]+[2]
    active = [Stream(xi-1,di+1,1) for xi,di in zip(x,d)]
    q = d[-1]+n+5 if timed else d[-1]+4
    g = Guard(q,max(n+1,sum(x)-n),n+1)
    if timed:
        pacer, new = Pacer(g,Clock(1,3,1),d[-1]+4), Stream(1,3)
        lost = sorted(d+[t-2 for t in d])
    else:
        pacer, new = Pacer(g), Stream(1,2)
        lost = [t-1 for t in d]
    windows = tuple(Window(t+1,v-1) for t,v in zip([0]+lost,lost))
    return pacer.plan(active,new), windows+(Window(lost[-1]+1,None),)


class ExtremalTests(unittest.TestCase):
    def test_components(self):
        for n in (1,2,3,5,16,30,512):
            for timed in (False,True):
                plan, expected = components(n,timed)
                self.assertEqual(len(plan.windows),n*(1+timed)+1)
                self.assertEqual(plan.windows,expected)

    def test_separation(self):
        for m in (1,2,8,64,10**40):
            for full in (True,False):
                g = Guard(32*m+32,4,4,16,1,full)
                active = [Stream(32*m-31,16,1),Stream(2,32*m+31,1),Stream(1,15,1)]
                new = Stream(16,16*m)
                plan = Pacer(g).plan(active,new)
                self.assertEqual(plan.windows,(Window(15,15),Window(32*m+34,None)))
                self.assertEqual([plan.chunk(t) for t in range(1,16)],[1]*14+[2])
                self.assertFalse(g.decide(active,new).accepted)
                if m<=8:
                    for delay in range(1,32*m+30):
                        alive = [Stream(s.prompt,s.limit,1+delay) for s in active
                                 if s.limit>1+delay]
                        self.assertFalse(g.decide(alive,new).accepted)
                self.assertEqual(g.decide([],new).latest,4)


if __name__ == "__main__":
    unittest.main()
