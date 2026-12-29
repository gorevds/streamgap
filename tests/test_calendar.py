"""Small-state controls independent of the endpoint construction."""
from itertools import product
from random import Random
import unittest

from streamgap import Guard, Stream, Clock, Pacer, UnsafeCohort
from streamgap._integer import Pages, floor_sum


def brute(pacer, active, new, prefilled=0, deadlines=None, deadline=None,
          spent=None, lives=None, until=None, commands=None, stops=None, fix=None, first_credit=0):
    """Enumerate all retained prefix sizes. Compute continuations step by step.

    Store a representative for each reachable size preferring larger earlier
    chunks. Enumerate completion and all subsequent decodes at each step.
    Returns the times at which an uninterrupted continuation is possible.
    """
    g,clock=pacer.guard,pacer.clock
    p,o = new.prompt, new.limit if stops is None else stops
    if lives is None:
        lives=[s.limit-s.emitted for s in active]
    if until is None:
        until=max(lives,default=0)+p+2
    if spent is None:
        spent=sum(s.prompt for s in active if not s.emitted)
    if deadlines is None:
        deadlines=[None]*len(active)
    if prefilled:
        used=sum(g.charge(s.prompt+s.emitted-g.lag) for s in active)
        used+=g.charge(p if g.reserve_prompt else prefilled)
        if used>g.blocks or len(active)>=g.sequences:
            return None

    def commit(t, prefix, take, age):
        # age=0 means prompt completion; age=None means still waiting.
        demands=0
        n=K=dec=0
        P=take+(spent if t==1 else 0)
        targets=[]
        for i,s in enumerate(active):
            if t>lives[i]:
                continue
            n+=1
            demands+=g.charge(s.prompt+s.emitted+t-g.lag)
            if t>1 or s.emitted:
                dec+=1
                K+=s.prompt+s.emitted+t-1-g.lag
                targets.append(deadlines[i])
        if age is not None:
            n+=1
            demands+=g.charge(p+age+1-g.lag)
            if age:
                dec+=1
                K+=p+age-g.lag
                targets.append(deadline)
        elif prefix:
            n+=1
            demands+=g.charge(p if g.reserve_prompt else prefix)
        if dec:
            targets.append(pacer.gap_ticks)
        ticks=clock.fixed+clock.prefill*P+clock.decode*dec+clock.context*K
        if t==1:
            ticks-=first_credit
        if n>g.sequences or P+dec>g.slots or demands>g.blocks:
            return None
        if any(v is not None and ticks>v for v in targets):
            return None
        return ticks

    if any(commit(t,0,0,None) is None for t in range(1,max(lives,default=0)+1)):
        return None
    reachable={prefilled:((),0)}
    valid={}
    for t in range(1,until+1):
        more={}
        for prefix,(path,cost) in reachable.items():
            sizes=range(min(p-prefix,g.slots)+1)
            if commands is not None:
                sizes=[commands[t-1]]
            if fix is not None:
                earlier,available=fix
                if t<=len(earlier):
                    sizes=[earlier[t-1]]
                elif t==len(earlier)+1:
                    sizes=range(min(p-prefix,g.slots,available)+1)
            for delta in sizes:
                after=prefix+delta
                if after>p or (commands is not None and after==p and t<until):
                    continue
                ticks=commit(t,after,delta,0 if after==p else None)
                if ticks is None:
                    continue
                choice=(path+(delta,),cost+ticks)
                if after<p:
                    more[after]=max(more.get(after,choice),choice)
                elif all(commit(t+i,p,0,i) is not None for i in range(1,o)):
                    valid[t]=max(valid.get(t,choice),choice)
        reachable=more
    return valid


def sample(rng):
    n=rng.randrange(5)
    jobs=[Stream(rng.randint(1,8),e+rng.randint(1,7),e)
          for e in rng.choices((0,1,2,3),weights=(1,3,3,3),k=n)]
    pending=sum(s.emitted==0 for s in jobs)
    cost0=sum(s.prompt for s in jobs if not s.emitted)
    spent=rng.randint(pending,cost0) if cost0 else 0
    slots=max(1,n-pending+spent+rng.randint(0,5))
    g=Guard(rng.randint(8,70),slots,max(1,n+rng.randint(0,3)),rng.choice((1,2,3,4,7)),
            rng.randrange(2),rng.choice((True,False)))
    c=Clock(rng.randint(1,4),rng.randint(0,5),rng.randint(0,3),rng.randint(0,4))
    pacer=Pacer(g,c,rng.choice([None,None,rng.randint(6,115)]))
    new=Stream(rng.randint(1,11),rng.randint(1,9))
    carry=rng.randrange(new.prompt) if not pending and rng.randrange(4)==0 else 0
    opts=dict(prefilled=carry,spent=spent,deadline=rng.choice([None,rng.randint(5,70)]),
              deadlines=[rng.choice([None,None,rng.randint(6,115)]) for j in jobs])
    return pacer,jobs,new,opts


def compare(case, full_eos=False):
    p,jobs,new,opts=case
    exp=brute(p,jobs,new,**opts)
    try:
        plan=p.plan(jobs,new,**opts)
    except UnsafeCohort:
        if exp is not None:
            raise AssertionError(('unexpected reject',case,exp))
        return 'unsafe'
    if exp is None:
        raise AssertionError(('missed unsafe cohort',case,plan))
    end=max([s.limit-s.emitted for s in jobs]+[0])+new.prompt+2
    found=[t for t in range(1,end+1) if any(w.contains(t) for w in plan.windows)]
    if found!=list(exp):
        raise AssertionError(('windows',case,plan,exp))
    if not exp:
        assert not plan.feasible and plan.worst_ticks is None
        return plan.reason
    h=min(exp)
    assert plan.earliest==h
    cmd=tuple(plan.chunk(t) for t in range(1,h+1))
    if (cmd,plan.worst_ticks)!=exp[h]:
        raise AssertionError(('plan',case,plan,cmd,exp[h]))
    if plan.windows[-1].last is not None and end in exp:
        raise AssertionError(('tail',case,plan))
    if full_eos:
        for lives in product(*(range(1,s.limit-s.emitted+1) for s in jobs)):
            # An earlier end of the new stream only drops its last decodes.
            check=brute(p,jobs,new,**opts,until=h,commands=cmd,lives=lives)
            if h not in check or check[h][1]>plan.worst_ticks:
                raise AssertionError(('EOS',case,lives,check))
    return 'multi' if len(plan.windows)>1 else 'single'


class CalendarTests(unittest.TestCase):
    def test_floor_sum(self):
        for count,m,a,b in product(range(9),range(1,9),range(-8,9),range(-5,6)):
            self.assertEqual(floor_sum(count,m,a,b),sum((a*i+b)//m for i in range(count)))

    def test_page_sweep(self):
        rng=Random(81)
        for _ in range(140):
            block=rng.randint(1,38)
            bases=[rng.randrange(80) for _ in range(16)]
            pages=Pages(block,bases)
            for i,x in enumerate(bases):
                pages.insert(x)
                for k in (0,pages.base,rng.randint(1,800)):
                    t=pages.through(k)
                    for step,ok in ((t,True),(t+1,False)):
                        d=sum((v+step+block-1)//block for v in bases[:i+1])
                        self.assertEqual(pages.demand(step),d)
                        self.assertEqual(d<=k,ok)

    def test_oracle(self):
        rng=Random(33119)
        for i in range(1400):
            compare(sample(rng),full_eos=i<70)

    def test_early_eos(self):
        g=Guard(64,8,3,16,1)
        active=[Stream(27,7,1),Stream(1,3,1)]
        new=Stream(13,5)
        self.assertFalse(g.decide(active,new).accepted)
        p=Pacer(g)
        compare((p,active,new,{}),True)
        plan=p.plan(active,new)
        self.assertEqual(plan.earliest,3)
        self.assertEqual([plan.chunk(t) for t in range(1,5)],[6,6,1,0])

    def test_carried_prefix_without_a_spare_slot(self):
        for full in (False,True):
            p=Pacer(Guard(10,1,2,reserve_prompt=full))
            active=[Stream(1,2,1)]
            new=Stream(2,1)
            compare((p,active,new,dict(prefilled=1)),True)
            plan=p.plan(active,new,prefilled=1)
            self.assertEqual((plan.earliest,plan.chunk(),plan.chunk(2)),(2,0,1))

    def test_huge(self):
        n=10**36
        g=Guard(11*n,7,3,32,1)
        plan=Pacer(g,Clock(8,3,1,7),2*n).plan([Stream(1,n,1)],Stream(n,2))
        self.assertEqual(plan.earliest,(n+5)//6)
        self.assertEqual(plan.prefix(plan.earliest),n)
        self.assertEqual(plan.chunk(),6)
        self.assertEqual(plan.chunk(plan.earliest),n%6)
        # The two-stream decode at h+1 costs n+h+23, so the first
        # window ends at n-23. At h=n-1 the old decoder finishes.
        self.assertEqual(len(plan.windows),2)
        self.assertEqual(plan.windows[0].last,n-23)
        self.assertEqual(plan.windows[1].first,n-1)
        self.assertIsNone(plan.windows[1].last)

    def test_rejections(self):
        p=Pacer(Guard(8,3,3),Clock(1,2,1),6)
        self.assertEqual(p.plan([],Stream(6,2)).reason,"individual_time")
        self.assertEqual(p.plan([],Stream(7,2)).reason,"individual_memory")
        with self.assertRaises(UnsafeCohort):
            p.plan([Stream(7,2,1)],Stream(1,1))
        with self.assertRaises(ValueError):
            p.plan([],Stream(3,2),prefilled=3)
        with self.assertRaises(ValueError):
            p.plan([],Stream(3,2),deadlines=[None])
        with self.assertRaises(ValueError):
            p.plan([],Stream(3,2),spent=1)


if __name__=="__main__":
    unittest.main()
