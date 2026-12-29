"""Direct search for promised first emissions, including shared commits."""
from functools import lru_cache
from itertools import product
from random import Random
import unittest
from test_batch import generate
from streamgap import promises

from streamgap import Clock, Guard, Pacer, Stream, UnsafeCohort


def solve(pacer, active, pending, carry, deadlines, targets, by_steps, by_ticks, quota,
          frozen=None, lifetimes=None):
    """Enumerate the number of prompt tokens on each step.

    The state lists committed outputs, including terminal ones, and the head
    prefix. New prompt tokens are always assigned in queue order. For an
    optional frozen plan replay just that plan and check each constraint.
    """
    g,c = pacer.guard,pacer.clock
    jobs = tuple(active)+tuple(pending)
    bounds = tuple(deadlines)+tuple(targets)
    n = len(jobs)
    if lifetimes is None:
        limits = tuple(s.limit for s in jobs)
    else:
        limits = tuple(s.emitted+d for s,d in zip(jobs,lifetimes))
    output0 = tuple(s.emitted for s in jobs)
    ages = sum(g.charge(s.prompt+s.emitted-g.lag) for s in active)
    if len(active)+bool(carry)>g.sequences:
        return None
    if carry:
        ages += g.charge(pending[0].prompt if g.reserve_prompt else carry)
    if ages>g.blocks:
        return None

    @lru_cache(None)
    def visit(output, held, step, elapsed, budget):
        live = [i for i in range(n) if 0<output[i]<limits[i]]
        head = next((i for i in range(n) if output[i]==0),n)
        if not live and head==n:
            return (),()
        if len(live)>g.slots:
            return None
        context = sum(jobs[i].prompt+output[i]-g.lag for i in live)
        limits_now = [bounds[i] for i in live if bounds[i] is not None]
        if live and pacer.gap_ticks is not None:
            limits_now.append(pacer.gap_ticks)
        resident = sum(g.charge(jobs[i].prompt+output[i]+1-g.lag) for i in live)
        free = min(g.slots-len(live),sum(s.prompt for s in jobs[head:])-held)
        first=head-len(active)
        if head<n and any(h is not None and h<step for h in by_steps[first:]):
            return None
        choices = range(0 if live else 1,free+1)
        if frozen is not None:
            cmd = frozen.chunks(step)
            choices = (sum(cmd),)
        best = None
        if frozen is None and held and budget:
            for loss in range(1,min(held,budget)+1):
                opt=visit(output,held-loss,step,elapsed,budget-loss)
                if opt is not None:
                    best=opt if best is None else min(best,opt)
        for use in choices:
            if use>free:
                continue
            ticks = c.fixed+c.prefill*use+c.context*context+c.decode*len(live)
            if limits_now and ticks>min(limits_now):
                continue
            after = list(output)
            for i in live:
                after[i] += 1
            rest,positions,pages = held+use,len(live),resident
            started = 0
            allocation = [0]*len(pending)
            for i in range(head,n):
                if not rest:
                    break
                positions += 1
                request = jobs[i]
                allocation[i-len(active)] = min(rest,request.prompt)-(held if i==head else 0)
                if rest<request.prompt:
                    pages += g.charge(request.prompt if g.reserve_prompt else rest)
                    break
                rest -= request.prompt
                pages += g.charge(request.prompt+1-g.lag)
                after[i] = 1
                started += 1
            if frozen is not None:
                assert tuple(allocation)==cmd
            if pages>g.blocks or positions>g.sequences:
                continue
            end=elapsed+ticks
            if any(bound is not None and end>bound for bound in by_ticks[first:first+started]):
                continue
            later=visit(tuple(after),rest,step+1,end,budget)
            if later is None:
                continue
            value=(step,)*started+later[0],(end,)*started+later[1]
            best=value if best is None else min(best,value)
        return best
    return visit(output0,carry,1,0,quota)


def compare(rng,full_eos=False):
    p,active,waiting,carry,d,t=generate(rng)
    steps=tuple(rng.choice((None,None,rng.randint(1,16))) for s in waiting)
    ticks=tuple(rng.choice((None,None,rng.randint(4,110))) for s in waiting)
    allowance=rng.choice((0,0,1,2,None))
    args=p,active,waiting,carry,d,t,steps,ticks
    expected=solve(*args,carry+1 if allowance is None else allowance)
    try:
        plan=promises(p,active,waiting,prefilled=carry,discard_limit=allowance,
                      first_steps=steps,first_ticks=ticks,deadlines=d,targets=t)
    except UnsafeCohort:
        assert expected is None,(args,expected,allowance)
        return 'unsafe',0,0,0
    evidence=(args,allowance,expected,plan)
    assert plan.feasible==(expected is not None),evidence
    if not plan.feasible:
        return 'infeasible',0,plan.nodes,0
    first=tuple(j.first for j in plan.jobs)
    elapsed=tuple(j.worst_ticks for j in plan.jobs)
    assert first==expected[0],evidence
    assert 0<=plan.initial_drop<=carry
    assert allowance is None or plan.initial_drop<=allowance
    frozen=p,active,waiting,carry-plan.initial_drop,d,t,steps,ticks,0
    assert solve(*frozen,frozen=plan)==(first,elapsed),evidence
    count=0
    if full_eos:
        for lives in product(*(range(1,s.limit-s.emitted+1) for s in active+waiting)):
            other=solve(*frozen,frozen=plan,lifetimes=lives)
            assert other is not None and other[0]==first,(evidence,lives,other)
            assert all(x<=y for x,y in zip(other[1],elapsed))
            count+=1
    return 'feasible',count,plan.nodes,plan.initial_drop


class PromiseTests(unittest.TestCase):
    def test_calendar(self):
        rng=Random(62041)
        for i in range(160):
            compare(rng,i<12)

    def test_delaying_the_head(self):
        for j in (2,512,10**18):
            h=16*j
            p=Pacer(Guard(4*h+16,2*h,3,16,1))
            old=[Stream(1,h,2)]
            new=[Stream(2*h,h+1),Stream(2*h-2,1)]
            free=promises(p,old,new,prefilled=1)
            self.assertEqual(free.summary()["first"],[1,h+2])
            arg=dict(prefilled=1,first_steps=(None,2))
            small=promises(p,old,new,max_nodes=2,**arg)
            self.assertIsNone(small.feasible)
            guarded=promises(p,old,new,max_nodes=3,**arg)
            self.assertEqual(guarded.summary()["first"],[2,2])
            self.assertEqual(guarded.chunks(2),(1,2*h-2))
            self.assertFalse(promises(p,old,new,prefilled=1,first_steps=(1,2)).feasible)

    def test_shared_time(self):
        p=Pacer(Guard(100,6,6),Clock(10,4,1,1),80)
        waiting=[Stream(2,2),Stream(2,1),Stream(3,3),Stream(3,2)]
        r=promises(p,[],waiting,first_ticks=[26,None,None,None])
        self.assertEqual(r.summary()['worst_ticks'][:2],[26,26])
        self.assertEqual(r.chunks(),(2,2,0,0))
        self.assertFalse(promises(p,[],waiting,first_ticks=[17,None,None,None]).feasible)

    def test_infeasible_suffix(self):
        d=10**30
        pacer=Pacer(Guard(d+2,2,2,1,1))
        old=[Stream(1,d+1,1)]
        pending=[Stream(1,1),Stream(d+2,2)]
        failed=promises(pacer,old,pending,max_nodes=0)
        self.assertFalse(failed.feasible)
        self.assertEqual(failed.reason,"individual_memory")
        self.assertEqual(failed.nodes,0)
        with self.assertRaises(UnsafeCohort):
            promises(pacer,[Stream(1,d+4,1)],pending,max_nodes=0)

    def test_cutoff_is_tight(self):
        for C in (2,3,4,16,10**18):
            for k in (1,2,4,10**18):
                Q=(k+1)*C-1
                pacer=Pacer(Guard(Q,C,2,1,1),Clock(3,5,7,9))
                for d in (0,Q//2-1):
                    old=[Stream(1,d+1,1)]*2 if d else []
                    pending=[Stream(k*C,2),Stream(C-1,1)]
                    h=d+k+1
                    time=3*h+5*Q+18*d+7*d*(d+1)
                    x=promises(pacer,old,pending,first_steps=(None,h),
                               first_ticks=(time,time),max_nodes=3)
                    self.assertEqual(x.summary()["first"],[h,h])
                    self.assertEqual(x.summary()["worst_ticks"],[time,time])
                    self.assertEqual(x.chunks(h),(1,C-1))
                    y=promises(pacer,old,pending,first_steps=(None,h),
                               first_ticks=(time-1,None))
                    self.assertFalse(y.feasible)

    def test_adjacent_deadline(self):
        for d in (2,3,100,10**18):
            p=Pacer(Guard(2*d+1,2*d+2,2,1,1))
            old=[Stream(1,2,1),Stream(1,d+1,1)]
            waiting=[Stream(1,d),Stream(2*d+1,1)]
            for name in ("first_steps","first_ticks"):
                r=promises(p,old,waiting,max_nodes=0,**{name:[None,d+1]})
                self.assertIs(r.feasible,False)
                self.assertEqual(r.nodes,0)
                free=promises(p,old,waiting,**{name:[None,d+2]})
                self.assertEqual(free.summary()["first"],[2,d+2])

    def test_mandatory_overlap(self):
        for m in (2,18,10**18):
            old=[Stream(1,4*m+1,1)]
            waiting=[Stream(m,4*m)]*2
            for extra in (0,1):
                p=Pacer(Guard(12*m+extra,2*m+1,3,1,1))
                for key in ("first_steps","first_ticks"):
                    r=promises(p,old,waiting,max_nodes=3,**{key:[None,m]})
                    self.assertIs(r.feasible,bool(extra))
                    self.assertEqual(r.nodes,3 if extra else 1)
                    if extra:
                        self.assertEqual(r.summary()["first"],[m,m])

    def test_width_overlap(self):
        for d in (2,7,10**18):
            for m in (3,10):
                for C,seats in ((m,m+1),(m+1,m)):
                    p=Pacer(Guard(100*m*d,C,seats,1,1))
                    r=promises(p,[Stream(1,d+1,1)],[Stream(1,2*d)]*m,
                               first_steps=[None]*(m-1)+[d],max_nodes=m-1)
                    self.assertIs(r.feasible,False)
                    self.assertEqual(r.nodes,m-1)

    def test_contract(self):
        p=Pacer(Guard(8,2,2))
        self.assertEqual(promises(p,[],[]).chunks(),())
        with self.assertRaises(ValueError):
            promises(p,[],[Stream(2,1)],first_steps=[])
        with self.assertRaises(TypeError):
            promises(p,[],[Stream(2,1)],max_nodes=True)
        with self.assertRaises(UnsafeCohort):
            promises(p,[Stream(8,3,1)],[])
        with self.assertRaises(ValueError):
            promises(p,[],[Stream(8,2)]).chunks()


if __name__=="__main__":
    unittest.main()
