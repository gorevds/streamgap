"""Post-commit certificates and physical acquisition counterexamples."""
from dataclasses import replace
from unittest import TestCase

from streamgap import Guard, Group, Stream, block_exposure, exposure, probe


def burst(m):
    p = m*16
    return [Stream(a,k,1) for a,k in
            ((16,3),(16,3),(p-2,p+4),(p-1,p+4),(16,2))], Guard(16*(2*m+3),2*p+45,5,16,1)


def staged(m):
    p,d = m*16,m*8
    return [Stream(*r) for r in
            ((15,4,2),(15,d+2,2),(12,d+2,2),(p-1,34,1),(1,2,1))], Guard(16*(m+4),p+4,5,16,1)


class LiveTests(TestCase):
    def test_single(self):
        job=Stream(10,11,2)
        result=exposure([job],21,1)
        self.assertEqual(result.steps,1)
        self.assertEqual(result.protected,(9,))
        self.assertEqual(result.uninterrupted,(9,))
        self.assertEqual(result.prefix_departure,())
        self.assertEqual(result.groups,(Group(1,1,1),))
        self.assertEqual(block_exposure([job],Guard(21,1,1)),result)
        self.assertEqual(probe([job],Guard(21,1,1),1).reason,"residence")

    def test_reentry(self):
        jobs=(Stream(1,2,1),)*2
        for slots,cached,want in ((2,False,2),(3,False,1),(2,True,1)):
            out=exposure(jobs,4,slots,deferred=True,cached=cached)
            self.assertEqual(out.steps,want)
            self.assertEqual(out.protected,(1,0))
            self.assertEqual(out.uninterrupted,(1,int(want==1)))
        physical=block_exposure(jobs,Guard(4,2,2,1,1))
        self.assertEqual(physical.protected,(1,1))

    def test_unbounded(self):
        for n in (4,256,10**180):
            jobs=[Stream(p,k,1) for p,k in zip([2,1,n,n,1],[3,3,n+6,n+6,2])]
            for delay in (False,True):
                for cached in (False,True):
                    out=exposure(jobs,2*n+9-3*delay,2*n+4,deferred=delay,cached=cached)
                    self.assertEqual(out.steps,n+6)
                    self.assertEqual(out.groups[-1],Group(4,5,n+6))
                    self.assertEqual(out.prefix_departure[2],n+5)

    def test_physical(self):
        for m in (2,256,10**80):
            jobs,g=burst(m)
            result=block_exposure(jobs,g)
            self.assertEqual(result.steps,m*16+4)
            self.assertEqual(result.protected,result.uninterrupted)
            self.assertEqual(block_exposure(jobs,replace(g,memory=g.memory+15)),result)
            miss=probe(jobs,g,3)
            self.assertIs(miss.meets,False)
            self.assertEqual(miss.reason,"early_stop")
            self.assertEqual(sorted(miss.lengths[:2]),[2,3])
            self.assertEqual(miss.lower,4)
            self.assertEqual(miss.upper,result.steps)
            self.assertEqual(probe(jobs,g,1).reason,"first_step")
            self.assertIs(probe(jobs,g,result.steps).meets,True)

    def test_extra_block(self):
        for m in (3,512,10**70):
            jobs,g=staged(m)
            more=replace(g,memory=g.memory+16)
            restored=replace(more,slots=g.slots+1)
            for wait in (False,True):
                for config in (g,more,restored):
                    upper=block_exposure(jobs,config).steps
                    self.assertEqual(upper,8*m+2)
                    result=probe(jobs,config,3,wait_after_eviction=wait)
                    if config==more:
                        self.assertEqual(result.reason,"full_lengths")
                        self.assertIs(result.meets,False)
                        self.assertEqual(result.upper,upper)
                    else:
                        self.assertIs(result.meets,True)
                        self.assertEqual((result.lower,result.upper),(3,3))
                        self.assertEqual(result.reason,"all_histories")

    def test_no_false_success_on_budget(self):
        jobs,g=staged(4)
        for max_cells in (1,14,15,32,64):
            r=probe(jobs,g,3,max_cells=max_cells)
            self.assertIsNone(r.meets)
            self.assertEqual(r.reason,"budget")
            self.assertLessEqual(r.cells,max_cells)
            self.assertGreater(r.upper,3)
        r=probe(*staged(10**120),10**40,max_cells=64)
        self.assertIsNone(r.meets)
        self.assertEqual(r.cells,0)

    def test_reject(self):
        a,b=Stream(2,3,1),Stream(2,4,2)
        for jobs in ([],[a,b],[Stream(2,3)],[a,a,a],["s"]):
            with self.assertRaises((ValueError,TypeError)):
                exposure(jobs,10,2)
        with self.assertRaises(ValueError):
            exposure([a,a],5,2)
        with self.assertRaises(ValueError):
            block_exposure([a,b], Guard(10,2,1))
        with self.assertRaises(ValueError):
            block_exposure([a], Guard(5,1,1,4))
        for opts in (dict(cached=1),dict(wait_after_eviction=None),dict(max_cells=0)):
            with self.assertRaises((ValueError,TypeError)):
                probe([a],Guard(10,2,2),1,**opts)
        with self.assertRaises(TypeError):
            exposure([a],10,2,deferred=1)
