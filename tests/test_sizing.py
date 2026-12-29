"""Finite mixed certificates, including holes and integer boundary values."""
from unittest import TestCase

from streamgap import MemoryRange, gap_bounds, memory_ranges, rank_limit


class SizingTests(TestCase):
    def test_paper(self):
        self.assertEqual(rank_limit(2048,4096,1024,600000),979)
        self.assertEqual(rank_limit(2048,4096,1024,600000,sequences=512),512)
        out = memory_ranges(1024,2048,1024,625000)
        self.assertEqual(out.ranges,(MemoryRange(4096,4096),MemoryRange(9010,None)))
        self.assertIn("envelope_second",out.by_method)
        self.assertTrue(out.contains(4096))
        self.assertFalse(out.contains(4097))
        self.assertFalse(out.contains(9009))
        self.assertTrue(out.contains(9010))

    def test_prompt_information(self):
        self.assertFalse(memory_ranges(4,5,4,1).ranges)
        for delayed, first in ((False,24),(True,21)):
            opts = dict(prompt_cap=1,deferred=delayed)
            out = memory_ranges(4,5,4,1,**opts)
            self.assertEqual(out.ranges,(MemoryRange(first,None),))
            self.assertEqual(rank_limit(5,first,4,1,**opts),4)
            self.assertEqual(rank_limit(5,first-1,4,1,**opts),3)
            self.assertEqual(out.by_method,{"joint_fit":MemoryRange(first,None)})

    def test_compare_forward(self):
        for delayed in (False,True):
            for r,h,c,target in ((2,8,3,7),(8,29,8,120),(43,300,256,9100),
                                 (100,178,120,12100),(4,5,4,1000)):
                out=memory_ranges(r,h,c,target,deferred=delayed)
                for m in range(max(h+1,r if delayed else 2*r),3*h+5,3):
                    fwd=gap_bounds(r,h,m,c,deferred=delayed)
                    self.assertEqual(out.contains(m),min(fwd.values())<=target)
                    self.assertEqual({k for k,t in fwd.items() if t<=target},
                                     {k for k,v in out.by_method.items() if v.contains(m)})

    def test_large(self):
        n = 10**60
        self.assertEqual(rank_limit(n,2*n,4*n,n*n),n)
        self.assertEqual(rank_limit(n,2*n,4*n,n*n*4,deferred=True),2*n)
        out = memory_ranges(1024,n,1024,400*n)
        for m in (n+1, 2*n, 2*n+1, 10*n, n*n):
            self.assertEqual(out.contains(m),min(gap_bounds(1024,n,m,1024).values())<=400*n)

    def test_reject(self):
        for key,bad in (("output_cap",1),("slots",1),("rank",0),
                        ("prompt_cap",0),("deferred",1),("target_steps",False)):
            data=dict(rank=3,output_cap=22,slots=6,target_steps=1)
            data[key]=bad
            with self.assertRaises((TypeError,ValueError)):
                memory_ranges(**data)
        with self.assertRaises(ValueError):
            rank_limit(4,7,5,1,sequences=0)
        with self.assertRaises(TypeError):
            rank_limit(4,7,5,1,prompt_cap=True)
