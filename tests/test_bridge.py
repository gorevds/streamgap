"""Integer endpoint behavior of the intervening capacity estimates."""
from unittest import TestCase

from streamgap import MemoryRange,gap_bounds,memory_ranges,rank_limit


class BridgeTest(TestCase):
    def test_scale(self):
        values=gap_bounds(1024,2048,3700,1024)
        self.assertEqual(min(values.values()),687491)
        self.assertEqual(values["bridge_low"],687491)
        self.assertEqual(min(v for k,v in values.items() if not k.startswith("bridge_")),835767)
        self.assertEqual(rank_limit(2048,3700,1024,740000),1024)
        for k,r in ((898,True),(899,False)):
            values=gap_bounds(k,2048,3700,1024)
            self.assertEqual(min(v for f,v in values.items() if not f.startswith("bridge_"))<=740000,r)
        cert=memory_ranges(1024,2048,1024,740000)
        self.assertEqual(cert.ranges,(MemoryRange(3444,4852),MemoryRange(8176,None)))

    def test_intervals(self):
        for suffix,low,high in (("low",5500,5700),("middle",5700,5964),("high",5963,6100)):
            name="bridge_"+suffix
            for endpoint in (low,high):
                for h in (endpoint-1,endpoint,endpoint+1):
                    d=gap_bounds(101,h,10000,150)
                    self.assertEqual(name in d,h<=high)
                    if name in d:
                        for shift in (-1,0,1):
                            v=memory_ranges(101,h,150,d[name]+shift)
                            self.assertEqual(name in v.by_method and v.by_method[name].contains(10000),shift>=0)
