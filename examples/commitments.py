"""One reproducible admission decision and a manual fake engine.

These observations are illustrative. In an adapter read all counters
from the engine. A deadline must include scheduling and transport costs
for the portion of the service covered by the worker.
"""
from streamgap import Clock, DeadlineQueue, Guard, Offer, Pacer, Request

pacer=Pacer(Guard(100,6,6),Clock(10,4,1,1),gap_ticks=80)
worker=DeadlineQueue(pacer)
a=Offer(Request("a",2,2),first_steps=1,first_ticks=26)
b=Offer(Request("b",2,1),first_steps=1,first_ticks=26)
c=Offer(Request("c",3,3),first_steps=2,first_ticks=60)
approval=worker.admit([a,b,c])
if not approval.feasible:
    raise RuntimeError(f"Initial admission failed: {approval.reason}")
print("accepted",approval.summary())
# No more work can share the first commit without missing a or b.
saved=worker.snapshot()
r=worker.admit([Offer(Request("rush",1,1),first_steps=1)])
assert r.feasible is False and worker.snapshot()==saved
print("refused",r.reason)

cmd=worker.prepare()
worker.commit(cmd,scheduled={"a":2,"b":2},emitted=["a","b"],
              finished=["a","b"],observed_blocks=6,elapsed_ticks=25)
print("remaining",worker.snapshot().first_ticks)
# Both original decoders have already departed. Revalidate using the
# 35 ticks remaining for c, then test one more offer.
worker=DeadlineQueue.restore(pacer,worker.snapshot())
d=Offer(Request("d",2,1),first_steps=1,first_ticks=32)
additional = worker.admit([d])
if not additional.feasible:
    raise RuntimeError(f"Additional admission failed: {additional.reason}")
cmd=worker.prepare()
worker.commit(cmd,scheduled={"c":3,"d":2},emitted=["c","d"],
              finished=["d"],observed_blocks=7,elapsed_ticks=30)
cmd=worker.prepare()
worker.commit(cmd,scheduled={"c":1},emitted=["c"],finished=["c"],
              observed_blocks=5,elapsed_ticks=15)
assert not worker
print("complete",worker.step,"steps",worker.ticks,"ticks")
