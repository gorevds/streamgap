"""Protect every client when reserving extra work on the next commit."""
from streamgap import BudgetShortfall,Clock,DeadlineQueue,Guard,Offer,Pacer,Request

q=DeadlineQueue(Pacer(Guard(100,4,4),Clock(10,4,1,1),50))
a=Offer(Request("a",2,3),first_steps=1,first_ticks=45)
b=Offer(Request("b",3,3),first_steps=2,first_ticks=49)
approval = q.admit([a, b], min_headroom=5)
if not approval.feasible:
    raise RuntimeError(f"Admission failed: {approval.reason}")
cmd=q.prepare()
room=q.headroom(cmd)
print("first commit",cmd.ticks,"extra ticks",room.limit,"client",room.first_key)
assert room.limit==5
try:
    q.reserve_time(cmd,6)
except BudgetShortfall:
    if cmd is not q.prepare():
        raise RuntimeError("Refusing the charge changed the pending dispatch")
else:
    raise AssertionError("an unsafe charge was accepted")
cmd=q.reserve_time(cmd,5)
# Submit the updated proposal and use actual telemetry on a live worker.
q.commit(cmd,scheduled=cmd.scheduled,emitted=cmd.emissions,finished=[],elapsed_ticks=31)
cmd=q.prepare()
assert q.headroom(cmd).limit==0
q.commit(cmd,scheduled=cmd.scheduled,emitted=cmd.emissions,finished=["a","b"],elapsed_ticks=18)
print("second output deadline met at",q.ticks,"ticks")
assert q.ticks==49 and not q
