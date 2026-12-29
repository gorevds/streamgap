"""Offline interleaving with a separate solver process and synthetic feedback.

This example deliberately waits for a result in a simulator. On a live
worker poll at the boundary, retain the old program if the result is
missing, and account for all real elapsed time and processing overhead.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from streamgap import Clock,DeadlineQueue,Guard,Offer,Pacer,Request


def main():
    q=DeadlineQueue(Pacer(Guard(1024,8,6),Clock(10,1,1,1),50))
    first=Offer(Request("active",2,4),first_ticks=22)
    incoming=Offer(Request("offered",5,8),first_ticks=35,first_steps=3)
    initial = q.admit([first])
    if not initial.feasible:
        raise RuntimeError(f"Initial admission failed: {initial.reason}")
    with ProcessPoolExecutor(max_workers=1,mp_context=get_context("spawn")) as workers:
        # Send only the immutable record. The queue stays with its owner.
        task=q.forecast([incoming],after=1)
        future=workers.submit(task.solve,max_nodes=64)
        cmd=q.prepare()
        assert cmd.first==("active",)
        q.commit(cmd,scheduled=cmd.scheduled,emitted=cmd.emissions,
                 finished=[],elapsed_ticks=12)
        # A simulated boundary at 12 ticks, with four ticks of allowance.
        candidate=future.result()
        assert candidate.ready and q.queued==0
        accepted = q.install(candidate, extra_ticks=4)
        if not accepted.installed:
            raise RuntimeError(f"Installation failed: {accepted.reason}")
        duplicate = q.install(candidate)
        if duplicate.reason != "stale":
            raise RuntimeError("The installed proposal should now be stale")
        cmd=q.prepare()
        assert cmd.first==("offered",) and cmd.decoders==("active",)
        assert q.headroom(cmd).limit==0
        q.commit(cmd,scheduled=cmd.scheduled,emitted=cmd.emissions,
                 finished=cmd.emissions,elapsed_ticks=23)
        assert not q and q.ticks==35
        print("first token at",q.ticks,"ticks including four ticks of overhead")


if __name__=="__main__":
    main()
