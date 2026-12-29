"""Small shadow worker. No network, model, credentials or user prompts."""
from streamgap import Clock, Controller, Guard, Pacer, Request


def run():
    # The worker alone knows the actual terminal count of each stream.
    requests = [Request("long",27,7),Request("short",1,3),Request("new",13,5)]
    terminal = {"long":7,"short":2,"new":5}
    guard = Guard(64,8,3,16,lag=1)
    pacer = Pacer(guard,Clock(10,4,1),77)
    ctl = Controller(pacer,overhead_bound=5)
    queue = {job.key:job for job in requests}
    for job in requests[:2]:
        ctl.enqueue(job)
    computed = {}
    outputs = {}
    ticks = 0
    while ctl:
        if ctl.step==4:
            ctl.enqueue(requests[2])
        proposal = ctl.prepare()
        overhead = 1+ctl.step%5
        send = ctl.tighten(proposal,overhead_ticks=overhead)
        assert not send.provisional
        for key in send.launch:
            computed[key] = outputs[key] = 0
        # A separate FCFS worker spends the supplied total budget in order.
        # It reports its own scheduled counts and pre-release page use.
        spare = send.token_budget
        observed,emitted,ended = {},[],[]
        p = k = n = 0
        for key in computed:
            prompt = queue[key].prompt
            if outputs[key]:
                k += computed[key]
                n += 1
                take = 1
            else:
                take = min(spare,prompt-computed[key])
                p += take
            if take:
                observed[key] = take
                computed[key] += take
                spare -= take
                if computed[key]>=prompt:
                    outputs[key] += 1
                    emitted.append(key)
                    if outputs[key]==terminal[key]:
                        ended.append(key)
        charge = sum((x+15)//16 for x in computed.values())
        elapsed = 10+4*p+k+overhead
        assert spare==0 and (not n or elapsed<=77)
        ctl.commit(send,scheduled=observed,emitted=emitted,finished=ended,
                   observed_blocks=charge,elapsed_ticks=elapsed)
        for key in ended:
            del computed[key]
        ticks += elapsed
        print(f"step {ctl.step:2}  tokens {sum(observed.values()):2}  blocks {charge}"
              f"  ticks {elapsed:2}  outputs {','.join(emitted) or '-'}")
    assert terminal==outputs
    print(f"completed {len(outputs)} requests in {ticks} illustrative ticks")


if __name__=="__main__":
    run()
