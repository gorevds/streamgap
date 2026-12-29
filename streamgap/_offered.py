"""Offline-only event replay of a fixed plan. No worker state is mutated."""
from .cohort import CohortJob,cohort_promises
from .guard import Stream
from .promises import promises
from .replay import _reach


class OfferedQueue:
    def __init__(self,pacer,rows,target):
        self.p=pacer
        self.rows=rows
        self.target=target
        self.wait=[]
        self.live={}
        self.carry=self.position=self.step=self.ticks=0

    def __bool__(self):
        return bool(self.live or self.wait)

    def test(self,i,now,*,rounds=None,nodes=None,earliest=False):
        rows=self.rows
        jobs=[j for j,_ in self.wait]+[i]
        active=[Stream(rows[j].prompt,rows[j].limit,e) for j,e in self.live.items()]
        waiting=[Stream(rows[j].prompt,rows[j].limit) for j in jobs]
        times=[self.target+rows[j].at-now for j in jobs]
        if rounds==0:
            d=promises(self.p,active,waiting,first_ticks=times,prefilled=self.carry,
                       max_nodes=nodes)
        else:
            d=cohort_promises(self.p,active,waiting,first_ticks=times,prefilled=self.carry,
                              max_rounds=rounds,earliest=earliest)
        if d.feasible:
            if d.initial_drop:
                raise ArithmeticError("unexpected discard in a lossless replay")
            self.position=0
            self.wait=list(zip(jobs,d.jobs))
        return d

    def advance(self,now,target,service,seen):
        """One mixed commit or a maximal safe run of pure decodes."""
        c,g=self.p.clock,self.p.guard
        rows=self.rows
        t=self.position+1
        ctx=sum(rows[i].prompt+e-g.lag for i,e in self.live.items())
        base=c.cost(0,ctx,len(self.live))
        slope=c.context*len(self.live)
        k=min((rows[i].outputs-e for i,e in self.live.items()),default=1)
        if target is not None:
            k=min(k,_reach(base,slope,target-now))
        if self.wait:
            job=self.wait[0][1]
            if isinstance(job,CohortJob):
                at=job.next_work(t)
            elif job.chunk(t):
                at=t
            else:
                plan=job._plan
                prior=plan.prefix(max(0,t-job._offset-1))
                at,r=max(t,job._offset+1),job.first
                while at<r:
                    m=(at+r)//2
                    if plan.prefix(m-job._offset)>prior:
                        r=m
                    else:
                        at=m+1
            if not self.live:
                t=at
            k=min(k,max(1,at-t))
        pages=sum(g.charge(rows[i].prompt+e+k-g.lag) for i,e in self.live.items())
        amount=done=0
        for i,j in self.wait:
            take=j.chunk(t)
            if take and not self.carry:
                service[i][0]=now-rows[i].at
            self.carry+=take
            amount+=take
            if j.first>t:
                if self.carry:
                    pages+=g.charge(rows[i].prompt if g.reserve_prompt else self.carry)
                break
            if j.first!=t or not take or self.carry!=rows[i].prompt:
                raise ArithmeticError("first output did not match prompt work")
            self.carry=0
            done+=1
            pages+=g.charge(rows[i].prompt+1-g.lag)
        peak=base+slope*(k-1)+c.prefill*amount
        duration=k*base+slope*(k*(k-1)//2)+c.prefill*amount
        if (k<1 or (k>1 and amount) or amount+len(self.live)>g.slots
            or len(self.live)+done+bool(self.carry)>g.sequences or pages>g.blocks
            or self.live and peak>self.p.gap_ticks):
            raise ArithmeticError("invalid event projection")
        self.step+=k
        self.ticks+=duration
        self.position=t+k-1
        end=now+duration
        wake=False
        for i in tuple(self.live):
            service[i][3]=max(service[i][3],peak)
            seen[i]+=k
            if seen[i]==rows[i].outputs:
                service[i][2]=end-rows[i].at
                del self.live[i]
                wake=True
            else:
                self.live[i]=seen[i]
        for i,_ in self.wait[:done]:
            service[i][1]=end-rows[i].at
            if service[i][1]>self.target:
                raise ArithmeticError("accepted first deadline violated")
            service[i][4]=self.step
            seen[i]=1
            if rows[i].outputs==1:
                service[i][2]=service[i][1]
                wake=True
            else:
                self.live[i]=1
        del self.wait[:done]
        return end,pages,wake
