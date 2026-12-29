"""Read one JSON snapshot, plan, replay or timing audit from a file or stdin."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from . import (Arrival, Clock, Guard, Pacer, Sample, Stream, audit, fit_clock,
               block_exposure, exposure, gap_bounds, memory_ranges, probe,
               rank_limit, replay, promises, preview, reclaim_replay, tail_replay,
               admission_replay, ordered_starts, cohort_promises)


def _mapping(pairs):
    out = {}
    for key,value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out


def _invalid(token):
    raise ValueError(f"invalid JSON number: {token}")


def _fields(obj, required, optional=()):
    missing = set(required)-obj.keys()
    if missing:
        raise ValueError(f"missing field: {min(missing)}")
    extra = obj.keys()-set(required)-set(optional)-{"mode"}
    if extra:
        raise ValueError(f"unknown field: {min(extra)}")


def _array(obj,key):
    if not isinstance(obj[key],list):
        raise TypeError(f"{key} must be an array")
    return obj[key]


def _jobs(obj,key):
    return [Stream(**item) for item in _array(obj,key)]


def _guard(request):
    _fields(request,("guard","active","waiting"))
    g = Guard(**request["guard"])
    active = _jobs(request,"active")
    pending = _jobs(request,"waiting")
    if any(s.emitted for s in pending):
        raise ValueError("waiting requests must be new")
    results = g.batch(active,pending)
    accepted = sum(d.accepted for d in results)
    out = {"usable_blocks":g.blocks,"release_count":accepted,
           "decisions":[asdict(d) for d in results]}
    if results and not results[-1].accepted:
        s = pending[accepted]
        out["limit_if_renegotiated"] = g.ceiling(active+pending[:accepted],s.prompt,s.limit)
    return out


def _explain(request):
    _fields(request,("guard","active","candidate"))
    g = Guard(**request["guard"])
    active = _jobs(request,"active")
    job = Stream(**request["candidate"])
    windows = g.releases(active,job)
    d = g.decide(active,job)
    w = g.conflict(active,job) if d.reason=="memory" else None
    return dict(decision=asdict(d),conflict=asdict(w) if w else None,
                limit_if_renegotiated=g.ceiling(active,job.prompt,job.limit),
                release_if_no_early_stop=[[x.first,x.last] for x in windows],
                recompute_before_release_on_change=True)


def _pacer(request,batch):
    fields = ("clock","gap_ticks","prefilled","deadlines","steps")
    if batch:
        _fields(request,("guard","active","waiting"),fields+("targets","objective"))
    else:
        _fields(request,("guard","active","candidate"),fields+("deadline","spent","first_credit","changes"))
    g = Guard(**request["guard"])
    p = Pacer(g,Clock(**request.get("clock",{})),request.get("gap_ticks"))
    active = _jobs(request,"active")
    opts = dict(deadlines=request.get("deadlines"),prefilled=request.get("prefilled",0))
    if batch:
        plan = p.batch(active,_jobs(request,"waiting"),**opts,
                       targets=request.get("targets"),objective=request.get("objective","steps"))
    else:
        plan = p.plan(active,Stream(**request["candidate"]),**opts,
                      deadline=request.get("deadline"),spent=request.get("spent"),
                      first_credit=request.get("first_credit",0))
    out = plan.summary()
    if "changes" in request:
        out["adjustments"] = []
        for option in _array(request,"changes"):
            decision = plan.adjust(**option)
            out["adjustments"].append(asdict(decision) if decision else None)
    if "steps" in request:
        steps = _array(request,"steps")
        if batch:
            out["schedule"] = [dict(step=t,chunks=plan.chunks(t)) for t in steps]
        elif plan.feasible:
            out["schedule"] = [dict(step=t,chunk=plan.chunk(t),prefix=plan.prefix(t))
                               for t in steps]
    return out


def _commitments(request):
    mode=request["mode"]
    queue=mode!="preview"
    common=("clock","gap_ticks","prefilled","deadlines","steps")
    spec={
        "preview": ("first_ticks","spent","deadline","first_credit","discard_limit"),
        "promises": ("first_steps","first_ticks","targets","max_nodes","discard_limit"),
        "ordered": ("first_steps","targets","last_step"),
        "cohort": ("first_steps","first_ticks","targets","discard_limit","earliest",
                   "max_horizon","max_rounds"),
    }[mode]
    key="waiting" if queue else "candidate"
    _fields(request,("guard","active",key)+(("last_step",) if mode=="ordered" else ()),
            common+spec)
    p=Pacer(Guard(**request["guard"]),Clock(**request.get("clock",{})),request.get("gap_ticks"))
    active=_jobs(request,"active")
    opts={k:request[k] for k in ("prefilled","deadlines")+spec if k in request}
    for k in (("first_steps","first_ticks","deadlines","targets") if queue else ("deadlines",)):
        if k in request and request[k] is not None:
            _array(request,k)
    if queue:
        planner={"ordered":ordered_starts,"cohort":cohort_promises,"promises":promises}[mode]
        plan=planner(p,active,_jobs(request,key),**opts)
    else:
        plan=preview(p,active,Stream(**request[key]),**opts)
    result=plan.summary()
    if "steps" in request:
        steps=_array(request,"steps")
        if plan.feasible and queue:
            result["schedule"]=[dict(step=t,chunks=plan.chunks(t)) for t in steps]
        if plan.feasible and not queue:
            result["fixed_schedule"]=[dict(step=t,chunk=plan.fixed_chunk(t)) for t in steps]
    return result


def _replay(request):
    policy=request.get("policy","pace")
    common=("policy","clock","evaluate","details","compress")
    if policy in ("tail","mixed"):
        options=("cached","wait_after_eviction")
        required=("gap_ticks",) if policy=="mixed" else ()
    elif policy=="reclaim":
        options=("gap_ticks","discard_limit","share_extra")
        required=()
    else:
        options=("gap_ticks",)
        required=()
    _fields(request,("guard","arrivals")+required,common+options)
    rows=[Arrival(**r) for r in _array(request,"arrivals")]
    g=Guard(**request["guard"])
    c=Clock(**request.get("clock",{}))
    opts={k:request[k] for k in options+("compress",) if k in request}
    if policy in ("tail","mixed"):
        if policy=="mixed" and request["gap_ticks"] is None:
            raise ValueError("mixed requires a gap_ticks ceiling")
        result=tail_replay(rows,g,c,decode_ticks=request.get("gap_ticks"),**opts)
    elif policy=="reclaim":
        result=reclaim_replay(rows,g,c,**opts)
    else:
        result=replay(rows,g,c,policy=policy,**opts)
    out=result.summary(**request.get("evaluate",{}))
    if type(request.get("details",False)) is not bool:
        raise TypeError("details must be boolean")
    if request.get("details"):
        data=[asdict(r) for r in result.services]
        if policy in ("tail","mixed"):
            for i,rec in enumerate(data):
                rec.update(worst_steps=result.worst_steps[i],
                           single_ticks=result.single_ticks[i],
                           interrupted_ticks=result.interrupted_ticks[i])
        if policy=="reclaim":
            for i,rec in enumerate(data):
                rec.update(discarded=result.discarded[i])
        out["services"]=data
    return out


def _admissions(request):
    _fields(request,("guard","arrivals","first_ticks","gap_ticks"),
            ("clock","defer","max_nodes","details","compress",
             "cohort_rounds","cohort_earliest"))
    if type(request.get("details",False)) is not bool:
        raise TypeError("details must be boolean")
    rows=[Arrival(**r) for r in _array(request,"arrivals")]
    result=admission_replay(rows,Guard(**request["guard"]),Clock(**request.get("clock",{})),
            first_ticks=request["first_ticks"],gap_ticks=request["gap_ticks"],
            defer=request.get("defer",True),max_nodes=request.get("max_nodes",64),
            compress=request.get("compress",False),cohort_rounds=request.get("cohort_rounds",0),
            cohort_earliest=request.get("cohort_earliest",False))
    out=result.summary()
    if request.get("details"):
        out["offers"]=[asdict(x) for x in result.offers]
    return out


def _timing(request):
    if request["mode"]=="audit":
        _fields(request,("clock","samples"),("gap_ticks",))
        clock = Clock(**request["clock"])
    else:
        _fields(request,("candidates","training","samples"),("gap_ticks","margin"))
        clock = fit_clock((Sample(**r) for r in _array(request,"training")),
                          [Clock(**r) for r in _array(request,"candidates")],
                          margin=request.get("margin",0))
    check = audit(clock,(Sample(**r) for r in _array(request,"samples")),
                  gap_ticks=request.get("gap_ticks"))
    return dict(clock=asdict(clock),observed=asdict(check))


def _live(request, short):
    if short:
        _fields(request, ("guard","prefix","target_steps"),
                ("cached","wait_after_eviction","max_cells"))
        opts = {k:v for k,v in request.items() if k not in ("mode","guard","prefix")}
        result = probe(_jobs(request,"prefix"), Guard(**request["guard"]), **opts)
        return dict(meets=result.meets, **asdict(result))
    if "guard" in request:
        _fields(request, ("guard","prefix"), ("cached",))
        result = block_exposure(_jobs(request,"prefix"), Guard(**request["guard"]),
                                cached=request.get("cached",False))
    else:
        _fields(request, ("memory","slots","prefix"), ("deferred","cached"))
        result = exposure(_jobs(request,"prefix"), request["memory"], request["slots"],
                          cached=request.get("cached",False),
                          deferred=request.get("deferred",False))
    return asdict(result)


def _sizing(request):
    opts = {k:v for k,v in request.items() if k!="mode"}
    if request["mode"]=="rank_limit":
        return {"rank_limit": rank_limit(**opts)}
    return asdict(memory_ranges(**opts))


def evaluate(request):
    """Pure JSON-compatible entry point. Inputs are never rewritten."""
    if not isinstance(request,dict):
        raise ValueError("expected a JSON object")
    if set(request)=={"bounds"}:
        bounds = gap_bounds(**request["bounds"])
        return {"steps": min(bounds.values()), "by_method": bounds}
    mode = request.get("mode","guard")
    if mode in ("exposure","probe"):
        return _live(request,mode=="probe")
    if mode in ("rank_limit","memory_ranges"):
        return _sizing(request)
    if mode=="guard":
        return _guard(request)
    if mode=="explain":
        return _explain(request)
    if mode in ("plan","batch"):
        return _pacer(request,mode=="batch")
    if mode in ("preview","promises","ordered","cohort"):
        return _commitments(request)
    if mode=="admissions":
        return _admissions(request)
    if mode=="replay":
        return _replay(request)
    if mode in ("audit","fit"):
        return _timing(request)
    raise ValueError("mode must be guard, explain, plan, batch, replay, audit, fit, "
                     "rank_limit, memory_ranges, preview, promises, ordered, cohort, admissions, exposure or probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",nargs="?",type=Path)
    args = parser.parse_args()
    try:
        data = args.snapshot.read_text(encoding="utf-8") if args.snapshot else sys.stdin.read()
        snapshot = json.loads(data,object_pairs_hook=_mapping,parse_constant=_invalid)
        print(json.dumps(evaluate(snapshot),indent=2,allow_nan=False))
    except (ValueError,TypeError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
