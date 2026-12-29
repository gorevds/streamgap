# StreamGap

StreamGap helps a single first-come, first-served LLM worker decide when to accept the next prompt. It checks KV cache space, simultaneous sequences and the token budget per step. It can plan prompt chunks, protect deadlines for accepted jobs and bound inter-token pauses under specific tail eviction and recomputation rules.

Python 3.10 or later. No runtime dependencies. The planner runs on a CPU. Connecting it to a model server requires an adapter that can enforce the chosen policy and report each completed step.

## Try a decision

Run from the root of a fresh checkout in a virtual environment.

```sh
python3 -m pip install .
streamgap examples/explain.json
python3 examples/preflight.py
python3 -B -m unittest discover -s tests
```

The first example asks whether a worker with four KV blocks can accept a new prompt now. Under greedy allocation one permitted pattern of early stops needs a fifth block on step six. With control over the amount of prompt work, the same request can start safely.

```python
from streamgap import Guard, Pacer, Stream

worker = Guard(memory=64, slots=8, sequences=3, block=16, lag=1)
active = [Stream(27, 7, 1), Stream(1, 3, 1)]
candidate = Stream(13, 5)
decision = worker.decide(active, candidate)
assert not decision.accepted
plan = Pacer(worker).plan(active, candidate)
assert [plan.chunk(step) for step in (1, 2, 3)] == [6, 6, 1]
```

For this example each stream specifies prompt length, enforced output cap and outputs already emitted. Memory is measured in usable token positions, with each request rounded to its own block. The worker charges a token once computed. Check the [admission assumptions](#protect-future-emissions-at-admission) before applying the calculation.

### Run from source in PowerShell

Use a fresh checkout and run these commands from its root. They use the CPU and need only Python. The module form keeps the checkout on the import path for both the main process and the background solver.

```powershell
python -B -m streamgap examples/explain.json
python -B -m examples.preflight
python -B -m examples.background
python -B -m examples.commitments
python -B -m unittest discover -s tests
```

The JSON decision should report a one-block shortfall at step six. In `preflight` the `meets3` column should read `True`, `False`, `True`. The background example reaches the first token at 35 ticks, including four ticks of overhead. The commitments example refuses the rush request and completes three steps in 70 ticks. These ticks are simulated costs.

## Scope of the results

* Start in observation mode. The controller assumes exact accounting, ordered execution and enforceable output caps. Stop issuing work under a plan if telemetry disagrees.
* A step bound becomes a wall-clock guarantee only with a valid upper bound on the time of each complete step. An empirical clock fit can fail on an unseen workload.
* Count rejected and expired requests alongside the latency of served streams. A better decision for one client can change which later clients receive service.
* The examples use synthetic inputs. They establish no GPU speedup or production service level.

## Choose a decision

| Worker or question | Python API | Command-line example |
| --- | --- | --- |
| The engine fills all spare slots after release | `Guard.decide`, `Guard.batch` | `python3 -m streamgap examples/early-eos.json` |
| Which stop pattern fails, and when can I retry? | `Guard.conflict`, `Guard.releases` | `python3 -m streamgap examples/explain.json` |
| The worker can pause or size a prompt chunk | `Pacer.plan` | `python3 -m streamgap examples/plan.json` |
| The remaining budget changed before dispatch | `Plan.adjust` | `python3 -m streamgap examples/tighten.json` |
| Check ordered unit prompts or bound general starts | `ordered_starts` | `examples/ordered.json` |
| Verify multiple short deadlines including clock time | `cohort_promises`, `DeadlineQueue.admit_cohort` | `examples/cohort.json` |
| Price one additional decision before dispatch | `DeadlineQueue.headroom`, `reserve_time` | `examples/decision_time.py` |
| I need a fixed plan for an ordered queue | `Pacer.batch` | `python3 -m streamgap examples/queue.json` |
| I can check the worker after every commit | `Controller` | `python3 -B -m examples.dry_run` |
| Count served and unserved offers, with optional retries | `admission_replay` | `examples/admissions.json` |
| Test distinct first-output deadlines | `promises`, `DeadlineQueue` | `examples/promises.json`, `examples/commitments.py` |
| Allow bounded work on an unfinished prompt | `preview`, `reclaim_replay` | `examples/preview.json`, `examples/reclaim.json` |
| Distinguish slow steps from interruptions | `mixed_budget`, `tail_replay` | `python3 -m streamgap examples/tail.json` |
| Compare queue policies on timestamped lengths | `replay` | `python3 -m streamgap examples/replay.json` |
| Check an empirical upper fit on held-out steps | `fit_clock`, `audit` | `python3 -m streamgap examples/timing.json` |
| Bound a pause under tail eviction | `gap_bounds` | `python3 -m streamgap examples/bounds.json` |
| Size for a step budget | `rank_limit`, `memory_ranges` | `examples/rank.json`, `examples/capacities.json` |
| Check a live prefix in token units or blocks | `exposure`, `block_exposure` | `examples/exposure.json`, `examples/blocks.json` |
| Is the next gap always short enough? | `probe` | `python3 -m streamgap examples/probe.json` |

Run the JSON commands from the repository root. Each accepts the same object on standard input. From source, run the Python example with `python3 -B -m examples.dry_run` and the tests with `python3 -B -m unittest discover -s tests`.

## Background admission

A candidate may be expensive to find. Leave one owner in charge of the mutable queue and pass only an immutable forecast to a trusted local solver. The package does not start a thread or executor by itself. The file `examples/background.py` shows a complete simulated exchange with a separate Python process.

1. Call `q.forecast(offers, after=k)` at a boundary without a pending dispatch. The first deadlines of these offers start now. Allow for any prior time since arrival yourself. The clients remain outside the worker. Validate their continued interest before installation.
2. On the copy call `draft.solve(max_nodes=64)` or `draft.solve(use_cohort=True, max_rounds=128)`. The solver projects the accepted plan through k commits at the declared maximum lengths. A ready proposal is conditional. A negative decision on that projection may cease to apply if an old job stops early.
3. Continue the accepted schedule. At the target boundary poll the solver. If a proposal is missing, keep serving without waiting. Otherwise use `q.install(proposal, extra_ticks=...)`. Only an installed result accepts the offers. An accepted replan, a cancellation or a restart invalidates earlier proposals. A rejection leaves the existing program intact.
4. If the worker empties, use `q.install_idle(proposal, idle_ticks=..., extra_ticks=...)` to check only the suffix for the new offers. Supply all elapsed idle time since the last completion, or since capture on a worker that stayed empty. This also applies at the original target step. A refused attempt does not reset a clock. Continue aging unaccepted requests externally.
5. Budget the live work of capture, polling, communication and refusal against the existing program. A successful install reserves the specified extra ticks and any declared idle time. Report the full charged interval on completion. The simulated example waits only to reproduce a chosen interleaving. Its 35 ticks are model costs.

Treat the solver and all records as trusted application data. Do not copy a live queue to create another owner or import a proposal from an external party. The local revision is a state check, with no authentication function. Withdrawal of an unadmitted offer is the caller's responsibility. A result for the correct step can still have an obsolete waiting prefix after an early stop. Verify both the state and the remaining deadlines.

## Intervening memory ratios

In `gap_bounds` the methods `bridge_low`, `bridge_middle` and `bridge_high` cover the three extra intervals for the output cap divided by KV memory. Each uses real cap enlargement where applicable. The calculation now uses the proof's upper endpoint 0.596347362323194075 and rational arithmetic before flooring. For `gap_bounds(1024,2048,3700,1024)` the minimum is 687491 steps. A budget of 740000 steps gives `rank_limit(2048,3700,1024,740000) == 1024`. Using `memory_ranges` at rank 1024 returns the closed integer interval from 3444 through 4852 and every capacity from 8176 upward. These are sufficient certificates for a particular eviction model. Check individual fit separately.

## Three tests for joint commitments

Use `promises` for the general ordered problem. It can stop before finishing the search. Use the two additional methods below when the input fits their hypotheses. All first-emission deadlines count inclusively from the current worker boundary. An already waiting client keeps the original absolute deadline. An output cap is never relaxed, shortened or inferred from the eventual answer.

| Function | Domain for a complete decision | Result |
| --- | --- | --- |
| `ordered_starts` | Unit prompts, nondecreasing limits and step deadlines. When decode deadlines bind, a multi-output first emission must cost at most its first decode. | Greatest feasible fixed vector, lexicographically least vector and every conditional window along the latter. For general inputs, an impossibility proof or just a necessary upper bound. |
| `cohort_promises` | Arbitrary prompts, individual first-step, first-time and gap bounds. Check order of full-path final outputs and the common first-output horizon. | Greatest fixed start vector, an executable schedule and optional lexicographic minimization. |

A deadline in ticks on the first token cannot be passed to `ordered_starts`. Its `last_step` is a real upper bound on all first emissions. The greatest vector refers to fixed all-maximum schedules. An adaptive worker may choose a different, later step after an unexpected stop. For `cohort_promises`, the latest first emission must be due by the earliest possible last output of the head on the maximum path. For example, a 1,000-step horizon and a common 2,048-output limit qualify. Nondecreasing output limits suffice for the order check. On a decrease, the adjacent calendar can still certify order if a later request cannot start soon enough to finish first. The timing test includes a younger prompt sharing a first emission. A partial head may need a permitted initial trim.

Run these examples from this directory. They do not contact a server.

    python3 -B -m streamgap examples/ordered.json
    python3 -B -m streamgap examples/cohort.json
    python3 -B -m streamgap examples/admissions-cohort.json
    python3 -B -m examples.decision_time

For the three long prompts the latest start vector is (371, 848, 862). With `earliest=true` it becomes (6, 289, 689). Both meet the specified deadlines. The first schedule holds work back, while the second uses additional searches to prioritize earlier clients. Neither objective maximizes the number of future arrivals served.

`feasible is True` means a complete schedule is available. With `False`, the model rules out the request. Individual memory, time and prefix impossibilities can be detected before a domain check. With `None` there is no permission to launch. Reasons include a relaxation, an ordering or horizon outside the covered domain, an exhausted budget and an additional margin that the returned plan cannot certify. The cohort horizon defaults to 4,096 and the iteration limit to 10,000. These bound numerical work and do not guarantee response time.

### Using a second test on a worker

Call `q.admit_cohort(offers)` on a `DeadlineQueue` for a transactional decision. A successful call replaces its entire remaining program. The default chooses the latest starts. Pass `earliest=True` to minimize first steps in order. A failed or inconclusive result leaves the previous program in place. An inconclusive `q.admit` can therefore be followed by `q.admit_cohort` on the same offers if there is enough budget. Keep the queue locked. A checkpoint stores logical obligations, rather than a guarantee that a later search will finish. To revalidate by propagation, use `DeadlineQueue.restore(pacer, state, use_cohort=True)`. The restored problem must pass the same domain tests or a separate successful search is needed.

### Reserve the complete decision interval

`q.headroom(cmd)` reports the extra ticks compatible with this proposal, including its effect on all accepted first emissions. The `gap` and `first` fields are residual margins. `first_key` identifies the tightest waiting client with a time deadline. `limit` is the minimum finite margin or `None` for no finite constraint. This is a fixed-plan calculation. It conservatively charges future logical idle steps. It neither reads a timer nor predicts the cost of the next search.

1. Before optional computation, verify that the existing plan covers the total remaining control cost even if a test fails. Include the computation of the margin, worker interaction and final handoff.
2. Use `min_headroom` on either admission method to require enough additional room in a replacement. This only screens the candidate. A missing margin produces an inconclusive result. Another program might fit.
3. Before launch, use `cmd = q.reserve_time(cmd, extra_ticks)` to authorize an additional cost. Each call adds to the current reserve. Check `q.reserved_ticks` after withdrawing a proposal or restoring a checkpoint. Reservations survive withdrawal, replanning and restoration until the next commit or cancellation of the last protected job. The previous dispatch identity becomes stale when a charge is added.
4. Report the full measured interval through `elapsed_ticks` when committing. Without it, the full authorized cost is charged. After a successful commit the reservation clears. Unreported time cannot be recovered by reissuing a proposal. If the bound has already been exceeded, stop issuing under the old certificate.

The example with two first deadlines 45 and 49 shows why a shared commit matters. A 26-tick first step leaves 19 ticks against the earlier client's deadline. The next client still needs an 18-tick second step. Only five extra ticks are safe.

### Admission replay

With `admission_replay(..., compress=True)`, a separate event simulator combines pure decode runs up to the next arrival, expiration, planned prompt work or actual finish. No live worker is modified. The default uses each individual commit. Set `cohort_rounds` to a positive integer or `None` to spend that many rounds or allow an unrestricted second test, respectively, after an inconclusive search. The default zero disables it. `cohort_earliest=True` spends that budget on ordered minimization. The report distinguishes successful second calls (`additional`) from the change in total served on the entire replay. Accepting one client changes the conditions for the next. Neither baseline charges measured control costs.

## Commit to the first response of every accepted client

Use a frozen plan when a gateway offers hard first-output deadlines. All times are integer ticks measured from the current scheduling boundary. Subtract any time already spent in the queue or in the current in-flight commit. Include a separate delivery allowance if promising a client-visible response.

    from streamgap import Clock, DeadlineQueue, Guard, Offer, Pacer, Request

    engine = Pacer(Guard(100, 6, 6), Clock(10, 4, 1, 1), gap_ticks=80)
    worker = DeadlineQueue(engine)
    a = Offer(Request("a", 2, 2), first_steps=1, first_ticks=26)
    b = Offer(Request("b", 2, 1), first_steps=1, first_ticks=26)
    result = worker.admit([a, b], max_nodes=64)
    assert result.feasible is True
    assert [job.worst_ticks for job in result.jobs] == [26, 26]

* `admit` tests the entire incoming list in FCFS order with the waiting jobs and active decoders. `True` commits the offers. `False` proves infeasibility under the model. `None` means the node budget ran out. In both of the latter cases the old plan and queue stay unchanged. `admit([])` tries to improve a plan after an early stop. New clients cannot bypass the accepted queue.
* Each `Offer` has optional first-output budgets. The `Request.deadline` field constrains the gaps that follow the first emission. The plan includes all prompt work on a shared commit in every applicable deadline. `prepare`, `discard`, `commit` and `cancel` use the controller protocol below. `DeadlineQueue` uses its fixed clock, with no extra adjustment stage. An idle step made unnecessary by a cancellation or an early stop can be erased if no live decoder remains.
* Report measured complete-step time with `elapsed_ticks`. Omitting it consumes the full projected time. Keep the same units, clock and global gap limits on `DeadlineQueue.restore` and separately reconcile the physical worker. `DeadlineState` records remaining first deadlines and the request-specific gap limits. Account for any downtime before resuming. `BudgetShortfall` on restore leaves the state uncertified. Never assume a checkpoint resets the deadlines.
* `promises(pacer,active,waiting,first_steps=...,first_ticks=...)` gives a stateless test. `None` entries leave the respective deadline open. On success remove `initial_drop` once, then apply `chunks(t)` to the original queue, including after any early termination. Do not mix this schedule with the rolling controller. `examples/promises.json` shows a case where moving one job back a step allows the following job to meet its deadline. Removing the second deadline advances the first job and delays its successor by 8,192 steps.

The search covers full caps and every earlier stop. Each node extends one candidate vector by one first step. It can take exponential time. The default 10,000 nodes limit is a search bound, with no latency guarantee. Calendar construction, memory checks and pruning take additional work even with a small limit. Use a small admission batch, a measured time envelope or an offline gateway with its own deadline handling. The arrival-to-first target must still cover this work. Run `python3 -B -m examples.commitments` for one complete fake-worker exchange.

### Evaluate deferred offers

Use `admission_replay(rows,guard,clock,first_ticks=...,gap_ticks=...,defer=True,max_nodes=64)`. It presents one offer at a time. With `defer=False` each unproved offer is turned away immediately. With `defer=True` an unaccepted client blocks later offers until a departure triggers another check or its remaining time cannot even pay for its own prompt alone. The gateway also checks for expiration at each service boundary. The first deadline includes waiting inside a step already in flight. This is a replay policy. No arrival is made invisible by counting only accepted clients.

Each entry in `offers` records its status, attempts, waiting flag, delay before admission and any actual service. `expired` includes rejections by the empty-worker lower bound. `open` means unserved with no certificate under the search budget. `infeasible` means the joint deadlines could not be promised at that boundary. In deferred mode, `open_calls` counts all unfinished searches even if a later attempt succeeds. `rescued` counts accepted offers previously deferred. Report served divided by all arrivals. Latency percentiles alone condition on acceptance. With a one-second target the final application must also budget the actual control path, any preceding delay and delivery.

## Choose a budget for repeated prefill work

The default discard allowance is zero. Only enable positive budgets if the engine can undo the requested suffix of an **unfinished** prompt before submitting the step. No decoder may be dropped. With whole-prompt reservation, a removal cancels the entire partial input. When charging only the computed prefix the engine must support exact suffix trimming. Include any cancellation, synchronization, cache cleanup and relaunch in the clock.

    from streamgap import Guard, Pacer, Stream, preview

    p = Pacer(Guard(128, 65, 4, block=16, lag=1))
    live = [Stream(15, 37, 1), Stream(13, 37, 1), Stream(16, 3, 1)]
    plan = preview(p, live, Stream(64, 2), discard_limit=1)
    assert plan.earliest == 37 and plan.fixed_chunk() == 0
    assert plan.action.chunk == 1

`preview` returns two alternatives. The fixed schedule removes `minimum_drop` initially, then uses `fixed_chunk(t)` to achieve `best_ticks`. The rolling `action` instead maximizes the retained prompt after this step subject to the given budgets. Apply `drop` before `chunk`. If the job remains unfinished use `prefix` as the next `prefilled`, `remaining` as the next `discard_limit` and subtract the elapsed time from `first_ticks` if provided. Leave a deadline-constrained completion unshared with untested work. The two alternatives need not use the same total prefill work. Choose one.

`Controller(...,discard_limit=128)` gives each head 128 disposable tokens over its entire prefill. The allowance is carried across `snapshot` and `restore`. `None` allows unbounded recomputation and can be costly for long inputs. This mode requires the steps objective. `share_extra=False` forbids additional speculative progress on a commit already producing an older first output. It does not prevent every younger delay. Use `DeadlineQueue` to test commitments jointly. The rolling controller only protects subsequent gaps.

## Diagnose missed gaps on a timestamped trace

`tail_replay(rows,guard,clock)` simulates unprotected FCFS tail eviction. It uses full input fit on admission with `reserve_prompt=True`, actual computed storage for a running partial input, and skips admissions after eviction by default. It counts every reconstruction slot. The `mixed` CLI policy also takes `gap_ticks`. Its Python equivalent is `tail_replay(...,decode_ticks=target)`. On a mixed decode step, `mixed_budget(guard,clock,target,decoders=n,context_tokens=k)` gives the total slot ceiling including those decoders. This can prevent a long single step but still allows multi-step gaps. The fixed-slot exposure theorem does not apply to a variable ceiling.

* Pass `interrupted=callback` for an `Interruption` at every recovery, with the old prefix from the boundary where the gap began. The selected ID is `indices[-1]`. A partial input can be evicted without any client having missed an emission. Count the two events separately.
* Pass `observe=callback` for individual `Segment` records. A compressed segment reports the first commit's ceiling, total duration and final peak charge. Use `compress=False` for one record per commit. `summary(gap_ticks=target)` reports streams, counting a stream in both categories when it has both kinds of late gap. The union is `late_single + late_interrupted - late_both_types`.
* `reclaim_replay` provides a separate protected queue replay with `discarded` counts by job. The queue first-output distribution can change in either direction. Report the extra work as well as time saved. The CLI uses the modes `{"mode":"replay","policy":"tail"}`, `mixed` and `reclaim` with arrivals and worker settings, as in the examples. Set `evaluate` thresholds separately from policy parameters.

## Assess a running worker after a shared emission

This path evaluates greedy tail eviction. It does not change the worker. Take a consistent snapshot immediately after a nonfinal emission by the stream of interest. Release every finisher, keep all still-live older requests in FCFS order and put the selected stream last. All of these requests must have emitted in this step and must be resident decoders. Omitting a surviving predecessor invalidates the result. A new input, a stalled partial input or a later cancellable job belongs outside this prefix.

    from streamgap import Guard, Stream, block_exposure, probe

    worker = Guard(516*16, 8196, 5, block=16, lag=1)
    active = [Stream(15,4,2), Stream(15,4098,2), Stream(12,4098,2),
              Stream(8191,34,1), Stream(1,2,1)]
    bound = block_exposure(active, worker)
    check = probe(active, worker, 3, max_cells=4096)
    assert bound.steps == 4098
    assert check.meets is True and check.upper == 3

The worker must serve a decoder in one slot or use the largest available chunk of a new or rebuilt input. A failed running allocation evicts from the tail. A failed admission stops the waiting scan. The default probe skips the waiting scan on a step with an eviction. For same-step retries set `wait_after_eviction=False`. In a probe, `reserve_prompt=True` checks the whole current input on admission, including reconstruction after eviction. An existing partial input is charged at its computed length. No sharing, skipped heads, unrelated pins, lookahead, multi-token decoding, asynchronous releases or partial chunk throttling are modeled. With `cached=True` a private prompt is always available without work on a rebuild. Its memory still counts.

* `block_exposure` uses each request's separately rounded private allocation. The `Guard` supplies the configuration. The upper bound allows both retry conventions and either input-fit switch. `exposure(prefix,memory,slots)` is for strict allocation in single-token units. Its `deferred=True` simulation can temporarily exceed memory and is unrelated to a physical computed-token lag.
* `protected[i]` records the exact number of following commits guaranteed to retain stream i while it lives. `uninterrupted[i]` records the corresponding guarantee for emits, including possible immediate re-entry in the deferred simulation. If the last entry is positive the next gap is one. `prefix_departure[i]` bounds the time for all ranks through i to leave, excluding the tag. `groups` uses inclusive one-based ranks, with a final deadline for the next tag emission. The fast bound takes O(n log(n+1)) arithmetic operations and O(n) space without a token loop.
* `probe` tests a specific positive deadline in physical scheduler steps. Its fast tests can already decide some cases. For the others it tries the full lengths, then merges identical histories of available slots and blocks. `lower` and `upper` enclose the worst next gap. A failure supplies total output lengths attaining at least `lower`. A successful all-long replay alone is insufficient. Search growth can be exponential. `max_cells` bounds history entries charged to the search, including duplicates. It is independent of the fast bound. For a strict time limit run offline or in a separately supervised process.

| Value of `meets` | Interpretation | Use |
| --- | --- | --- |
| `True` | Every allowed continuation meets the requested step count | Check that worker behavior matches all model assumptions |
| `False` | An allowed continuation misses it | Replay the supplied `lengths` and compare the affected stream |
| `None` or JSON `null` | The computation budget ended with an open interval | Keep the outcome unresolved or repeat with a larger search budget |

Run `python3 -B -m examples.preflight` to compare three configurations. For this prefix the worst pauses with 516 blocks and 8196 slots, 517 blocks and 8196 slots, and 517 blocks and 8197 slots are 3, 4098 and 3. A changed allocation can cause one additional token of reconstruction later. A one-block increase is therefore worth a new check, including the slot budget. The example checks all three configurations using the same ordered prefix. The probe at deadline 3 already detects the violation without waiting 4098 steps.

## Size a token-level worker

Use `rank_limit(output_cap,memory,slots,target_steps,sequences=...)` for the largest effective prefix rank covered by the finite formulas. A list limit no larger than this rank is sufficient. `memory_ranges(rank,output_cap,slots,target_steps)` returns every certified integer capacity in the formula domain, with inclusive endpoints and the coverage by each method. The union can contain holes. A missing certificate does not establish a violation. Check individual fit separately at each capacity. Supply `prompt_cap` only for an enforced upper bound on every prompt. The methods use unbounded integers, including for all floor and square-root tests.

These formulas use one-token storage units and the token-level scans. They apply neither to a private pool of rounded blocks nor to a different scheduling policy. For memory in physical blocks use the live-prefix path or the protected admission path. A time guarantee also requires a validated upper bound per complete step.

## Protect future emissions at admission

One scheduler controls all slots and private KV blocks. Count finishing jobs before releasing them. A completed prompt emits its first token at that commit. This admission path maintains one slot per active decoder in every step through its last token. Only one partial prompt can be retained between steps. No younger job may bypass it. It may share its completion step with younger work. No unrelated allocation, prefix sharing, swap, speculative lookahead, multi-token decode or asynchronous reordering is covered.

* `Guard(memory, slots, sequences, block=1, lag=0, reserve_prompt=True)` takes usable KV capacity in token units. Subtract reserved blocks and safety margins first. For 1,024 usable blocks of 16, pass 16,384. A partial final block of the pool is unusable.
* `Stream(prompt, limit, emitted=0)` uses total output caps. The engine must actually enforce them. Use a positive emitted count for a resident decoder, remove finishers and preserve queue order. A cap cannot be inferred safely from a typical output length.
* Set `lag=1` only if the engine charges computed tokens at commit. The default charges the newest output too. Whole prompt reservation applies during partial work. Set `reserve_prompt=False` only for an engine that needs just computed prefix pages. Every request rounds up separately.
* Relative step one is the next commit. Interval endpoints are inclusive. A final `None` or JSON `null` endpoint means unbounded. Latency starts at the snapshot unless stated otherwise.

## A four-block decision

    from streamgap import Guard, Pacer, Stream

    guard = Guard(memory=64, slots=8, sequences=3, block=16, lag=1)
    old = [Stream(27,7,1), Stream(1,3,1)]
    new = Stream(13,5)
    assert not guard.decide(old,new).accepted
    witness = guard.conflict(old,new)
    assert (witness.step, witness.older_lifetimes) == (6, (6,1))
    assert (witness.required_blocks, witness.usable_blocks) == (5,4)
    assert guard.ceiling(old,13,5) == 4
    assert guard.releases(old,new)[0].first == 2

    plan = Pacer(guard).plan(old,new)
    assert [plan.chunk(t) for t in (1,2,3)] == [6,6,1]
    assert plan.earliest == 3

A shorter lifetime of the second decoder frees a slot. Greedy chunks of 6 and 7 make the new stream cross a page boundary before the first decoder exits. The gateway can wait. A controllable worker can instead retain the original chunks even after a stop. The example never changes the five-token request.

### Greedy engine

1. Check the FCFS head under the worker lock. `decide` returns the earliest and latest first emission for a release now, plus an attainable peak and its step. The peak step need not be the first failing step. An unavailable slot or position skips the memory test.
2. On a memory rejection, `conflict` supplies the first attainable overflow with a vector of old remaining lifetimes. It returns `None` when memory is safe and raises `ValueError` on a concurrency rejection. `ceiling` gives the largest acceptable output cap up to the requested one, or zero. It never edits the contract.
3. `releases` computes all safe release steps for the current head while waiting along the path of declared maximum lengths. **Recompute before release after any unexpected early stop or other change.** Once admitted, the decision covers arbitrary subsequent early stops.
4. `batch` returns the tested prefix, including a rejection if present. Stop at a rejection or an unfinished prompt. Give previously accepted partial work all spare slots through completion. In a same-step check, include earlier prompts completing now with emitted zero. Pass `spent` for their actual total final chunks if different from their full lengths. Do not retry an already submitted partial as a fresh prompt.

The sweep, direct ceiling, first conflict and release calendar each use O((n+1) log(n+2)) arithmetic operations and O(n+1) storage for n old streams. Python integers avoid overflow. Operation counts omit integer bit complexity.

### Controllable engine

`Pacer(guard, clock=Clock(), gap_ticks=None)` computes all feasible first-output windows and a compact earliest schedule. `prefilled` is the part of the current prompt already retained. `deadlines` lists individual decode budgets of active streams. `deadline` gives the new job's own decode budget. The smallest applicable budget wins. The worker must be able to leave slots idle and keep the partial prompt. A paused prefix consumes a sequence position even when it consumes no token slot.

* `plan.prefix(t)` and `plan.chunk(t)` query cumulative progress and incremental work without materializing the horizon. A failed plan reports `individual_memory`, `individual_time` or `carried_prefix`. An unsafe existing cohort raises `UnsafeCohort`.
* `plan.adjust(step,available)` fixes all earlier chunks and tightens one step. The result gives a safe chunk and the earliest still possible first output. `None` means that no continuation fits the cut. In the JSON example the entries in `changes` are independent alternatives. Recompute the calendar after any observed early stop. After a reduction replan at the next boundary.
* `pacer.batch(active, waiting, objective="steps")` prioritizes first-emission step indices in FCFS order. Use `objective="ticks"` to prioritize elapsed time to each first token. If prefill has positive cost this leaves older completion steps unshared. `targets` supplies waiting jobs' decode budgets. Inspect `blocked_index` before using a partial result. To retain the entire vector of guarantees, keep the fixed chunks and leave released slots idle on an early stop. Optimizing a head alone need not improve the queue percentile.

## Rolling execution

Use `Controller` with immutable `Request(key,prompt,limit,deadline=None)` records. Reject or reroute `Unserviceable` jobs explicitly. The caller serializes the whole boundary, including the engine update. IDs must be unique while active or queued.

1. Call `enqueue` at a boundary. `prepare()` returns an immutable dispatch, or `None` on an empty worker. Repeating the call returns the same object. Never submit twice. To withdraw an untouched proposal before submission, use `discard`.
2. With `overhead_bound>0` each proposal is **provisional**. Call `tighten(proposal,overhead_ticks=...)` before any submission, even when the current estimate is zero. Include the remaining cost of finalization, synchronization and reconciliation. Use the full bound when uncertain. `BudgetShortfall` means the tighter budget is uncertified. Do not submit a stale proposal to meet it.
3. First apply `trim` if present, removing exactly the specified number of trailing tokens. A full trim releases the physical request. Both trim and launch can name the same logical job on one dispatch, so assign fresh physical IDs on relaunch. Submit only `launch` IDs. Apply `token_budget` and verify each decoder and each prompt chunk in `scheduled`. Ensure a paused unfinished prompt remains resident. Measure blocks before releasing finishers. The allowable range covers computed prefix through full reservation when configured.
4. Call `commit` with the exact issued object and **independently observed** scheduled counts, emissions, finishers, preemptions, pre-release blocks and elapsed ticks. Report an output cap as finished at its last commit. Report a trim as `discarded={key: count}` after verifying the release. A malformed report or an observed mismatch latches `Drift`. Stop new submissions and reconcile the worker. A stale or foreign dispatch is rejected.
5. Apply `cancel(key)` only at a boundary after the engine has actually released the job. `snapshot()` records logical commitments. `Controller.restore` validates them against new limits. Check the physical engine separately before resuming. Do not restore an outdated snapshot after a partial submission.

Rolling control reclaims capacity on early stops and protects active decode gaps. It does not promise fixed future arrival times to every queued request. A stalled controller or an out-of-envelope engine can miss a time target even when block accounting is correct.

## Time budgets and validation

`Clock(fixed, prefill, context, decode)` charges fixed + prefill × P + context × K + decode × N. P counts new prompt tokens, K sums unpadded starting contexts of decoders, and N counts those decoders. Use integer ticks. The default counts one unit per step. A decode budget constrains a step containing a decoding stream. A pure first emission has no previous gap. Client delivery adds separate transport delays.

`CompletionTimer(tick_ns)` uses a monotonic clock. Start it before scheduling the first step of a busy period. Sample after each actual completion, including any required device synchronization. Do not restart between active decodes or time only the scheduler call. `Sample.from_dispatch` requires observed work to have matched the plan. Validate the timing of the final dispatch, including overhead, against its `ticks`.

`fit_clock` raises the fixed term of each supplied slope candidate to cover the training observations and picks the least total charge. Validate with `audit` on separate, representative periods, including cold starts, long contexts and overload. Report the first mismatch, the worst excess and deadline misses. An empirical fit cannot certify a hardware upper bound. Without a verified envelope, run in observation mode and keep reported times conditional.

## Replay and model scope

`Arrival(at,prompt,limit,outputs)` separates a hard cap from the actual stop. `replay` accepts time-sorted arrivals, preserves ties and compares `reserve`, `guard`, `pace`, `pace_ticks`, `fixed` and `adaptive`. The last two reserve full memory and cap mixed prompt work using respectively the whole pool and the current decoder contexts. They require a budget sufficient even for a full decode-only pool. `compress=False` checks the same trace one commit at a time. `Replay.summary` uses nearest-rank percentiles. Gaps are per-stream maxima over streams with at least two outputs.

`gap_bounds` is for the separate tail-eviction and recomputation model. Rank includes the stream and surviving older requests immediately after its nonfinal output. The effective cap H must cover all of them. Every request must fit individually. Use the minimum of the returned bounds. Deferred accounting can exceed the physical cap at commit. A lag of one in Guard has different semantics. Do not feed a rounded block count into a token-level formula.

The companion articles give the assumptions, proofs and validation data. No worker patch or service is installed by this package.
