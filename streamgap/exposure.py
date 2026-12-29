"""Bounds from a live FCFS prefix immediately after a shared emission."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import groupby
from typing import Sequence

from ._integer import Pages, ceildiv
from .guard import Guard, Stream, _positive


@dataclass(frozen=True, slots=True)
class Group:
    """One block of a proof partition, with inclusive one-based ranks.

    The deadline counts steps from this snapshot. Earlier blocks bound
    departure. The last block bounds the tag's next emission.
    """
    first: int
    last: int
    deadline: int


@dataclass(frozen=True, slots=True)
class Exposure:
    """A stream-specific gap certificate for the eviction scans.

    protected[i] is the exact number of following commits through which
    stream i is guaranteed to remain resident and emit if still alive.
    uninterrupted[i] gives the exact number for output alone, allowing
    eviction with immediate re-entry in the deferred simulation. Both
    numbers are capped at the remaining output limit. Prefix deadlines and
    steps are upper bounds. The groups explain how steps was obtained.
    """
    steps: int
    protected: tuple[int, ...]
    uninterrupted: tuple[int, ...]
    prefix_departure: tuple[int, ...]
    groups: tuple[Group, ...]


def _credits(jobs, pages, block, lag):
    """Last uninterrupted resident step before the first failed prefix test."""
    n = len(jobs)
    end = [s.limit - s.emitted for s in jobs]
    base = [s.prompt + s.emitted - lag for s in jobs]
    credit = end.copy()
    live = Pages(block, base)
    for x in base:
        live.insert(x)
    for t, release in groupby(sorted(range(n), key=end.__getitem__), end.__getitem__):
        while live.size and live.demand(t) > pages:
            n -= 1
            if end[n] >= t:
                credit[n] = max(0, live.through(pages))
                live.remove(base[n])
        for j in release:
            if j < n:
                live.remove(base[j])
        if not live.size:
            break
    return credit


def _emission(jobs, memory, slots, cached):
    """Deferred simulation only. Equality can allow a same-step rebuild."""
    n = count = len(jobs)
    end = [s.limit - s.emitted for s in jobs]
    sizes = [s.prompt + s.emitted for s in jobs]
    costs = [s.emitted for s in jobs] if cached else sizes
    credit = end.copy()
    total = sum(sizes)
    for t, release in groupby(sorted(range(n), key=end.__getitem__), end.__getitem__):
        while count:
            # Even equality can succeed if there are enough slots to
            # rebuild the last surviving member after all earlier decodes.
            if end[n-1] < t:
                n -= 1
                continue
            k, residue = divmod(memory - total, count)
            if not residue and costs[n-1] + k > slots - count + 1:
                k -= 1
            if k + 1 >= t:
                break
            n -= 1
            credit[n] = max(0, k + 1)
            total -= sizes[n]
            count -= 1
        for j in release:
            if j < n:
                count -= 1
                total -= sizes[j]
        if not count:
            break
    return credit


class _SuffixMinimum:
    """Minimize offset[i] + max(value[i:b+1]) on a sliding suffix.

    A decreasing stack locates the suffix whose maximum has just changed.
    A range assignment replaces its maxima. Each node stores the minimum
    offset and minimum total with their indices. Ties use the earlier cut.
    """

    def __init__(self, length):
        self.size = 1 << (length - 1).bit_length()
        self.base = [None] * (2 * self.size)
        self.score = [None] * (2 * self.size)
        self.lazy = [None] * self.size
        self.stack = []

    @staticmethod
    def _min(x, y):
        if x is None:
            return y
        return x if y is None or x <= y else y

    def _set(self, node, value):
        base, idx = self.base[node]
        self.score[node] = (base + value, idx)
        if node < self.size:
            self.lazy[node] = value

    def _push(self, node):
        if self.lazy[node] is not None:
            self._set(2*node, self.lazy[node])
            self._set(2*node+1, self.lazy[node])
            self.lazy[node] = None

    def _assign(self, node, left, right, first, last, value):
        if first <= left and right <= last:
            self._set(node, value)
            return
        self._push(node)
        mid = (left + right) // 2
        if first < mid:
            self._assign(2*node, left, mid, first, last, value)
        if last > mid:
            self._assign(2*node+1, mid, right, first, last, value)
        self.score[node] = self._min(self.score[2*node], self.score[2*node+1])

    def append(self, index, offset, value):
        # No earlier assignment includes the new index.
        node = self.size + index
        self.base[node] = (offset, index)
        while node > 1:
            node //= 2
            self.base[node] = self._min(self.base[2*node], self.base[2*node+1])
        first = index
        while self.stack and self.stack[-1][1] <= value:
            first, _ = self.stack.pop()
        self.stack.append((first, value))
        self._assign(1, 0, self.size, first, index + 1, value)

    def query(self, first):
        node, left, right = 1, 0, self.size
        best = None
        while left != first:
            self._push(node)
            mid = (left + right) // 2
            if first < mid:
                best = self._min(best, self.score[2*node+1])
                right = mid
                node *= 2
            else:
                left = mid
                node = 2*node+1
        return self._min(best, self.score[node])


def _coexist(jobs, memory, lag):
    """Cap each job's output count while a predecessor is still present.

    An earlier job i witnessing its last increment holds at least the
    same output index and pays for its own prompt. Split the maximum of
    min(limit_i, floor((M+2*lag-prompt_j-prompt_i)/2)) at the breakpoints
    prompt_i + 2*limit_i. Prefix maxima and reversed prefix minima use
    insert-only Fenwick trees.
    """
    keys = sorted(s.prompt + 2*s.limit for s in jobs)
    n = len(keys)
    caps, prompts = [0]*(n+1), [memory+1]*(n+1)
    result = []
    for j, s in enumerate(jobs):
        d = memory + 2*lag - s.prompt
        split = bisect_right(keys, d)
        a = split
        b = n - split
        best = 0
        while a:
            best = max(best, caps[a])
            a -= a & -a
        while b:
            best = max(best, (d - prompts[b])//2)
            b -= b & -b
        result.append(min(best, s.limit-1) if j else s.limit-1)
        pos = bisect_left(keys, s.prompt + 2*s.limit)
        a, b = pos+1, n-pos
        while a <= n:
            caps[a] = max(caps[a], s.limit)
            a += a & -a
        while b <= n:
            prompts[b] = min(prompts[b], s.prompt)
            b += b & -b
    return result


def _return(jobs, credit, dp, pages, slots, block, lag, spare, cached):
    """Try suffixes that only have to fit until the tag's next emission."""
    tag = jobs[-1]
    active = []
    work = tag.emitted + (0 if cached else tag.prompt)
    space = spare + ceildiv(tag.prompt + tag.emitted + 1 - lag, block)
    best = (dp[-1] + ceildiv(work, slots), len(jobs)-1)
    bounded = _coexist(jobs[:-1], block*pages, lag)
    growing = Pages(block, (s.prompt + k - lag for s, k in zip(jobs, bounded)))
    # An empty cut at the original boundary would require the first step
    # to fit. That case has already returned via the protection test.
    for i in range(len(jobs)-2, 0, -1):
        s = jobs[i]
        owed = s.limit - s.emitted
        if credit[i] == owed:
            space += ceildiv(s.prompt + s.limit - lag, block)
            heappush(active, (owed, False, i))
        else:
            work += bounded[i] - 1 + (0 if cached else s.prompt)
            growing.insert(s.prompt + bounded[i] - lag)
            heappush(active, (s.limit - bounded[i], True, i))
        # Need work + sum(min(t, life)) <= slots*t. The first possible
        # integer t never decreases as a suffix is extended to the left.
        while True:
            t = ceildiv(work, slots - len(active))
            if not active or active[0][0] > t:
                break
            life, rebuild, j = heappop(active)
            work += life
            if rebuild:
                job = jobs[j]
                growing.remove(job.prompt + bounded[j] - lag)
                space += ceildiv(job.prompt + job.limit - lag, block)
        if space + growing.demand(t) > pages:
            break
        best = min(best, (dp[i]+t, i))
    return best


def _exposure(prefix, pages, slots, block, lag, spare, cached):
    jobs = tuple(prefix)
    n = len(jobs)
    if type(cached) is not bool:
        raise TypeError("cached must be a boolean")
    if not n or n > slots:
        raise ValueError("the prefix must have between one and slots streams")
    if not all(isinstance(s, Stream) for s in jobs):
        raise TypeError("the prefix must contain Stream objects")
    if any(not s.emitted for s in jobs):
        raise ValueError("every prefix member must have emitted")
    if any(a.emitted < b.emitted for a, b in zip(jobs, jobs[1:])):
        raise ValueError("emitted counts must be nonincreasing in FCFS order")
    budget = pages - spare
    if any(ceildiv(s.prompt + s.limit - lag, block) > budget for s in jobs):
        raise ValueError("each declared request must fit individually")
    if sum(ceildiv(s.prompt + s.emitted - lag, block) for s in jobs) > pages:
        raise ValueError("the supplied prefix could not have emitted together")
    resident = _credits(jobs, budget, block, lag)
    credit = _emission(jobs, pages, slots, cached) if spare else resident
    work, space, dp = [0], [0], [0]
    prev = []
    left, remaining = 0, 0
    tree = _SuffixMinimum(n)
    for i, s in enumerate(jobs[:-1]):
        owed = s.limit - s.emitted
        remaining = max(remaining, owed)
        full = credit[i] == owed
        # After a valid cut every fully covered survivor is a decoder.
        prompt = 0 if cached else s.prompt
        work.append(work[i] + (owed if full else prompt + s.limit - 1))
        space.append(space[i] + ceildiv(s.prompt + s.limit - lag, block))
        while space[i+1] - space[left] > budget:
            left += 1
        value = (0 if full else work[i] + prompt + s.emitted - 1
                 + credit[i] + slots * (owed - credit[i]))
        tree.append(i, slots * dp[i] - work[i], value)
        if full:
            dp.append(max(remaining, dp[i]))
            prev.append(i)
        else:
            cost, cut = tree.query(left)
            dp.append(max(remaining, cost // slots))
            prev.append(cut)

    if credit[-1]:
        groups = [Group(1, n, 1)]
        steps = 1
    else:
        steps, cut = _return(jobs, credit, dp, pages, slots, block, lag, spare, cached)
        groups = [Group(cut + 1, n, steps)]
        while cut:
            earlier = prev[cut - 1]
            groups.append(Group(earlier + 1, cut, dp[cut]))
            cut = earlier
        groups.reverse()
    return Exposure(steps, tuple(resident), tuple(credit), tuple(dp[1:]), tuple(groups))


def exposure(
    prefix: Sequence[Stream], memory: int, slots: int, *,
    deferred: bool = False, cached: bool = False,
) -> Exposure:
    """Bound the final stream's next gap from a post-release snapshot.

    Supply the stream and *all* its surviving FCFS predecessors, in order.
    They must all be resident decoders just after emitting together, with
    no finishers included. Limits are total output caps. The running-list
    limit must allow the prefix. Memory is measured in single-token units.
    The default is strict P. Deferred simulation may exceed memory at
    commit. Set cached only with free private prompt restoration after
    every eviction. Without it, the upper bound also covers that variant.
    O(n log(n+1)) operations, O(n) space, no loop over token counts.
    """
    _positive(memory=memory, slots=slots)
    if type(deferred) is not bool:
        raise TypeError("deferred must be a boolean")
    return _exposure(prefix, memory, slots, 1, int(deferred), int(deferred), cached)


def block_exposure(
    prefix: Sequence[Stream], guard: Guard, *, cached: bool = False,
) -> Exposure:
    """As exposure, for private blocks booked at each allocation.

    The guard supplies the configuration only. No admission rule is assumed.
    With lag=1 the latest token remains uncomputed at commit. Allocations
    round each request separately. This is different from the deferred
    simulation. Only full blocks count. FCFS tail eviction, greedy work,
    immediate commit and release, and optional whole-input fit at re-entry
    are required as in the paper. Shared blocks, lookahead and speculation
    are outside this model.
    """
    if not isinstance(guard, Guard):
        raise TypeError("guard must be a Guard")
    if len(prefix) > guard.sequences:
        raise ValueError("the prefix exceeds the sequence limit")
    return _exposure(prefix, guard.blocks, guard.slots, guard.block, guard.lag, 0, cached)
