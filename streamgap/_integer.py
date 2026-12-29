"""Integer primitives for exact block accounting and finite sums."""
from bisect import bisect_left
from itertools import groupby


def ceildiv(n: int, d: int) -> int:
    return -(-n // d)


def floor_sum(count: int, divisor: int, slope: int, intercept: int) -> int:
    """Sum floor((slope*i + intercept)/divisor) for 0 <= i < count.

    The divisor is positive. Both coefficients may be negative.
    After removing the linear part, count lattice points by columns
    instead of rows. The new divisor is the old slope remainder.
    """
    total = 0
    while count:
        q, slope = divmod(slope, divisor)
        total += q * (count * (count - 1) // 2)
        q, intercept = divmod(intercept, divisor)
        total += q * count
        count, intercept = divmod(count * slope + intercept, divisor)
        divisor, slope = slope, divisor
    return total


class Pages:
    """Insert base lengths x. Query sum ceil((x+t)/B) or invert it.

    Each x has an unused suffix of (-x) mod B slots in its current
    allocation. The Fenwick tree indexes these suffix lengths. The
    constructor gets the universe of lengths, but starts with no entries.
    """

    __slots__ = ("block", "slacks", "tree", "base", "size")

    def __init__(self, block, lengths):
        self.block = block
        values = sorted((-x) % block for x in lengths)
        self.slacks = [v for v,_ in groupby(values)]
        self.tree = [0] * (len(self.slacks) + 1)
        self.base = self.size = 0

    def _change(self, x, count):
        q, r = divmod(-x, self.block)
        i = bisect_left(self.slacks,r)+1
        self.base -= q*count
        self.size += count
        while i < len(self.tree):
            self.tree[i] += count
            i += i & -i

    def insert(self, x):
        self._change(x, 1)

    def remove(self, x):
        """Remove one existing copy. Membership is the caller's invariant."""
        self._change(x, -1)

    def demand(self, t):
        q, r = divmod(t, self.block)
        pages = self.base + self.size * q
        i = bisect_left(self.slacks, r)
        while i:
            pages += self.tree[i]
            i -= i & -i
        return pages

    def through(self, capacity):
        """Largest integer t with demand(t) <= capacity, for nonempty sets.

        Negative results mean even t=0 would fail.
        """
        q, k = divmod(capacity - self.base, self.size)
        # Find the k-th smallest slack, counting from zero.
        step = 1 << (len(self.slacks).bit_length() - 1)
        i = 0
        while step:
            j = i + step
            if j < len(self.tree) and self.tree[j] <= k:
                k -= self.tree[j]
                i = j
            step //= 2
        return q * self.block + self.slacks[i]


def affine_through(block, lengths, intercept, rate, capacity):
    """Last integer t with rounded demand at most capacity.

    Each base length grows by t. One extra length grows as intercept+rate*t.
    The input may include negative intercepts. This is an algebraic extension
    and the caller intersects it with the phase where it represents actual KV.
    At least one term must grow strictly.
    """
    base = ceildiv(intercept, block)
    slacks = []
    for x in lengths:
        q, r = divmod(-x, block)
        base -= q
        slacks.append(r)
    q, spare = divmod(capacity-base, len(slacks)+rate)
    # After removing full periods, at remainder r the old terms pay exactly
    # one extra block for each slack < r. The last term can pay several.
    if not rate:
        return q*block+sorted(slacks)[spare]
    margin = spare*block + (-intercept) % block
    prev = 0
    for end in sorted(slacks):
        if margin < rate*end:
            return q*block+max(prev, margin//rate)
        margin -= block
        prev = end
    return q*block+max(prev, min(block-1, margin//rate))
