"""Finite step bounds for one FCFS gap under tail eviction and recomputation.

Theorem numbers refer to the v7.0 manuscript. All divisions that produce
step counts round down only after obtaining rigorous upper bounds.
"""
from fractions import Fraction
from math import isqrt


def _gamma_upper() -> Fraction:
    """Round alpha_400 upward to the proof checker's rational endpoint.

    Before each update, next_weight and tail share an arbitrary common
    scale. Multiplying the entire tail by j-1 preserves that property.
    The profile identity alpha_m - gamma = (m-1) mu_m y_m >= 0 certifies
    this upper endpoint. All bounds using gamma increase in it.
    """
    next_weight = tail = 1
    for j in range(399, 1, -1):
        next_weight = (j + 1) * next_weight + tail
        tail = (j - 1) * tail + next_weight
    numerator = 2 * next_weight
    denominator = tail + numerator
    scale = 10**18
    return Fraction((numerator * scale + denominator - 1) // denominator, scale)


_GAMMA_UPPER = _gamma_upper()
_P_UPPER = _GAMMA_UPPER / (2 - _GAMMA_UPPER)

# Each line gives an interval [low, high] in units of 1/10000 for H/M,
# and the coefficients of H and M in the leading term per deletion.
# At fixed H the M coefficients are negative. After enlargement of H
# to low*M/10000 the expression is positive and increasing in M.
_BRIDGES = (
    ("bridge_high",5963,6100,Fraction(7,10),_GAMMA_UPPER-Fraction(817,1000)),
    ("bridge_middle",5700,5964,Fraction(3,5),_GAMMA_UPPER-Fraction(75729,100000)),
    ("bridge_low",5500,5700,Fraction(28,25)-_P_UPPER,2*_P_UPPER-Fraction(533,500)),
)



def _area(rank: int, cap: int, memory: int, slots: int) -> int:
    """Floor the minimum over all real cap < B0 < memory/2.

    Put x = 2(B0-cap), d = memory-2*cap. The variable part is
    A/(d-x) + J/x, minimized at x = d*sqrt(J)/(sqrt(A)+sqrt(J)).
    The minimum is (A+J+2*sqrt(A*J))/d. After collecting terms over
    d*slots, only the radical in the numerator needs an integer square
    root. Flooring it preserves the floor of the whole quotient.
    """
    a = cap * memory + rank * cap * (cap + 1) // 2
    j = 4 * cap * memory
    d = memory - 2 * cap
    numerator = (
        (a + j) * slots + isqrt(4 * a * j * slots * slots)
        + (2 * memory + rank * cap) * d
    )
    return numerator // (d * slots) + 2 * cap + 1


def gap_bounds(
    rank: int, output_cap: int, memory: int, slots: int, *, deferred: bool = False,
    prompt_cap: int | None = None,
) -> dict[str, int]:
    """Bound scheduler steps to the next output after a nonfinal emission.

    rank counts the tag and unfinished predecessors after releases.
    A valid upper bound on this rank also works. Enforce any separate
    running-list cap before calling. output_cap is the effective H
    (at least two), bounding the total outputs of each prefix member.
    For a global output limit N use min(N, memory-1) or a known tighter
    H. memory counts KV token units and slots is the shared token
    budget per step. Every declared prompt plus output limit must fit
    individually. These formulas assume the paper's FCFS scans, with
    private prompt restoration optional. Deferred accounting can exceed
    physical memory at commit.

    Take min(result.values()) for the strongest applicable certificate.
    Theorem 2 gives rank, capacity and slack. Theorem 3 adds slope for
    2M <= 3H, two_positions for M >= 2H and area for M > 2H. The bounds
    envelope_first and envelope_second use certified piecewise-linear
    potentials, raising H to the nearest applicable cap when needed.
    bridge_low, bridge_middle and bridge_high extend this calculation
    across the intervening ratios with an explicit positive allowance.
    If provided, prompt_cap bounds every prompt in the prefix. All bounds
    involving the Euler-Gompertz constant use a rational upper endpoint.
    They certify step counts under the model, with no wall-time promise.
    """
    for name, value in (
        ("rank", rank), ("output_cap", output_cap),
        ("memory", memory), ("slots", slots),
    ):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if prompt_cap is not None:
        if type(prompt_cap) is not int:
            raise TypeError("prompt_cap must be an integer")
        if prompt_cap < 1:
            raise ValueError("prompt_cap must be positive")
    if type(deferred) is not bool:
        raise TypeError("deferred must be a boolean")
    if not 2 <= output_cap < memory:
        raise ValueError("the effective output_cap must satisfy 2 <= output_cap < memory")
    if rank > slots:
        raise ValueError("rank exceeds the per-step slot budget")
    if rank > (memory if deferred else memory // 2):
        raise ValueError("rank exceeds the memory limit for this accounting mode")

    h = output_cap
    gamma = _GAMMA_UPPER
    slack = min(1, Fraction(memory - h, h))
    result = {
        "rank": 1 + (rank - 1) * (h - 1),
        "capacity": 5 * h + (2 * rank * h * h) // memory,
        "slack": int(gamma * rank * h / (1 + slack * (1 - gamma))) + 31 * h + rank,
    }
    if 2 * memory <= 3 * h:
        result["slope"] = int(rank * (h - (1 - gamma) * memory)) + 26 * h + rank
    if memory >= 2 * h:
        result["two_positions"] = int(gamma * rank * h / (4 * (1 - gamma))) + 31 * h + rank
    if memory > 2 * h:
        result["area"] = _area(rank, h, memory, slots)
    if 100 * h <= 67 * memory:
        cap = max(h, Fraction(61 * memory, 100))
        result["envelope_first"] = int(
            rank * (cap - (1 - gamma) * memory) + 23 * cap + 2 * rank
        )
    if 20 * h <= 11 * memory:
        cap = max(h, Fraction(memory, 2))
        p = _P_UPPER
        result["envelope_second"] = int(
            rank * ((1 - p) * cap - (1 - 2 * p) * memory) + 23 * cap + 2 * rank
        )
    for name, low, high, slope, intercept in _BRIDGES:
        if 10000 * h <= high * memory:
            cap = max(h,Fraction(low*memory,10000))
            result[name] = int(
                rank * (slope * cap + intercept * memory) + 23 * cap + 2 * rank
            )
    if prompt_cap is not None:
        # All prefix members emitted at the previous boundary. Even the
        # deferred scan must have a free unit for the first decoder check.
        lag = int(deferred)
        if rank * (prompt_cap + h - lag) + lag <= memory:
            result["joint_fit"] = 1
    return result
