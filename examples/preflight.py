"""Audit three candidate worker configurations from one observed prefix."""
from dataclasses import replace
from streamgap import Guard, Stream, block_exposure, probe


def main():
    prefix = [
        Stream(15, 4, 2), Stream(15, 4098, 2), Stream(12, 4098, 2),
        Stream(8191, 34, 1), Stream(1, 2, 1),
    ]
    baseline = Guard(516*16, 8196, 5, block=16, lag=1)
    bigger = replace(baseline, memory=517*16)
    choices = (baseline, bigger, replace(bigger, slots=8197))
    print("blocks slots upper meets3 evidence")
    for guard in choices:
        bound = block_exposure(prefix, guard)
        check = probe(prefix, guard, 3, max_cells=4096)
        evidence = {
            True: f"upper={check.upper}",
            False: f"miss for lengths {check.lengths}",
            None: "inconclusive",
        }[check.meets]
        print(guard.blocks, guard.slots, bound.steps, check.meets, evidence)


if __name__ == "__main__":
    main()
